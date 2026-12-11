"""
Unit tests for onprem.pipelines.classifier (SKClassifier, HFClassifier and
FewShotClassifier).

Offline counterparts to `test_skclassifier` / `test_hfclassifier` / `test_classifier`
in nbs/tests/integration/run_onprem_integration_tests.py, which train on 20 Newsgroups.

- SKClassifier is pure scikit-learn and trains in milliseconds, so it is trained
  for real on a tiny synthetic corpus.
- HFClassifier's trainer and `transformers.pipeline` are replaced with fakes, so
  no model is downloaded or trained. The tests check onprem's own logic: the
  data format handed to the trainer, label ordering, argmax, and label mapping.
- FewShotClassifier's SetFit model, Trainer and TrainingArguments are replaced
  with fakes in the same way. The `datasets` and `setfit.sample_dataset` code is
  real, since it runs instantly on small inputs.
"""

import importlib
import os

import numpy as np
import pytest

from onprem.pipelines import FewShotClassifier, HFClassifier, SKClassifier

LABELS = ["religion", "graphics", "medicine"]

# Each class has its own vocabulary, so the classifier separates them cleanly.
TRAIN = [
    ("god church jesus prayer bible", 0),
    ("church sunday lord heaven amen", 0),
    ("christ mary church faith god", 0),
    ("bible prayer heaven lord faith", 0),
    ("pixel render polygon shader image", 1),
    ("image jpeg pixel bitmap render", 1),
    ("polygon mesh render opengl shader", 1),
    ("bitmap image opengl pixel mesh", 1),
    ("doctor patient disease symptom treatment", 2),
    ("patient medicine dosage doctor clinic", 2),
    ("disease vaccine symptom clinic medicine", 2),
    ("treatment dosage vaccine patient doctor", 2),
]
X_TRAIN = [t for t, _ in TRAIN]
Y_TRAIN = [y for _, y in TRAIN]

X_TEST = ["lord god heaven prayer", "render pixel shader", "doctor symptom vaccine"]
Y_TEST = [0, 1, 2]


# ---------------------------------------------------------------------------
# SKClassifier
# ---------------------------------------------------------------------------

@pytest.fixture
def sk_clf():
    clf = SKClassifier()
    clf.train(X_TRAIN, Y_TRAIN)
    return clf


class TestSKClassifier:
    def test_default_model_is_sgd_modified_huber(self):
        from sklearn.linear_model import SGDClassifier
        clf = SKClassifier()
        est = clf.model.model["clf"]
        assert isinstance(est, SGDClassifier)
        assert est.loss == "modified_huber"  # needed for predict_proba

    def test_custom_ctype(self):
        from sklearn.linear_model import LogisticRegression
        clf = SKClassifier(ctype="logreg")
        assert isinstance(clf.model.model["clf"], LogisticRegression)

    def test_predict_single_string_returns_scalar(self, sk_clf):
        assert sk_clf.predict("god christ jesus church sunday lord heaven amen") == 0

    def test_predict_list(self, sk_clf):
        assert list(sk_clf.predict(X_TEST)) == Y_TEST

    def test_predict_proba(self, sk_clf):
        proba = sk_clf.predict_proba("render pixel shader")
        assert proba.shape == (3,)
        assert np.argmax(proba) == 1
        assert proba.sum() == pytest.approx(1.0)

        batch = sk_clf.predict_proba(X_TEST)
        assert batch.shape == (3, 3)
        assert list(np.argmax(batch, axis=1)) == Y_TEST

    def test_labels_map_predictions_to_names(self):
        clf = SKClassifier(labels=LABELS)
        clf.train(X_TRAIN, Y_TRAIN)
        assert clf.predict("doctor symptom vaccine") == "medicine"
        assert clf.predict(X_TEST) == LABELS

    def test_string_labels(self):
        clf = SKClassifier()
        clf.train(X_TRAIN, [LABELS[y] for y in Y_TRAIN])
        assert clf.predict("pixel render shader") == "graphics"

    def test_evaluate_returns_report(self, sk_clf):
        report = sk_clf.evaluate(X_TEST, Y_TEST, print_report=False)
        assert report["accuracy"] == 1.0

    def test_evaluate_maps_int_labels_to_names(self):
        clf = SKClassifier(labels=LABELS)
        clf.train(X_TRAIN, Y_TRAIN)
        report = clf.evaluate(X_TEST, Y_TEST, print_report=False)
        assert report["accuracy"] == 1.0
        assert set(LABELS) <= set(report)

    def test_evaluate_prints_report(self, sk_clf, capsys):
        assert sk_clf.evaluate(X_TEST, Y_TEST, print_report=True) is None
        assert "precision" in capsys.readouterr().out

    def test_save_and_reload(self, sk_clf, tmp_path):
        path = str(tmp_path / "model.gz")
        sk_clf.save(path)
        reloaded = SKClassifier(model_path=path)
        assert list(reloaded.predict(X_TEST)) == list(sk_clf.predict(X_TEST))
        np.testing.assert_allclose(reloaded.predict_proba(X_TEST),
                                   sk_clf.predict_proba(X_TEST))


# ---------------------------------------------------------------------------
# HFClassifier (mocked transformers)
# ---------------------------------------------------------------------------

class FakeHFModel:
    """Stands in for a transformers model/tokenizer: records save_pretrained calls."""

    def __init__(self):
        self.saved_to = []

    def save_pretrained(self, path):
        self.saved_to.append(path)


class FakeHFTrainer:
    """Stands in for onprem.hf.HFTrainer: records calls, returns fake model/tokenizer."""

    calls = []

    def __call__(self, base, data, **kwargs):
        FakeHFTrainer.calls.append(
            {"base": base, "data": data, "kwargs": kwargs, "base_existed": os.path.isdir(base)})
        return FakeHFModel(), FakeHFModel()


def keyword_scorer(text):
    """Scores per label (LABEL_0..2) by counting each class's keywords in `text`."""
    keywords = [{"god", "church", "lord", "heaven", "prayer"},
                {"pixel", "render", "shader"},
                {"doctor", "symptom", "vaccine"}]
    counts = np.array([len(set(text.split()) & kw) for kw in keywords], dtype=float) + 0.1
    return counts / counts.sum()


@pytest.fixture
def fake_hf(monkeypatch):
    """
    Swap in the fake trainer and a fake `transformers.pipeline`. Like the real
    pipeline with `top_k=None`, the fake returns each text's labels sorted by
    score, not by label, so tests check that HFClassifier re-sorts them.
    """
    FakeHFTrainer.calls = []
    pipeline_calls = []

    def fake_pipeline(task, model=None, device=None):
        pipeline_calls.append({"task": task, "model": model, "device": device})

        def clf(X, top_k=None, truncation=True, max_length=512):
            out = []
            for text in X:
                scores = [{"label": f"LABEL_{i}", "score": float(s)}
                          for i, s in enumerate(keyword_scorer(text))]
                out.append(sorted(scores, key=lambda d: d["score"], reverse=True))
            return out
        return clf

    mod = importlib.import_module("onprem.pipelines.classifier")
    monkeypatch.setattr(mod, "_require_transformers", lambda: (FakeHFTrainer, fake_pipeline))
    return {"trainer_calls": FakeHFTrainer.calls, "pipeline_calls": pipeline_calls}


@pytest.fixture
def hf_clf(fake_hf):
    clf = HFClassifier()
    clf.train(X_TRAIN, Y_TRAIN, num_train_epochs=3, learning_rate=5e-5)
    return clf


class TestHFClassifier:
    def test_train_passes_data_and_kwargs_to_trainer(self, hf_clf, fake_hf):
        (call,) = fake_hf["trainer_calls"]
        assert call["base"] == "google/bert_uncased_L-2_H-128_A-2"
        assert call["data"] == [{"text": x, "label": y} for x, y in TRAIN]
        assert call["kwargs"] == {"num_train_epochs": 3, "learning_rate": 5e-5}

    def test_retraining_starts_from_current_model(self, hf_clf, fake_hf):
        first_model = hf_clf.model
        hf_clf.train(X_TRAIN, Y_TRAIN)

        second = fake_hf["trainer_calls"][1]
        assert first_model.saved_to == [second["base"]]  # current model saved to a temp dir
        assert second["base_existed"]                    # ...which the trainer then loaded
        assert not os.path.isdir(second["base"])         # ...and which was cleaned up

    def test_predict_before_train_raises(self, fake_hf):
        with pytest.raises(ValueError, match="train"):
            HFClassifier().predict("hello")

    def test_predict_single_string_returns_argmax(self, hf_clf):
        assert hf_clf.predict("god christ jesus mother mary church sunday lord heaven amen") == 0
        assert hf_clf.predict("render pixel shader") == 1

    def test_predict_list(self, hf_clf):
        assert [int(p) for p in hf_clf.predict(X_TEST)] == Y_TEST

    def test_predict_proba_is_in_label_order(self, hf_clf):
        text = "doctor symptom vaccine"
        np.testing.assert_allclose(hf_clf.predict_proba(text), keyword_scorer(text))

    def test_labels_map_predictions_to_names(self, fake_hf):
        clf = HFClassifier(labels=LABELS)
        clf.train(X_TRAIN, Y_TRAIN)
        assert clf.predict("doctor symptom vaccine") == "medicine"
        assert clf.predict(X_TEST) == LABELS

    def test_evaluate(self, hf_clf):
        report = hf_clf.evaluate(X_TEST, Y_TEST, print_report=False)
        assert report["accuracy"] == 1.0

    def test_pipeline_uses_device_and_trained_model(self, fake_hf):
        clf = HFClassifier(device="cpu")
        clf.train(X_TRAIN, Y_TRAIN)
        clf.predict("render pixel shader")

        (call,) = fake_hf["pipeline_calls"]
        assert call["task"] == "text-classification"
        assert call["device"] == "cpu"
        assert clf.model.saved_to == [call["model"]]  # pipeline loads the trained weights

    def test_save(self, hf_clf, tmp_path):
        hf_clf.save(str(tmp_path))
        assert hf_clf.model.saved_to == [str(tmp_path)]
        assert hf_clf.tokenizer.saved_to == [str(tmp_path)]


# ---------------------------------------------------------------------------
# FewShotClassifier (mocked SetFit)
# ---------------------------------------------------------------------------

class FakeSetFitModel:
    """Stands in for setfit.SetFitModel: keyword-based predictions, records calls."""

    loaded = []  # (model_id, kwargs) for each from_pretrained call

    def __init__(self, model_id):
        self.model_id = model_id
        self.saved_to = []
        self.predict_calls = []

    @classmethod
    def from_pretrained(cls, model_id, **kwargs):
        cls.loaded.append((model_id, kwargs))
        return cls(model_id)

    def predict_proba(self, X, **kwargs):
        single = isinstance(X, str)
        proba = np.array([keyword_scorer(x) for x in ([X] if single else X)])
        return proba[0] if single else proba

    def predict(self, X, **kwargs):
        self.predict_calls.append(kwargs)
        return np.argmax(self.predict_proba(X), axis=-1)

    def save_pretrained(self, path):
        self.saved_to.append(path)


class FakeTrainingArguments:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class FakeSetFitTrainer:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.trained = False
        FakeSetFitTrainer.instances.append(self)

    def train(self):
        self.trained = True


@pytest.fixture
def fake_setfit(monkeypatch):
    setfit = pytest.importorskip("setfit")
    FakeSetFitModel.loaded = []
    FakeSetFitTrainer.instances = []
    monkeypatch.setattr(setfit, "SetFitModel", FakeSetFitModel)
    monkeypatch.setattr(setfit, "Trainer", FakeSetFitTrainer)
    monkeypatch.setattr(setfit, "TrainingArguments", FakeTrainingArguments)
    return {"loaded": FakeSetFitModel.loaded, "trainers": FakeSetFitTrainer.instances}


@pytest.fixture
def fs_clf(fake_setfit):
    return FewShotClassifier()


class TestFewShotClassifier:
    def test_loads_default_model(self, fs_clf, fake_setfit):
        from onprem.pipelines.classifier import DEFAULT_SETFIT_MODEL
        assert fake_setfit["loaded"] == [(DEFAULT_SETFIT_MODEL, {})]
        assert fs_clf.model_id_or_path == DEFAULT_SETFIT_MODEL
        assert fs_clf.labels == [] and fs_clf.trainer is None

    def test_use_smaller(self, fake_setfit):
        from onprem.pipelines.classifier import SMALL_SETFIT_MODEL
        clf = FewShotClassifier(use_smaller=True)
        assert fake_setfit["loaded"] == [(SMALL_SETFIT_MODEL, {})]
        assert clf.model_id_or_path == SMALL_SETFIT_MODEL

    def test_custom_model_and_kwargs(self, fake_setfit):
        FewShotClassifier("my/model", cache_dir="/tmp/cache")
        assert fake_setfit["loaded"] == [("my/model", {"cache_dir": "/tmp/cache"})]

    def test_use_smaller_overrides_custom_model_with_warning(self, fake_setfit):
        from onprem.pipelines.classifier import SMALL_SETFIT_MODEL
        with pytest.warns(UserWarning, match=f"with {SMALL_SETFIT_MODEL} because use_smaller"):
            clf = FewShotClassifier("my/model", use_smaller=True)
        assert clf.model_id_or_path == SMALL_SETFIT_MODEL
        assert fake_setfit["loaded"] == [(SMALL_SETFIT_MODEL, {})]

    def test_train_builds_args_and_trainer(self, fs_clf, fake_setfit):
        fs_clf.train(X_TRAIN, Y_TRAIN, num_epochs=2, batch_size=4, max_steps=10)

        (trainer,) = fake_setfit["trainers"]
        assert trainer.trained
        assert fs_clf.get_trainer() is trainer
        assert trainer.kwargs["model"] is fs_clf.model
        assert trainer.kwargs["metric"] == "accuracy"
        assert trainer.kwargs["column_mapping"] == {"text": "text", "label": "label"}
        assert trainer.kwargs["train_dataset"].to_dict() == {"text": X_TRAIN, "label": Y_TRAIN}
        # save_strategy='no' avoids the sentence-transformers checkpointing incompatibility
        assert trainer.kwargs["args"].kwargs == {
            "batch_size": 4, "num_epochs": 2, "max_steps": 10, "save_strategy": "no"}

    def test_train_save_strategy_can_be_overridden(self, fs_clf, fake_setfit):
        fs_clf.train(X_TRAIN, Y_TRAIN, save_strategy="epoch")
        assert fake_setfit["trainers"][0].kwargs["args"].kwargs["save_strategy"] == "epoch"

    def test_get_trainer_before_train_raises(self, fs_clf):
        with pytest.raises(ValueError, match="trainer has not been created"):
            fs_clf.get_trainer()

    def test_predict_and_predict_proba_delegate_to_model(self, fs_clf):
        fs_clf.train(X_TRAIN, Y_TRAIN)
        assert list(fs_clf.predict(X_TEST, as_numpy=True)) == Y_TEST
        assert fs_clf.model.predict_calls == [{"as_numpy": True}]  # kwargs passed through
        proba = fs_clf.predict_proba(X_TEST)
        assert proba.shape == (3, 3)
        assert list(proba.argmax(axis=1)) == Y_TEST

    def test_evaluate(self, fs_clf):
        report = fs_clf.evaluate(X_TEST, Y_TEST, print_report=False)
        assert report["accuracy"] == 1.0

    def test_evaluate_with_label_names(self, fs_clf):
        report = fs_clf.evaluate(X_TEST, Y_TEST, print_report=False, labels=LABELS)
        assert report["accuracy"] == 1.0
        assert set(LABELS) <= set(report)

    def test_get_labels_prefers_model_labels(self, fs_clf):
        assert fs_clf.get_labels() == []
        fs_clf.model.labels = LABELS  # SetFitModel(labels=...) sets this
        assert fs_clf.get_labels() == LABELS

    def test_save(self, fs_clf, tmp_path):
        fs_clf.save(str(tmp_path))
        assert fs_clf.model.saved_to == [str(tmp_path)]

    def test_reload_from_saved_path(self, fake_setfit, tmp_path):
        FewShotClassifier(str(tmp_path))
        assert fake_setfit["loaded"][-1] == (str(tmp_path), {})

    def test_sample_examples(self, fs_clf):
        X = [f"doc {i}" for i in range(30)]
        y = [i % 3 for i in range(30)]
        sx, sy = fs_clf.sample_examples(X, y, num_samples=2)
        assert sorted(sy) == [0, 0, 1, 1, 2, 2]  # num_samples per class
        assert all(X.index(x) % 3 == label for x, label in zip(sx, sy))  # pairs kept
        assert fs_clf.sample_examples(X, y, num_samples=2) == (sx, sy)  # seeded

    def test_arrays2dataset_roundtrip(self, fs_clf):
        ds = fs_clf.arrays2dataset(X_TRAIN, Y_TRAIN)
        assert ds.column_names == ["text", "label"]
        assert fs_clf.dataset2arrays(ds) == (X_TRAIN, Y_TRAIN)
