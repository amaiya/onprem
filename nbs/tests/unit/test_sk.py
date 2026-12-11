"""
Unit tests for the onprem.sk modules: base (text helpers), clf (Classifier, NBSVM)
and tm (TopicModel).

Offline counterparts to `test_skclassifier` / `test_tm` in
nbs/tests/integration/run_onprem_integration_tests.py, which use 20 Newsgroups.
Everything here trains for real on tiny synthetic corpora, which takes milliseconds.
"""

import random
import warnings

import numpy as np
import pandas as pd
import pytest

from onprem.sk import base as U
from onprem.sk.clf import NBSVM, Classifier
from onprem.sk.tm import TopicModel, get_topic_model


@pytest.fixture(autouse=True)
def deterministic_langdetect():
    """langdetect is randomized unless seeded; detect_lang is called by fit/train."""
    from langdetect import DetectorFactory
    DetectorFactory.seed = 0


# ---------------------------------------------------------------------------
# onprem.sk.base
# ---------------------------------------------------------------------------

EN = "The quick brown fox jumps over the lazy dog while the farmer watches from the barn."
FR = "Le renard brun rapide saute par-dessus le chien paresseux pendant que le fermier regarde."
ZH = "我爱自然语言处理，这是一个用于测试的中文句子。"


class TestDetectEncoding:
    def test_ascii_is_reported_as_utf8(self):
        assert U.detect_encoding([b"hello world", b"plain ascii text"]) == "utf-8"

    def test_accepts_single_bytes_object(self):
        assert U.detect_encoding("naïve café".encode("utf-8")) == "utf-8"


class TestDecodeByLine:
    def test_skips_undecodable_lines(self, capsys):
        out = U.decode_by_line([b"good line\n\xff\xfe bad line\nfine"], encoding="utf-8")
        assert out == ["good linefine"]
        assert "skipped 1 lines (33.3%)" in capsys.readouterr().out

    def test_quiet_when_not_verbose(self, capsys):
        U.decode_by_line([b"one\ntwo"], verbose=0)
        assert capsys.readouterr().out == ""


class TestDetectLang:
    def test_languages(self):
        assert U.detect_lang([EN]) == "en"
        assert U.detect_lang([FR, FR]) == "fr"
        assert U.detect_lang([ZH]) == "zh-cn"

    def test_majority_vote(self):
        assert U.detect_lang([FR, EN, FR]) == "fr"

    def test_string_and_array_input(self):
        assert U.detect_lang(FR) == "fr"
        assert U.detect_lang(np.array([EN, EN, EN])) == "en"

    def test_sentence_pairs(self):
        assert U.detect_lang([(FR, EN), (FR, EN), (FR, EN)]) == "fr"  # uses first of each pair

    def test_undetectable_defaults_to_english(self):
        with pytest.warns(UserWarning, match="Defaulting to English"):
            assert U.detect_lang(["", "1234"]) == "en"

    def test_rejects_non_text_input(self):
        with pytest.raises(ValueError, match="list or NumPy array"):
            U.detect_lang(42)


class TestLanguageHelpers:
    def test_is_chinese(self):
        assert U.is_chinese("zh-cn") and U.is_chinese("zh-tw")
        assert not U.is_chinese("en")
        assert not U.is_chinese(None)
        assert not U.is_chinese("ja")
        assert U.is_chinese("ja", strict=False)  # langdetect confuses short zh texts
        assert U.is_chinese("ko", strict=False)

    def test_is_nospace_lang(self):
        assert U.is_nospace_lang("zh-cn") and U.is_nospace_lang("ja")
        assert not U.is_nospace_lang("en")

    def test_split_chinese(self):
        pytest.importorskip("jieba")
        (out,) = U.split_chinese("我爱自然语言处理")
        assert " " in out
        assert out.replace(" ", "") == "我爱自然语言处理"


# ---------------------------------------------------------------------------
# onprem.sk.clf
# ---------------------------------------------------------------------------

X_CLF = ["good great love fine wonderful"] * 4 + ["bad awful hate poor terrible"] * 4 \
    + ["pixel render shader gpu image"] * 4
Y_CLF = np.array([1] * 4 + [0] * 4 + [2] * 4)
X_CLF_TEST = ["love this wonderful thing", "awful and terrible", "render the image on gpu"]
Y_CLF_TEST = np.array([1, 0, 2])


@pytest.fixture
def fitted():
    clf = Classifier()
    clf.create_model("logreg")
    return clf.fit(X_CLF, Y_CLF)


class TestCreateModel:
    @pytest.mark.parametrize("ctype, est", [
        ("logreg", "LogisticRegression"),
        ("sgdclassifier", "SGDClassifier"),
        ("nbsvm", "NBSVM"),
    ])
    def test_ctypes(self, ctype, est):
        clf = Classifier()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # nbsvm warns about binary=False
            clf.create_model(ctype)
        assert type(clf.model["clf"]).__name__ == est
        assert [name for name, _ in clf.model.steps] == ["vect", "clf"]

    def test_unknown_ctype(self):
        with pytest.raises(ValueError, match="Unknown ctype"):
            Classifier().create_model("xgboost")

    def test_use_tfidf_adds_step(self):
        clf = Classifier()
        clf.create_model("logreg", use_tfidf=True, tfidf__use_idf=False)
        assert [name for name, _ in clf.model.steps] == ["vect", "tfidf", "clf"]
        assert clf.model["tfidf"].use_idf is False

    def test_prefixed_kwargs_are_routed(self):
        clf = Classifier()
        clf.create_model("logreg", vec__max_features=50, vec__ngram_range=(1, 2), clf__max_iter=50)
        assert clf.model["vect"].max_features == 50
        assert clf.model["vect"].ngram_range == (1, 2)
        assert clf.model["clf"].max_iter == 50

    def test_token_pattern(self):
        clf = Classifier()
        clf.create_model("logreg")
        assert clf.model["vect"].token_pattern.startswith(r"\w+|[")  # words or punctuation
        clf.create_model("logreg", vec__token_pattern=r"\b\w\w+\b")
        assert clf.model["vect"].token_pattern == r"\b\w\w+\b"
        clf.create_model("logreg", texts=[ZH])
        assert clf.model["vect"].token_pattern == r"(?u)\b\w+\b"

    def test_nbsvm_warns_about_required_settings(self):
        with pytest.warns(UserWarning, match="binary=True"):
            Classifier().create_model("nbsvm")
        with pytest.warns(UserWarning, match="use_tfidf=False"):
            Classifier().create_model("nbsvm", vec__binary=True, use_tfidf=True)


class TestClassifier:
    def test_fit_without_model_defaults_to_logreg(self):
        clf = Classifier().fit(X_CLF, Y_CLF)
        assert type(clf.model["clf"]).__name__ == "LogisticRegression"

    def test_predict(self, fitted):
        assert fitted.predict("love this wonderful thing") == 1  # str -> scalar
        assert list(fitted.predict(X_CLF_TEST)) == list(Y_CLF_TEST)

    def test_predict_proba(self, fitted):
        proba = fitted.predict_proba(X_CLF_TEST)
        assert proba.shape == (3, 3)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0)
        assert list(proba.argmax(axis=1)) == list(Y_CLF_TEST)
        assert fitted.predict_proba("render gpu").shape == (3,)

    def test_predict_proba_unsupported(self):
        clf = Classifier()
        clf.create_model("sgdclassifier")  # default hinge loss has no predict_proba
        clf.fit(X_CLF, Y_CLF)
        with pytest.raises(ValueError, match="does not support predict_proba"):
            clf.predict_proba("love")

    def test_predict_without_model(self):
        with pytest.raises(ValueError, match="call fit or load"):
            Classifier().predict("hello")

    def test_evaluate(self, fitted):
        assert fitted.evaluate(X_CLF_TEST, Y_CLF_TEST) == 1.0
        assert fitted.evaluate(X_CLF_TEST, np.array([1, 0, 0])) == pytest.approx(2 / 3)

    def test_save_and_load(self, fitted, tmp_path):
        path = str(tmp_path / "clf.gz")
        fitted.save(path)
        reloaded = Classifier()
        reloaded.load(path)
        np.testing.assert_allclose(reloaded.predict_proba(X_CLF_TEST),
                                   fitted.predict_proba(X_CLF_TEST))

    def test_grid_search(self, capsys):
        clf = Classifier()
        clf.create_model("logreg")
        clf.grid_search({"clf__max_iter": (20, 50)}, X_CLF * 2, np.concatenate([Y_CLF, Y_CLF]),
                        n_jobs=1)
        assert "clf__max_iter:" in capsys.readouterr().out

    def test_chinese_texts_are_segmented(self):
        pytest.importorskip("jieba")
        # Long enough for langdetect to say zh-cn (short snippets can come back as "ko").
        pos = "我非常喜欢这部电影，演员的表演很精彩，故事情节也很感人，值得推荐给大家。"
        neg = "这部电影实在太糟糕了，剧情无聊又混乱，演员的表演也很差，浪费了我的时间。"
        clf = Classifier().fit([pos] * 4 + [neg] * 4, [1] * 4 + [0] * 4)
        assert clf.model["vect"].token_pattern == r"(?u)\b\w+\b"
        assert "电影" in clf.model["vect"].get_feature_names_out()  # jieba word, not a sentence
        assert clf.predict("演员的表演很精彩，故事情节也很感人") == 1
        assert clf.predict("剧情无聊又混乱，浪费了我的时间") == 0


class TestLoadTexts:
    def test_from_folder(self, tmp_path):
        for label, texts in {"neg": ["bad movie", "awful"], "pos": ["great movie"],
                             "unlabeled": ["meh"]}.items():
            (tmp_path / label).mkdir()
            for i, text in enumerate(texts):
                (tmp_path / label / f"{i}.txt").write_text(text)

        texts, labels, names = Classifier.load_texts_from_folder(
            str(tmp_path), subfolders=["neg", "pos"], shuffle=False)
        assert names == ["neg", "pos"]
        assert sorted(zip(texts, labels)) == [("awful", 0), ("bad movie", 0), ("great movie", 1)]

    def test_from_csv(self, tmp_path):
        path = tmp_path / "data.csv"
        pd.DataFrame({"review": ["great", "awful", None, "fine"],
                      "sentiment": ["pos", "neg", "neg", "pos"]}).to_csv(path, index=False)

        texts, labels, classes = Classifier.load_texts_from_csv(
            str(path), text_column="review", label_column="sentiment")
        assert list(texts) == ["great", "awful", "fillna", "fine"]  # missing text is filled
        assert list(classes) == ["neg", "pos"]
        assert list(labels) == [1, 0, 0, 1]


class TestNBSVM:
    def test_multiclass(self):
        clf = Classifier()
        clf.create_model("nbsvm", vec__binary=True)
        clf.fit(X_CLF, Y_CLF)
        assert clf.model["clf"].coef_.shape[0] == 3  # one-vs-rest
        assert list(clf.predict(X_CLF_TEST)) == list(Y_CLF_TEST)

    def test_binary(self):
        from sklearn.feature_extraction.text import CountVectorizer
        X = CountVectorizer(binary=True).fit_transform(X_CLF[:8])
        nb = NBSVM().fit(X, Y_CLF[:8])
        assert nb.coef_.shape == (1, X.shape[1])
        assert list(nb.classes_) == [0, 1]
        assert list(nb.predict(X)) == list(Y_CLF[:8])


# ---------------------------------------------------------------------------
# onprem.sk.tm
# ---------------------------------------------------------------------------

VOCAB = {
    "space": "rocket orbit launch satellite nasa shuttle astronaut planet moon mars telescope",
    "religion": "church god jesus bible prayer faith heaven lord christ gospel sunday",
    "medicine": "doctor patient disease vaccine clinic medicine symptom hospital nurse surgery",
}


def make_corpus(n_per_class=10, seed=0):
    """Docs of 6 random words from one class's vocabulary, interleaved by class."""
    rng = random.Random(seed)
    docs, labels = [], []
    for _ in range(n_per_class):
        for label, words in VOCAB.items():
            docs.append(" ".join(rng.sample(words.split(), 6)))
            labels.append(label)
    return docs, labels


DOCS, DOC_LABELS = make_corpus()
SPACE_QUERY = "the astronaut flew the rocket into orbit around the moon"


def tm_kwargs(**kwargs):
    # NMF is deterministic and separates the toy classes cleanly; min_df=1 keeps
    # every word of the tiny corpus.
    defaults = dict(n_topics=3, model_type="nmf", min_df=1, max_df=0.5, max_iter=50,
                    verbose=False)
    defaults.update(kwargs)
    return defaults


@pytest.fixture
def tm():
    tm = TopicModel(DOCS, **tm_kwargs())
    tm.build(DOCS)
    return tm


def topic_for(tm, word):
    """ID of the topic whose top words include `word` (topic IDs are arbitrary)."""
    (tid,) = [i for i, t in enumerate(tm.get_topics(n_words=10)) if word in t.split()]
    return tid


class TestTopicModelTraining:
    def test_topics_match_classes(self, tm):
        assert len(tm.topics) == 3
        assert {topic_for(tm, w) for w in ("rocket", "church", "doctor")} == {0, 1, 2}

    def test_n_topics_estimated_from_corpus_size(self, capsys):
        tm = TopicModel(DOCS, **tm_kwargs(n_topics=None, verbose=True))
        assert tm.n_topics == 3  # floor(sqrt(30 / 2))
        assert "n_topics automatically set to 3" in capsys.readouterr().out

    def test_n_topics_required_without_texts(self):
        with pytest.raises(ValueError, match="texts must be supplied"):
            TopicModel()

    def test_untrained_model(self):
        tm = TopicModel(n_topics=3, verbose=False)
        assert tm.model is None
        with pytest.raises(Exception, match="Must call train"):
            tm.get_topics()

    def test_lda(self):
        tm = TopicModel(DOCS, **tm_kwargs(model_type="lda", hyperparam_kwargs={"alpha": 0.1}))
        assert type(tm.model).__name__ == "LatentDirichletAllocation"
        assert tm.model.doc_topic_prior == 0.1
        np.testing.assert_allclose(tm.predict(DOCS).sum(axis=1), 1.0)

    def test_unknown_model_type(self):
        with pytest.raises(ValueError, match="unknown model type"):
            TopicModel(DOCS, **tm_kwargs(model_type="kmeans"))

    def test_hyperparams_are_passed(self):
        tm = TopicModel(DOCS, **tm_kwargs(n_features=20, hyperparam_kwargs={
            "ngram_range": (1, 2), "nmf_alpha_W": 0.01, "l1_ratio": 0.5}))
        assert tm.vectorizer.max_features == 20
        assert tm.vectorizer.ngram_range == (1, 2)
        assert (tm.model.alpha_W, tm.model.l1_ratio) == (0.01, 0.5)

    def test_get_topic_model_alias(self):
        assert get_topic_model is TopicModel


class TestTopicModelTopics:
    def test_get_topics_formats(self, tm):
        as_str = tm.get_topics(n_words=3)
        as_list = tm.get_topics(n_words=3, as_string=False)
        assert [" ".join(words) for words in as_list] == as_str
        assert all(len(words) == 3 for words in as_list)

    def test_get_topics_show_counts(self, tm):
        counts = tm.get_topics(n_words=2, show_counts=True)
        assert sorted(counts) == [0, 1, 2]
        assert all(count == 10 for _, count in counts.values())

    def test_print_topics(self, tm, capsys):
        tm.print_topics(n_words=2)
        tm.print_topics(n_words=2, show_counts=True)
        out = capsys.readouterr().out
        assert "topic 0 |" in out and "count:10" in out

    def test_get_word_weights(self, tm):
        tid = topic_for(tm, "rocket")
        weights = tm.get_word_weights(tid, n_words=5)
        assert len(weights) == 5
        assert [w for w, _ in weights] == tm.get_topics(n_words=5, as_string=False)[tid]
        assert [p for _, p in weights] == sorted([p for _, p in weights], reverse=True)
        with pytest.raises(ValueError, match="topic_id must be less than 3"):
            tm.get_word_weights(3)


class TestTopicModelPredict:
    def test_predict(self, tm):
        dist = tm.predict(DOCS)
        assert dist.shape == (30, 3)
        assert tm.predict([SPACE_QUERY]).argmax() == topic_for(tm, "rocket")

    def test_harden(self, tm):
        hard = tm.predict(DOCS, harden=True)
        assert hard.shape == (30,)
        for label in VOCAB:  # every doc of a class lands in that class's topic
            assert len({hard[i] for i, l in enumerate(DOC_LABELS) if l == label}) == 1

    def test_threshold(self, tm):
        dist, mask = tm.predict(DOCS + ["no known words here"], threshold=0.01)
        assert mask.tolist() == [True] * 30 + [False]
        assert dist.shape == (30, 3)


class TestTopicModelBuild:
    def test_build_requires_model_and_build(self):
        tm = TopicModel(DOCS, **tm_kwargs())
        with pytest.raises(Exception, match="Must call build"):
            tm.get_docs()

    def test_document_topic_distribution(self, tm):
        np.testing.assert_allclose(tm.get_document_topic_distribution(), tm.predict(DOCS))
        np.testing.assert_allclose(tm.get_doctopics(), tm.doc_topics)

    def test_build_with_threshold_and_filter(self):
        tm = TopicModel(DOCS, **tm_kwargs())
        texts = DOCS + ["no known words here"]
        tm.build(texts, threshold=0.01)
        assert tm.doc_topics.shape == (30, 3)
        assert len(tm.get_docs()) == 30

        meta = [f"meta{i}" for i in range(31)]
        assert tm.filter(meta) == meta[:30]
        assert tm.filter(np.arange(31)) == list(range(30))
        df = tm.filter(pd.DataFrame({"meta": meta}))
        assert isinstance(df, pd.DataFrame) and df["meta"].tolist() == meta[:30]
        with pytest.raises(ValueError, match="not consistent"):
            tm.filter(meta[:5])


class TestTopicModelDocs:
    def test_get_docs(self, tm):
        docs = tm.get_docs()
        assert [d["doc_id"] for d in docs] == list(range(30))  # sorted by doc_id
        assert set(docs[0]) == {"text", "doc_id", "topic_proba", "topic_id"}
        assert docs[0]["text"] == DOCS[0]

    def test_get_docs_by_topic(self, tm):
        tid = topic_for(tm, "rocket")
        docs = tm.get_docs(topic_ids=[tid])
        assert len(docs) == 10
        assert {DOC_LABELS[d["doc_id"]] for d in docs} == {"space"}
        assert {d["topic_id"] for d in docs} == {tid}

    def test_get_docs_by_doc_id(self, tm):
        assert [d["doc_id"] for d in tm.get_docs(doc_ids=[4, 1])] == [1, 4]

    def test_get_docs_ranked(self, tm):
        docs = tm.get_docs(rank=True)
        keys = [(d["topic_id"], -d["topic_proba"]) for d in docs]
        assert keys == sorted(keys)

    def test_get_doctopics_filters(self, tm):
        tid = topic_for(tm, "doctor")
        dist = tm.get_doctopics(topic_ids=[tid])
        assert dist.shape == (10, 3)
        assert (dist.argmax(axis=1) == tid).all()

    def test_get_sorted_docs(self, tm):
        tid = topic_for(tm, "church")
        docs = tm.get_sorted_docs(tid)
        assert len(docs) == 30
        scores = [tm.doc_topics[d["doc_id"], tid] for d in docs]
        assert scores == sorted(scores, reverse=True)
        assert DOC_LABELS[docs[0]["doc_id"]] == "religion"


class TestTopicModelRecommendAndScore:
    def test_recommend(self, tm):
        tm.train_recommender(n_neighbors=5)
        results = tm.recommend(text=SPACE_QUERY, n=5, n_neighbors=5)
        assert len(results) == 5
        assert {DOC_LABELS[d["doc_id"]] for d in results} == {"space"}

    def test_recommend_from_doc_topic(self, tm):
        tm.train_recommender(n_neighbors=5)
        results = tm.recommend(doc_topic=tm.doc_topics[2], n=3, n_neighbors=5)
        assert {DOC_LABELS[d["doc_id"]] for d in results} == {"medicine"}

    @pytest.mark.parametrize("kwargs, msg", [
        ({}, "One of text or doc_topic"),
        ({"text": "rocket", "doc_topic": np.zeros(3)}, "mutually-exclusive"),
        ({"text": ["rocket"]}, "text must be a str"),
        ({"doc_topic": [0.1, 0.2, 0.7]}, "must be a np.ndarray"),
    ])
    def test_recommend_validation(self, tm, kwargs, msg):
        with pytest.raises(ValueError, match=msg):
            tm.recommend(**kwargs)

    def test_score(self, tm):
        tm.train_scorer(topic_ids=[topic_for(tm, "rocket")], n_neighbors=5)
        in_topic, out_of_topic = tm.score(["nasa launch satellite telescope mars",
                                           "nurse hospital surgery patient doctor"])
        assert in_topic > out_of_topic
        np.testing.assert_allclose(tm.score(doc_topics=tm.predict(["nasa mars"])),
                                   tm.score(["nasa mars"]))

    @pytest.mark.parametrize("kwargs, msg", [
        ({}, "One of texts or doc_topics"),
        ({"texts": ["a"], "doc_topics": np.zeros((1, 3))}, "mutually-exclusive"),
        ({"texts": "rocket"}, "list or numpy ndarray"),
        ({"doc_topics": [[0.1, 0.2, 0.7]]}, "must be a np.ndarray"),
    ])
    def test_score_validation(self, tm, kwargs, msg):
        with pytest.raises(ValueError, match=msg):
            tm.score(**kwargs)


# ---------------------------------------------------------------------------
# Regression tests for fixed bugs
# ---------------------------------------------------------------------------

class TestFixedBugs:
    def test_decode_by_line_empty(self, capsys):
        assert U.decode_by_line([b""]) == [""]  # used to divide by the line count (0)
        assert "skipped 0 lines (0.0%)" in capsys.readouterr().out

    def test_get_random_colors(self):
        pytest.importorskip("matplotlib")
        colors = U.get_random_colors(3)
        assert len(colors) == 3 and len(set(colors)) == 3
        assert all(c.startswith("#") and len(c) == 7 for c in colors)
        assert colors[0] == "#ff0000"  # hsv starts at red
        rgba = U.get_random_colors(2, hex_format=False)
        assert rgba.shape == (2, 4)

    def test_classifier_accepts_model(self, fitted):
        clf = Classifier(model=fitted.model)
        assert list(clf.predict(X_CLF_TEST)) == list(Y_CLF_TEST)

    def test_predict_proba_without_model(self):
        with pytest.raises(ValueError, match="call fit or load"):
            Classifier().predict("hello", return_proba=True)

    def test_nbsvm_binary_with_list_labels(self):
        clf = Classifier()
        clf.create_model("nbsvm", vec__binary=True)
        clf.fit(X_CLF[:8], Y_CLF[:8].tolist())
        assert list(clf.predict(X_CLF_TEST[:2])) == [1, 0]

    def test_lda_default_alpha_with_few_topics(self):
        tm = TopicModel(DOCS, **tm_kwargs(model_type="lda"))  # 5 / 3 topics > 1
        assert tm.model.doc_topic_prior == 1.0
        assert TopicModel(DOCS, **tm_kwargs(model_type="lda", n_topics=10)).model \
            .doc_topic_prior == 0.5  # unchanged for >= 5 topics

    def test_chinese_topic_model(self):
        pytest.importorskip("jieba")
        docs = ["我爱自然语言处理，这是一个用于测试的中文句子。",
                "自然语言处理是人工智能的一个重要领域，研究计算机如何理解人类语言。",
                "火箭发射升空，宇航员进入太空轨道，开始执行探索任务。",
                "宇航员在太空站进行科学实验，火箭将补给送往轨道。"]
        tm = TopicModel(docs, n_topics=2, min_df=1, max_df=1.0, max_iter=200, verbose=False)
        words = [w for t in tm.get_topics(n_words=10, as_string=False) for w in t]
        assert "自然语言" in words and "宇航员" in words  # jieba words, not whole sentences
        hard = tm.predict(docs, harden=True)  # predict segments Chinese too
        assert hard[0] == hard[1] != hard[2] == hard[3]

    def test_get_texts(self, tm):
        assert tm.get_texts() == DOCS
        tid = topic_for(tm, "rocket")
        assert tm.get_texts(topic_ids=[tid]) == [d for d, l in zip(DOCS, DOC_LABELS)
                                                 if l == "space"]

    def test_search(self, tm):
        results = tm.search("ROCKET")
        expected = [i for i, d in enumerate(DOCS) if "rocket" in d.split()]
        assert expected and [d["doc_id"] for d in results] == expected
        assert tm.search("ROCKET", case_sensitive=True) == []
        assert tm.search("rock") == []  # whole words only

    def test_search_within_topic(self, tm):
        other = topic_for(tm, "church")
        assert tm.search("rocket", topic_ids=[other]) == []

    def test_save(self, tm, tmp_path):
        import pickle
        fname = str(tmp_path / "tm")
        tm.save(fname)
        with open(fname + ".tm_vect", "rb") as f:
            vect = pickle.load(f)
        with open(fname + ".tm_model", "rb") as f:
            model = pickle.load(f)
        with open(fname + ".tm_params", "rb") as f:
            params = pickle.load(f)
        assert params == {"n_topics": 3, "n_features": tm.n_features, "verbose": False}
        np.testing.assert_allclose(model.transform(vect.transform(DOCS)), tm.predict(DOCS))

    def test_visualize_documents(self, tmp_path, monkeypatch):
        bp = pytest.importorskip("bokeh.plotting")
        monkeypatch.setattr(bp, "show", lambda *a, **k: None)
        docs, labels = make_corpus(n_per_class=14)  # t-SNE needs > 30 docs (perplexity=30)
        tm = TopicModel(docs, **tm_kwargs())
        path = tmp_path / "viz.html"
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # e.g., bokeh deprecations
            tm.visualize_documents(texts=docs, filepath=str(path),
                                   extra_info={"label": labels})
        assert path.exists()

    @pytest.mark.parametrize("kwargs, msg", [
        ({}, "One of texts or doc_topics"),
        ({"texts": DOCS, "doc_topics": np.zeros((30, 3))}, "mutually-exclusive"),
        ({"texts": DOCS, "colors": ["#fff"]}, "length of colors"),
        ({"texts": DOCS, "extra_info": {"x": DOCS}}, 'cannot use "x"'),
        ({"texts": DOCS, "extra_info": {"label": ["a"]}}, "same size"),
    ])
    def test_visualize_documents_validation(self, tm, kwargs, msg):
        # These checks run before the bokeh import, so they need no bokeh.
        with pytest.raises(ValueError, match=msg):
            tm.visualize_documents(**kwargs)

    def test_visualize_documents_without_bokeh(self, tm, monkeypatch):
        import builtins
        real_import = builtins.__import__

        def no_bokeh(name, *args, **kwargs):
            if name.startswith("bokeh"):
                raise ImportError(name)
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", no_bokeh)
        with pytest.warns(UserWarning, match="requires bokeh"):
            assert tm.visualize_documents(texts=DOCS) is None
