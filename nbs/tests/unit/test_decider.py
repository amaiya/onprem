"""Mocked unit tests for onprem.pipelines.decider (no server or LLM required)."""

import pytest

from onprem.pipelines.decider import Decider, SystemOneResponse


@pytest.fixture(autouse=True)
def clear_decider_env(monkeypatch):
    """Ensure Decider's env-var fallbacks don't leak in from the user's shell."""
    for var in ("TYPESAFE_BASE_URL", "TYPESAFE_DEFAULT_MODEL", "TYPESAFE_API_KEY",
                "DECIDER_PROTOCOL", "TYPESAFE_CA_BUNDLE"):
        monkeypatch.delenv(var, raising=False)


def make_decider(monkeypatch, response, **kwargs):
    """Build a Decider whose only network method (`_post`) returns `response`.

    Returns the decider and a list that records every payload sent.
    """
    d = Decider(api_key="test", **kwargs)
    sent = []

    def fake_post(payload):
        sent.append(payload)
        return response

    monkeypatch.setattr(d, "_post", fake_post)
    return d, sent


# ---------------------------------------------------------------------------
# /v1/systemone protocol (default)
# ---------------------------------------------------------------------------

SYSTEMONE_RESPONSE = {
    "model": "test-model",
    "usage": {"total_tokens": 1},
    "answers": {
        "noul_0": {"type": "noul", "noul": 0.98, "confidence": 0.9},
        "choice_0": {
            "type": "choice",
            "choice": "billing",
            "probabilities": {"billing": 0.98, "technical": 0.01, "other": 0.01},
        },
        "score_0": {"type": "score", "score": 3, "legend": "high"},
    },
}


class TestSystemOneProtocol:

    @pytest.fixture
    def decider(self, monkeypatch):
        return make_decider(monkeypatch, SYSTEMONE_RESPONSE,
                            base_url="http://localhost:9999", model="test-model")

    def test_ask_parses_response(self, decider):
        d, _ = decider
        resp = d.ask(
            "I was charged twice. Please refund.",
            nouls=["Does the customer ask for a refund?"],
            choices=[("Which team should handle this?", ["billing", "technical", "other"])],
            scores=[("How urgent is this?", ["low", "medium", "high"])],
        )
        assert isinstance(resp, SystemOneResponse)
        assert resp.model == "test-model"
        assert resp.answers["noul_0"].noul == pytest.approx(0.98)
        assert resp.answers["choice_0"].choice == "billing"
        assert resp.answers["score_0"].score == 3

    def test_ask_builds_payload(self, decider):
        d, sent = decider
        d.ask(
            "I was charged twice. Please refund.",
            nouls=["Does the customer ask for a refund?"],
            choices=[("Which team should handle this?", ["billing", "technical", "other"])],
            scores=[("How urgent is this?", ["low", "medium", "high"])],
        )
        payload = sent[0]
        assert payload["model"] == "test-model"
        assert payload["state"].startswith("I was charged twice")
        q = payload["questions"]
        assert q["noul_0"]["type"] == "noul"
        assert q["choice_0"]["type"] == "choice"
        assert set(q["choice_0"]["criteria"]) == {"billing", "technical", "other"}
        assert q["score_0"]["type"] == "score"
        assert q["score_0"]["criteria"] == ["low", "medium", "high"]

    def test_convenience_methods(self, decider):
        d, _ = decider
        assert d.noul("state", "ask?") == pytest.approx(0.98)
        probs = d.choice("state", "which team?", ["billing", "technical", "other"])
        assert probs["billing"] == 0.98


# ---------------------------------------------------------------------------
# /v1/decisions (OpenAI) protocol
# ---------------------------------------------------------------------------

DECISIONS_RESPONSE = {
    "model": "gpt-6-luna",
    "answers": [
        {"type": "predicate", "name": "noul_0", "probability": 0.92},
        {
            "type": "choice", "name": "choice_0", "choice": "billing",
            "probabilities": [
                {"value": "billing", "probability": 0.95},
                {"value": "other", "probability": 0.05},
            ],
            "confidence": 0.93,
        },
        {"type": "score", "name": "score_0", "score": 1.4},
    ],
}


class TestDecisionsProtocol:

    @pytest.fixture
    def decider(self, monkeypatch):
        return make_decider(monkeypatch, DECISIONS_RESPONSE,
                            base_url="https://api.openai.com", model="gpt-6-luna",
                            protocol="decisions")

    def ask(self, d):
        return d.ask(
            "I was charged twice.",
            nouls=["Does the customer ask for a refund?"],
            choices=[("Which team?", ["billing", "other"])],
            scores=[("How urgent?", ["low", "medium", "high"])],
        )

    def test_endpoint(self, decider):
        d, _ = decider
        assert d.endpoint.endswith("/v1/decisions")

    def test_request_translated_to_openai_shape(self, decider):
        d, sent = decider
        self.ask(d)
        dp = sent[0]
        assert dp["input"] == "I was charged twice."           # state -> input
        assert isinstance(dp["questions"], list)                # map -> list
        assert {q["type"] for q in dp["questions"]} == {"predicate", "choice", "score"}
        choice_q = next(q for q in dp["questions"] if q["type"] == "choice")
        assert choice_q["choices"][0] == {"value": "billing", "description": ""}
        score_q = next(q for q in dp["questions"] if q["type"] == "score")
        assert score_q["levels"][0] == {"label": "low", "description": ""}

    def test_response_normalized(self, decider):
        d, _ = decider
        rd = self.ask(d)
        assert rd.answers["noul_0"].noul == pytest.approx(0.92)   # probability -> noul
        assert rd.answers["choice_0"].choice == "billing"
        assert rd.answers["choice_0"].probabilities == {"billing": 0.95, "other": 0.05}
        assert rd.answers["score_0"].score == pytest.approx(1.4)

    def test_convenience_methods(self, decider):
        d, _ = decider
        assert d.noul("s", "q?") == pytest.approx(0.92)
        assert d.choice("s", "q?", ["billing", "other"])["billing"] == 0.95


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

class TestValidation:

    def test_ask_requires_questions(self):
        d = Decider(base_url="http://localhost:9999", model="test-model", api_key="test")
        with pytest.raises(ValueError):
            d.ask("state")

    def test_missing_base_url(self):
        with pytest.raises(ValueError):
            Decider()

    def test_invalid_protocol(self):
        with pytest.raises(ValueError):
            Decider(base_url="http://x", model="m", protocol="bogus")
