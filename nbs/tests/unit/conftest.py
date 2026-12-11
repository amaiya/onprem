"""
Shared fixtures for onprem's mocked unit tests.

These tests never download models, call LLM APIs, or touch ~/onprem_data.
LLM calls are served by `FakeChatModel`, which returns scripted responses
and records every call so tests can assert on the exact prompts sent.
Vector stores use `FakeEmbeddings` (via the `fake_embeddings` fixture)
instead of a sentence-transformers model.
"""

import hashlib
import os

# Keep the unit tests offline: litellm otherwise starts a background thread that
# downloads its model cost map. Must run before anything imports litellm.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

# The autouse `isolated_env` fixture below points HOME at a temp dir, which would also hide
# the Hugging Face cache and force tests that load a model (e.g., test_workflows.py's
# embedding model) to re-download it every run. Pin the cache to the real location first.
os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))

# Slower tests that build real document stores. They're skipped when a directory is
# collected (`pytest`, `pytest nbs/tests`) but run when named explicitly:
#   pytest nbs/tests/unit/test_workflows.py
collect_ignore = ["test_workflows.py"]

import numpy as np
import pytest
from typing import Any, Callable, List, Optional, Union
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field


Responder = Union[str, Callable[[str], str]]


class FakeChatModel(BaseChatModel):
    """
    Scripted LangChain chat model.

    - `responses`: list of strings (or callables taking the prompt text and
      returning a string), consumed in order. The last one is reused once the
      list is exhausted.
    - `calls`: one dict per invocation with keys `messages`, `text`, `stop`,
      and `kwargs`.

    Like most non-OpenAI backends, it does not implement native structured
    output, so `with_structured_output` raises NotImplementedError.
    """

    responses: List[Any] = Field(default_factory=lambda: ["fake response"])
    calls: List[dict] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake-chat-model"

    @property
    def last_prompt(self) -> str:
        return self.calls[-1]["text"] if self.calls else ""

    @property
    def prompts(self) -> List[str]:
        return [c["text"] for c in self.calls]

    def _next_response(self, text: str) -> str:
        idx = min(len(self.calls) - 1, len(self.responses) - 1)
        response = self.responses[idx]
        return response(text) if callable(response) else response

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager=None,
        **kwargs: Any,
    ) -> ChatResult:
        text = "\n".join(
            m.content if isinstance(m.content, str) else str(m.content) for m in messages
        )
        self.calls.append(
            {"messages": list(messages), "text": text, "stop": stop, "kwargs": kwargs}
        )
        message = AIMessage(content=self._next_response(text))
        return ChatResult(generations=[ChatGeneration(message=message)])


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    """
    Point HOME at a temp dir so `get_datadir()` never touches the real
    ~/onprem_data, and provide dummy API keys so cloud clients can be
    constructed without network access or real credentials.
    """
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))  # Windows
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy")
    return home


@pytest.fixture
def make_llm():
    """
    Factory returning an `onprem.LLM` whose backend is a `FakeChatModel`.

    Usage:
        llm = make_llm(["first answer", "second answer"], prompt_template=None)
        llm.prompt("hi")              # -> "first answer"
        llm.llm.calls                 # -> recorded invocations
    """
    from onprem import LLM

    def _make(responses: Optional[List[Responder]] = None,
              model_url: str = "openai/gpt-4o-mini",
              **kwargs) -> LLM:
        kwargs.setdefault("mute_stream", True)
        llm = LLM(model_url=model_url, **kwargs)
        llm.llm = FakeChatModel(responses=list(responses or ["fake response"]))
        return llm

    return _make


@pytest.fixture
def fake_llm(make_llm):
    """An `onprem.LLM` backed by a FakeChatModel with a single default response."""
    return make_llm()


class FakeEmbeddings(Embeddings):
    """
    Deterministic, offline embedding model: a bag-of-words hashed into a small
    vector. Texts sharing words get high cosine similarity, which is enough to
    make semantic-search ordering predictable without sentence-transformers.
    """

    dim = 64

    def _embed(self, text: str) -> List[float]:
        vec = np.zeros(self.dim)
        for word in text.lower().split():
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        return vec.tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)


@pytest.fixture
def fake_embeddings(monkeypatch):
    """
    Make every VectorStore use `FakeEmbeddings` instead of loading a
    sentence-transformers model, and disable NLTK noun-phrase query
    augmentation (which may try to download data on first use).
    """
    from onprem.ingest.stores.base import VectorStore

    monkeypatch.setattr(VectorStore, "init_embedding_model",
                        lambda self, **kwargs: setattr(self, "embeddings", FakeEmbeddings()))
    monkeypatch.setattr("onprem.utils.extract_noun_phrases", lambda text: [])
    return FakeEmbeddings
