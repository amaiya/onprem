"""Mocked unit tests for onprem.pipelines (RAG, Summarizer, Extractor, KVRouter)."""

import json
from typing import List

import pytest
from langchain_core.documents import Document
from pydantic import BaseModel, Field

from onprem.pipelines import Extractor, KVRouter, RAGPipeline, Summarizer


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------

class FakeVectorStore:
    """
    In-memory stand-in for a VectorStore: returns pre-scored documents.
    Like real stores, each search returns fresh Document objects.
    """

    def __init__(self, docs: List[Document]):
        self.docs = docs
        self.searches = []

    def get_size(self):
        return len(self.docs)

    def semantic_search(self, query, filters=None, where_document=None, limit=4, **kwargs):
        self.searches.append({"query": query, "filters": filters, "limit": limit})
        results = self.docs
        if filters:
            results = [d for d in results
                       if all(d.metadata.get(k) == v for k, v in filters.items())]
        return [Document(page_content=d.page_content, metadata=dict(d.metadata))
                for d in results[:limit]]


def doc(text, source="/data/a.txt", score=0.9, **meta):
    return Document(page_content=text, metadata={"source": source, "score": score, **meta})


@pytest.fixture
def rag_llm(make_llm):
    """Factory: LLM with scripted responses and a fake vector store attached."""
    def _make(responses, docs):
        llm = make_llm(responses)
        llm.vectorstore = FakeVectorStore(docs)
        return llm
    return _make


# ---------------------------------------------------------------------------
# RAGPipeline
# ---------------------------------------------------------------------------

class TestRAGPipeline:
    def test_ask_builds_prompt_from_retrieved_context(self, rag_llm):
        llm = rag_llm(["42"], [doc("The answer is 42."), doc("Unrelated.")])
        result = llm.ask("What is the answer?", table_k=0)

        assert result["answer"] == "42"
        assert result["question"] == "What is the answer?"
        assert len(result["source_documents"]) == 2
        prompt = llm.llm.last_prompt
        assert "The answer is 42." in prompt and "Question: What is the answer?" in prompt

    def test_score_threshold_filters_sources(self, rag_llm):
        llm = rag_llm(["ok"], [doc("HIGH_SCORE_DOC", score=0.9), doc("LOW_SCORE_DOC", score=0.1)])
        result = llm.ask("q", score_threshold=0.5, table_k=0)
        assert [d.page_content for d in result["source_documents"]] == ["HIGH_SCORE_DOC"]
        assert "LOW_SCORE_DOC" not in llm.llm.last_prompt

    def test_limit_defaults_to_rag_num_source_docs(self, rag_llm):
        llm = rag_llm(["ok"], [doc(f"d{i}") for i in range(10)])
        llm.rag_num_source_docs = 3
        assert len(llm.ask("q", table_k=0)["source_documents"]) == 3

    def test_table_docs_retrieved_with_table_filter(self, rag_llm):
        llm = rag_llm(["ok"], [doc("text"), doc("| a | b |", table=True)])
        result = llm.ask("q", table_k=1, table_score_threshold=0.0)
        table_search = llm.vectorstore.searches[-1]
        assert table_search["filters"] == {"table": True}
        assert table_search["query"] == "q (table)"
        assert any(d.metadata.get("table") for d in result["source_documents"])

    def test_folders_restrict_sources(self, rag_llm):
        llm = rag_llm(["ok"], [doc("in", source="/keep/x.txt"),
                               doc("out", source="/drop/y.txt")])
        result = llm.ask("q", folders=["/keep"], table_k=0)
        assert [d.page_content for d in result["source_documents"]] == ["in"]

    def test_explicit_contexts_skip_retrieval(self, rag_llm):
        llm = rag_llm(["ok"], [doc("should not be used")])
        result = llm.ask("q", contexts=["ctx one", "ctx two"])
        assert llm.vectorstore.searches == []
        assert "ctx one\n\nctx two" in llm.llm.last_prompt
        assert all(d.metadata["source"] == "<SUBANSWER>" for d in result["source_documents"])

    def test_custom_qa_template(self, rag_llm):
        llm = rag_llm(["ok"], [doc("ctx")])
        llm.ask("q", qa_template="C={context} Q={question}", table_k=0)
        assert llm.llm.last_prompt == "C=ctx Q=q"

    def test_selfask_decomposes_and_merges(self, rag_llm):
        subqs = json.dumps({"items": [{"sub_question": "sub A"}, {"sub_question": "sub B"}]})
        llm = rag_llm(["yes", subqs, "answer A", "answer B", "final"], [doc("ctx")])

        result = llm.ask("Compare A and B in detail please", selfask=True, table_k=0)

        assert result["answer"] == "final"
        assert "answer A\n\nanswer B" in llm.llm.last_prompt
        assert {d.metadata["subquestion"] for d in result["source_documents"]} == {"sub A", "sub B"}

    def test_decompose_question_falls_back_on_bad_json(self, make_llm):
        rag = RAGPipeline(make_llm(["not json"]))
        with pytest.warns(UserWarning, match="Could not parse subquestions"):
            assert rag.decompose_question("original?") == ["original?"]

    @pytest.mark.parametrize("output,expected", [("Yes", True), ("no", False)])
    def test_needs_followup(self, make_llm, output, expected):
        assert RAGPipeline(make_llm([output])).needs_followup("q") is expected


class TestKVRouter:
    @pytest.fixture
    def router(self, make_llm):
        def _make(response):
            return KVRouter("folder", {"sotu": "State of the Union", "hr": "HR policies"},
                            llm=make_llm([response]))
        return _make

    def test_routes_to_matching_category(self, router):
        r = router('{"category": "SOTU"}')
        assert r.route("What did the president say?") == {"folder": "sotu"}
        assert "- hr: HR policies" in r.llm.llm.last_prompt

    def test_none_category(self, router):
        assert router('{"category": "none"}').route("q") is None

    def test_fuzzy_match(self, router):
        assert router('{"category": "probably hr"}').route("q") == {"folder": "hr"}

    def test_unparseable_output_returns_none(self, router):
        with pytest.warns(UserWarning):
            assert router("gibberish").route("q") is None

    def test_router_filters_applied_in_ask(self, rag_llm):
        llm = rag_llm(['{"category": "hr"}', "answer"],
                      [doc("vacation", folder="hr"), doc("speech", folder="sotu")])
        router = KVRouter("folder", {"hr": "HR", "sotu": "SOTU"}, llm=llm)
        result = llm.ask("How much vacation?", router=router, table_k=0)
        assert [d.page_content for d in result["source_documents"]] == ["vacation"]


# ---------------------------------------------------------------------------
# Summarizer
# ---------------------------------------------------------------------------

class TestSummarizer:
    def test_requires_exactly_one_input(self, fake_llm):
        with pytest.raises(ValueError, match="exactly one"):
            Summarizer(fake_llm).summarize()

    def test_map_reduce_maps_each_chunk_then_reduces(self, make_llm):
        llm = make_llm(["s1", "s2", "s3", "FINAL"])
        result = Summarizer(llm).summarize(raw_text="a" * 25, chunk_size=10)

        assert result["output_text"] == "FINAL"
        assert len(result["input_documents"]) == 3
        assert len(llm.llm.calls) == 4  # 3 maps + 1 reduce
        assert "s1\n\ns2\n\ns3" in llm.llm.last_prompt

    def test_map_reduce_single_chunk_skips_reduce(self, make_llm):
        llm = make_llm(["only summary"])
        result = Summarizer(llm).summarize(raw_text="short text", chunk_size=1000)
        assert result["output_text"] == "only summary"
        assert len(llm.llm.calls) == 1

    def test_max_chunks_to_use(self, make_llm):
        llm = make_llm(["s"])
        result = Summarizer(llm).summarize(raw_text="x" * 100, chunk_size=10, max_chunks_to_use=2)
        assert len(result["input_documents"]) == 2

    def test_refine_carries_summary_forward(self, make_llm):
        llm = make_llm(["v1", "v2", "v3"])
        summary = Summarizer(llm).summarize(raw_text="a" * 30, chunk_size=10, strategy="refine")
        assert summary == "v3"
        assert "existing summary up to a certain point: v2" in llm.llm.last_prompt

    def test_prompt_template_wraps_prompts(self, make_llm):
        llm = make_llm(["s"])
        Summarizer(llm, prompt_template="<<{prompt}>>").summarize(raw_text="hi")
        assert llm.llm.last_prompt.startswith("<<") and llm.llm.last_prompt.endswith(">>")

    def test_llm_prompt_template_applied_once(self, make_llm):
        llm = make_llm(["s"], prompt_template="[T] {prompt}")
        Summarizer(llm).summarize(raw_text="hi")
        assert llm.llm.last_prompt.count("[T]") == 1

    # -- token counting used for token_max grouping --------------------------

    def test_count_tokens_skips_langchain_gpt2_default(self, make_llm, monkeypatch):
        # LangChain's default tokenizer downloads GPT-2 from Hugging Face and
        # returns 0 when offline; models without their own tokenizer must use
        # the chars/4 estimate instead.
        import langchain_core.language_models.base as lc_base

        def no_gpt2(text):
            raise AssertionError("GPT-2 fallback tokenizer should not be used")

        monkeypatch.setattr(lc_base, "_get_token_ids_default_method", no_gpt2)
        assert Summarizer(make_llm())._count_tokens("a" * 40) == 10

    def test_count_tokens_uses_model_tokenizer(self, make_llm, monkeypatch):
        llm = make_llm()
        monkeypatch.setattr(type(llm.llm), "get_num_tokens", lambda self, text: 123, raising=False)
        assert Summarizer(llm)._count_tokens("anything") == 123

    def test_count_tokens_uses_custom_get_token_ids(self, make_llm):
        llm = make_llm()
        llm.llm.custom_get_token_ids = lambda text: text.split()
        assert Summarizer(llm)._count_tokens("one two three") == 3

    def test_count_tokens_uses_onprem_backend_tokenizer(self, make_llm):
        class Backend:  # like onprem's LlamaCpp/HFPipeline wrappers
            def get_num_tokens(self, text):
                return 7

        llm = make_llm()
        llm.llm = Backend()
        assert Summarizer(llm)._count_tokens("anything") == 7

    def test_count_tokens_falls_back_when_tokenizer_returns_zero(self, make_llm):
        class Backend:
            def get_num_tokens(self, text):
                return 0

        llm = make_llm()
        llm.llm = Backend()
        assert Summarizer(llm)._count_tokens("a" * 40) == 10

    def test_map_reduce_groups_by_token_max_offline(self, make_llm, monkeypatch):
        # With a 0-token counter, every summary fit in one group and token_max
        # was ignored; chars/4 must keep groups within token_max.
        import langchain_core.language_models.base as lc_base
        monkeypatch.setattr(lc_base, "_get_token_ids_default_method", lambda text: [])
        llm = make_llm(["x" * 40] * 4 + ["r1", "r2", "FINAL"])
        result = Summarizer(llm).summarize(raw_text="a" * 40, chunk_size=10, token_max=20)
        assert result["output_text"] == "FINAL"
        assert len(llm.llm.calls) == 7  # 4 maps + 2 reduces (pairs of 10-token summaries) + 1 final

    def test_summarizer_template_overrides_llm_template(self, make_llm):
        llm = make_llm(["s"], prompt_template="[LLM] {prompt}")
        Summarizer(llm, prompt_template="[SUM] {prompt}").summarize(raw_text="hi")
        assert llm.llm.last_prompt.startswith("[SUM] ") and "[LLM]" not in llm.llm.last_prompt

    def test_split_text_with_overlap(self, fake_llm):
        assert Summarizer(fake_llm)._split_text("abcdefgh", 4, 2) == ["abcd", "cdef", "efgh", "gh"]

    def test_summarize_file(self, make_llm, tmp_path):
        f = tmp_path / "doc.txt"
        f.write_text("Some content to summarize.")
        result = Summarizer(make_llm(["sum"])).summarize(str(f))
        assert result["output_text"] == "sum"


# ---------------------------------------------------------------------------
# Extractor
# ---------------------------------------------------------------------------

class Item(BaseModel):
    name: str = Field(description="item name")


class ItemList(BaseModel):
    items: List[Item] = Field(default=[])


class TestExtractorApply:
    CONTENT = "First paragraph about apples.\n\nSecond about bananas.\n\nThird about cars."

    def test_requires_exactly_one_input(self, fake_llm):
        with pytest.raises(ValueError):
            Extractor(fake_llm).apply("{text}")

    def test_applies_prompt_per_paragraph(self, make_llm):
        llm = make_llm([lambda p: p.split(":")[-1].strip().upper()])
        df = Extractor(llm).apply("Extract: {text}", content=self.CONTENT)
        assert list(df["Texts"]) == self.CONTENT.split("\n\n")
        assert df["Extractions"].iloc[0] == "FIRST PARAGRAPH ABOUT APPLES."

    def test_filter_and_clean_fns(self, make_llm):
        llm = make_llm(["x"])
        df = Extractor(llm).apply("E: {text}", content=self.CONTENT,
                                  filter_fn=lambda t: "banana" not in t,
                                  clean_fn=str.lower)
        assert list(df["Texts"]) == ["first paragraph about apples.", "third about cars."]
        assert len(llm.llm.calls) == 2

    def test_pydantic_model_outputs_json(self, make_llm):
        llm = make_llm(['{"name": "apple"}'])
        df = Extractor(llm).apply("E: {text}", content="One paragraph.", pydantic_model=Item)
        assert json.loads(df["Extractions"].iloc[0]) == {"name": "apple"}

    def test_prompt_template_wraps_extraction_prompt(self, make_llm):
        llm = make_llm(["x"], prompt_template="[INST] {prompt} [/INST]")
        Extractor(llm).apply("E: {text}", content="Hello.")
        assert llm.llm.last_prompt == "[INST] E: Hello. [/INST]"

    def test_prompt_template_applied_once_with_pydantic_model(self, make_llm):
        llm = make_llm(['{"name": "apple"}'], prompt_template="[INST] {prompt} [/INST]")
        Extractor(llm).apply("E: {text}", content="Hello.", pydantic_model=Item)
        assert llm.llm.last_prompt.count("[INST]") == 1

    def test_loads_text_file(self, make_llm, tmp_path):
        f = tmp_path / "doc.txt"
        f.write_text("Para one.\n\nPara two.")
        df = Extractor(make_llm(["x"])).apply("E: {text}", fpath=str(f))
        assert len(df) == 2


class TestExtractorStructured:
    def test_return_formats(self, make_llm):
        payload = '{"items": [{"name": "a"}, {"name": "b"}]}'
        for return_as, check in [
            ("model", lambda r: isinstance(r, ItemList) and len(r.items) == 2),
            ("dict", lambda r: r == {"items": [{"name": "a"}, {"name": "b"}]}),
            ("json", lambda r: json.loads(r)["items"][1]["name"] == "b"),
        ]:
            llm = make_llm([payload])
            result = Extractor(llm).extract_structured(
                "Extract from: {text}", ItemList, content="doc",
                return_as=return_as, use_pydantic_fallback=True)
            assert check(result), return_as

    def test_text_appended_when_no_placeholder(self, make_llm):
        llm = make_llm(['{"items": []}'])
        Extractor(llm).extract_structured("Extract items.", ItemList, content="BODY",
                                          use_pydantic_fallback=True)
        assert "Extract items.\n\nBODY" in llm.llm.last_prompt

    def test_max_length_truncates(self, make_llm):
        llm = make_llm(['{"items": []}'])
        Extractor(llm).extract_structured("{text}", ItemList, content="abcdefghij",
                                          max_length=4, use_pydantic_fallback=True)
        assert "abcd" in llm.llm.last_prompt and "abcde" not in llm.llm.last_prompt

    def test_invalid_return_as(self, fake_llm):
        with pytest.raises(ValueError, match="return_as"):
            Extractor(fake_llm).extract_structured("{text}", ItemList, content="x", return_as="xml")

    def test_local_api_uses_vllm_json_schema(self, make_llm):
        llm = make_llm(['{"items": [{"name": "a"}]}'], model_url="http://localhost:8000/v1")
        result = Extractor(llm).extract_structured("{text}", ItemList, content="doc")

        assert isinstance(result, ItemList) and result.items[0].name == "a"
        fmt = llm.llm.calls[-1]["kwargs"]["response_format"]
        assert fmt["type"] == "json_schema" and fmt["json_schema"]["name"] == "itemlist"
