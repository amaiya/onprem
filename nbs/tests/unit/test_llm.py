"""Mocked unit tests for onprem.llm (no models, no network)."""

import pytest
from pydantic import BaseModel

from onprem.llm.base import LLM, ZEPHYR_PROMPT_TEMPLATE, URL2NAME


class Person(BaseModel):
    name: str
    age: int


# ---------------------------------------------------------------------------
# Backend selection
# ---------------------------------------------------------------------------

class TestBackendSelection:
    def test_litellm_provider_uses_chatlitellm(self):
        llm = LLM(model_url="openai/gpt-4o-mini", mute_stream=True)
        assert type(llm.llm).__name__ == "ChatLiteLLM"
        assert llm.llm.model == "openai/gpt-4o-mini"
        assert llm.is_openai_model()
        assert not llm.is_local()

    def test_local_api_uses_chatopenai(self):
        llm = LLM(model_url="http://localhost:8000/v1", mute_stream=True)
        assert type(llm.llm).__name__ == "ChatOpenAI"
        assert llm.is_local_api()
        assert llm.llm.openai_api_base == "http://localhost:8000/v1"

    def test_ollama_is_rewritten_to_ollama_chat(self):
        llm = LLM(model_url="ollama/llama3.2", mute_stream=True)
        assert llm.model_url == "ollama_chat/llama3.2"
        assert llm.llm.model == "ollama_chat/llama3.2"

    def test_max_tokens_omitted_by_default(self):
        llm = LLM(model_url="openai/gpt-4o-mini", mute_stream=True)
        assert llm.llm.max_tokens is None

    def test_max_tokens_forwarded_when_set(self):
        llm = LLM(model_url="openai/gpt-4o-mini", mute_stream=True, max_tokens=77)
        assert llm.llm.max_tokens == 77

    def test_model_url_and_model_id_are_mutually_exclusive(self):
        with pytest.raises(ValueError, match="mutually-exclusive"):
            LLM(model_url="openai/gpt-4o-mini", model_id="some/model", mute_stream=True)

    def test_mute_stream_disables_streaming_callbacks(self):
        llm = LLM(model_url="openai/gpt-4o-mini", mute_stream=True)
        assert llm.callbacks == []
        assert llm.llm.streaming is False

    def test_llm_is_loaded_once(self):
        llm = LLM(model_url="openai/gpt-4o-mini", mute_stream=True)
        assert llm.load_llm() is llm.load_llm()


class TestProcessService:
    @pytest.mark.parametrize("url,expected", [
        ("openai/gpt-4o", "openai/gpt-4o"),
        ("ollama/llama3:8b", "ollama/llama3:8b"),  # ':' in a tag must not split
        ("http://localhost:8000/v1", None),
        (None, None),
    ])
    def test_process_service(self, fake_llm, url, expected):
        assert fake_llm.process_service(url) == expected

    def test_govcloud_bedrock_scheme_separator(self, fake_llm):
        assert fake_llm.process_service("govcloud-bedrock://anthropic.claude") == "anthropic.claude"

    def test_govcloud_bedrock_slash_separator(self, fake_llm):
        assert fake_llm.process_service("govcloud-bedrock/anthropic.claude") == "anthropic.claude"

    def test_govcloud_bedrock_model_id_with_version_suffix(self, fake_llm):
        # Bedrock IDs often contain ':' (e.g., '-v1:0'), which must be kept
        url = "govcloud-bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0"
        assert fake_llm.process_service(url) == "anthropic.claude-3-5-sonnet-20240620-v1:0"

    @pytest.mark.parametrize("url", ["govcloud-bedrock://anthropic.claude",
                                     "govcloud-bedrock/anthropic.claude"])
    def test_govcloud_bedrock_backend_gets_bare_model_id(self, monkeypatch, url):
        created = {}

        class RecordingBedrock:
            def __init__(self, model_id, **kwargs):
                created["model_id"] = model_id

        monkeypatch.setattr("onprem.llm.base.ChatGovCloudBedrock", RecordingBedrock)
        monkeypatch.setattr(LLM, "_prepare_llm_kwargs", lambda self, cls: {})
        llm = LLM(model_url=url, mute_stream=True)
        assert llm.is_govcloud_bedrock()
        assert created == {"model_id": "anthropic.claude"}


class TestLocalModels:
    """llama.cpp paths, with the download and the backend mocked out."""

    @pytest.fixture(autouse=True)
    def fake_llama_cpp(self, monkeypatch):
        # LLM.__init__ imports llama_cpp only to check it's installed. It isn't part
        # of onprem[all] (CI doesn't have it), so stub it out.
        import sys
        import types
        stub = types.ModuleType("llama_cpp")
        stub.Llama = object
        monkeypatch.setitem(sys.modules, "llama_cpp", stub)

    def test_default_model_triggers_download(self, monkeypatch):
        calls = []
        monkeypatch.setattr(LLM, "download_model",
                            classmethod(lambda cls, url, **kw: calls.append((url, kw))))
        monkeypatch.setattr(LLM, "load_llm", lambda self: None)

        llm = LLM(confirm=False)

        assert llm.model_name.endswith(".gguf")
        assert llm.is_llamacpp()
        assert len(calls) == 1 and calls[0][1]["confirm"] is False
        # default GGUF models get their known prompt template
        assert llm.prompt_template == ZEPHYR_PROMPT_TEMPLATE

    def test_known_url_maps_to_default_model(self, monkeypatch):
        monkeypatch.setattr(LLM, "download_model", classmethod(lambda cls, *a, **kw: None))
        monkeypatch.setattr(LLM, "load_llm", lambda self: None)
        url, name = next(iter(URL2NAME.items()))

        llm = LLM(model_url=url)

        assert llm.model_name == url.split("/")[-1]
        assert llm.prompt_template is not None

    def test_existing_model_file_is_not_downloaded(self, tmp_path, monkeypatch):
        (tmp_path / "custom.gguf").write_bytes(b"x")
        monkeypatch.setattr(LLM, "download_model",
                            classmethod(lambda cls, *a, **kw: pytest.fail("should not download")))
        monkeypatch.setattr(LLM, "load_llm", lambda self: None)

        llm = LLM(model_url="custom.gguf", model_download_path=str(tmp_path))

        assert llm.check_model() == str(tmp_path / "custom.gguf")
        assert llm.prompt_template is None  # custom GGUF uses its embedded template

    def test_truncated_model_file_is_rejected(self, tmp_path, monkeypatch):
        (tmp_path / "tiny.gguf").write_bytes(b"x" * 10)
        with pytest.raises(ValueError, match="fully downloaded"):
            LLM(model_url="tiny.gguf", model_download_path=str(tmp_path))

    def test_download_declined_warns(self, tmp_path, monkeypatch):
        monkeypatch.setattr("builtins.input", lambda msg: "n")
        monkeypatch.setattr("onprem.llm.base.download",
                            lambda *a, **kw: pytest.fail("should not download"))
        with pytest.warns(UserWarning, match="was not downloaded"):
            LLM.download_model("https://example.com/m.gguf",
                               model_download_path=str(tmp_path))


# ---------------------------------------------------------------------------
# prompt()
# ---------------------------------------------------------------------------

class TestPrompt:
    def test_returns_model_text(self, make_llm):
        llm = make_llm(["Paris"])
        assert llm.prompt("Capital of France?") == "Paris"
        assert llm.llm.last_prompt == "Capital of France?"

    def test_constructor_prompt_template_applied(self, make_llm):
        llm = make_llm(prompt_template="<s>[INST] {prompt} [/INST]")
        llm.prompt("hello")
        assert llm.llm.last_prompt == "<s>[INST] hello [/INST]"

    def test_call_prompt_template_overrides_constructor(self, make_llm):
        llm = make_llm(prompt_template="A: {prompt}")
        llm.prompt("hello", prompt_template="B: {prompt}")
        assert llm.llm.last_prompt == "B: hello"

    def test_braces_in_prompt_are_preserved(self, make_llm):
        llm = make_llm(prompt_template="T: {prompt}")
        llm.prompt('return {"a": 1}')
        assert llm.llm.last_prompt == 'T: return {"a": 1}'

    def test_constructor_stop_used_by_default(self, make_llm):
        llm = make_llm(stop=["\n\n"])
        llm.prompt("hi")
        assert llm.llm.calls[-1]["stop"] == ["\n\n"]

    def test_call_stop_overrides_constructor(self, make_llm):
        llm = make_llm(stop=["\n\n"])
        llm.prompt("hi", stop=["END"])
        assert llm.llm.calls[-1]["stop"] == ["END"]

    def test_message_list_prompt(self, make_llm):
        llm = make_llm(["ok"], prompt_template="IGNORED {prompt}")
        msgs = [{"role": "system", "content": "be brief"},
                {"role": "user", "content": "hi"}]
        assert llm.prompt(msgs) == "ok"
        sent = llm.llm.calls[-1]["messages"]
        assert [m.content for m in sent] == ["be brief", "hi"]
        assert "IGNORED" not in llm.llm.last_prompt  # templates only apply to strings

    def test_image_prompt_is_base64_encoded(self, make_llm, tmp_path):
        img = tmp_path / "x.jpg"
        img.write_bytes(b"\xff\xd8fakejpeg")
        llm = make_llm(["a cat"])
        assert llm.prompt("describe", image_path_or_url=str(img)) == "a cat"
        content = llm.llm.calls[-1]["messages"][0].content
        assert content[0] == {"type": "text", "text": "describe"}
        assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")

    def test_document_prompt_builds_document_block(self, make_llm, tmp_path):
        pdf = tmp_path / "x.pdf"
        pdf.write_bytes(b"%PDF-1.4 fake")
        llm = make_llm(["summary"])
        llm.prompt("summarize", document_path_or_url=str(pdf))
        block = llm.llm.calls[-1]["messages"][0].content[1]
        assert block["type"] == "document"
        assert block["source"]["media_type"] == "application/pdf"

    def test_aprompt(self, make_llm):
        import asyncio
        llm = make_llm(["async ok"], prompt_template="T: {prompt}")
        assert asyncio.run(llm.aprompt("hi")) == "async ok"
        assert llm.llm.last_prompt == "T: hi"

    def test_aprompt_message_list(self, make_llm):
        import asyncio
        llm = make_llm(["async ok"])
        assert asyncio.run(llm.aprompt([{"role": "user", "content": "hi"}])) == "async ok"

    def test_aprompt_response_format_fallback(self, make_llm):
        # pydantic_prompt fallback returns a finished object, not a coroutine
        import asyncio
        llm = make_llm(['{"name": "Ada", "age": 36}'])
        with pytest.warns(UserWarning, match="falling back to pydantic_prompt"):
            result = asyncio.run(llm.aprompt("who?", response_format=Person))
        assert result == Person(name="Ada", age=36)

    def test_aprompt_native_structured_output(self, make_llm, monkeypatch):
        import asyncio

        class Structured:
            async def ainvoke(self, prompt, **kwargs):
                return Person(name="Native", age=1)

        llm = make_llm()
        monkeypatch.setattr(type(llm.llm), "with_structured_output",
                            lambda self, schema, **kw: Structured(), raising=False)
        assert asyncio.run(llm.aprompt("who?", response_format=Person)) == Person(name="Native", age=1)


# ---------------------------------------------------------------------------
# Structured output
# ---------------------------------------------------------------------------

class TestPydanticPrompt:
    def test_parses_clean_json(self, make_llm):
        llm = make_llm(['{"name": "Ada", "age": 36}'])
        result = llm.pydantic_prompt("who?", pydantic_model=Person)
        assert result == Person(name="Ada", age=36)
        assert "JSON" in llm.llm.last_prompt  # format instructions included

    def test_extracts_json_embedded_in_prose(self, make_llm):
        llm = make_llm(['Sure! {"name": "Ada", "age": 36} Hope that helps.'])
        assert llm.pydantic_prompt("who?", pydantic_model=Person).age == 36

    def test_malformed_output_returns_raw_string(self, make_llm):
        llm = make_llm(["I don't know"])
        with pytest.warns(UserWarning, match="malformed"):
            result = llm.pydantic_prompt("who?", pydantic_model=Person)
        assert result == "I don't know"

    def test_attempt_fix_reprompts_with_error(self, make_llm):
        llm = make_llm(["garbage", '{"name": "Ada", "age": 36}'])
        result = llm.pydantic_prompt("who?", pydantic_model=Person, attempt_fix=True)
        assert result.name == "Ada"
        assert len(llm.llm.calls) == 2
        assert "did not satisfy the constraints" in llm.llm.prompts[1]
        assert "garbage" in llm.llm.prompts[1]


class TestResponseFormat:
    def test_falls_back_to_pydantic_prompt(self, make_llm):
        # FakeChatModel lacks native structured output -> fallback path
        llm = make_llm(['{"name": "Ada", "age": 36}'])
        with pytest.warns(UserWarning, match="falling back to pydantic_prompt"):
            result = llm.prompt("who?", response_format=Person)
        assert result == Person(name="Ada", age=36)

    def test_uses_native_structured_output_when_available(self, make_llm, monkeypatch):
        llm = make_llm()
        captured = {}

        class Structured:
            def invoke(self, prompt, **kwargs):
                return Person(name="Native", age=1)

        def with_structured_output(self, schema, **kwargs):
            captured.update(schema=schema, **kwargs)
            return Structured()

        monkeypatch.setattr(type(llm.llm), "with_structured_output",
                            with_structured_output, raising=False)
        result = llm.prompt("who?", response_format=Person, method="json_schema", strict=True)

        assert result.name == "Native"
        assert captured == {"schema": Person, "method": "json_schema", "strict": True}

    def test_falls_back_when_native_call_fails(self, make_llm, monkeypatch):
        # Some models accept with_structured_output() but reject the call itself, e.g.
        # Claude Opus 5.5 on Bedrock doesn't support forced tool_choice
        class Structured:
            def invoke(self, prompt, **kwargs):
                raise RuntimeError('tool_choice: type "tool" and "any" are not supported for this model.')

        llm = make_llm(['{"name": "Ada", "age": 36}'])
        monkeypatch.setattr(type(llm.llm), "with_structured_output",
                            lambda self, schema, **kw: Structured(), raising=False)
        with pytest.warns(UserWarning, match="Native structured output failed.*tool_choice"):
            result = llm.prompt("who?", response_format=Person)

        assert result == Person(name="Ada", age=36)
        assert "who?" in llm.llm.last_prompt  # fallback got the original prompt
        assert "JSON" in llm.llm.last_prompt  # ...with pydantic_prompt's format instructions

    @pytest.mark.parametrize("structured", ["ainvoke_raises", "no_ainvoke"])
    def test_aprompt_falls_back_when_native_call_fails(self, make_llm, monkeypatch, structured):
        import asyncio

        class Raises:
            async def ainvoke(self, prompt, **kwargs):
                raise RuntimeError("not supported for this model")

        class SyncOnly:  # like ChatGovCloudBedrock's structured-output wrapper
            def invoke(self, prompt, **kwargs):
                return Person(name="Native", age=1)

        wrapper = Raises() if structured == "ainvoke_raises" else SyncOnly()
        llm = make_llm(['{"name": "Ada", "age": 36}'])
        monkeypatch.setattr(type(llm.llm), "with_structured_output",
                            lambda self, schema, **kw: wrapper, raising=False)
        with pytest.warns(UserWarning, match="Native structured output failed"):
            result = asyncio.run(llm.aprompt("who?", response_format=Person))
        assert result == Person(name="Ada", age=36)

    def test_no_fallback_for_image_prompts(self, make_llm, monkeypatch, tmp_path):
        # pydantic_prompt only gets the text, so falling back would silently drop the image
        class Structured:
            def invoke(self, prompt, **kwargs):
                raise RuntimeError("boom")

        img = tmp_path / "x.jpg"
        img.write_bytes(b"\xff\xd8fakejpeg")
        llm = make_llm(['{"name": "Ada", "age": 36}'])
        monkeypatch.setattr(type(llm.llm), "with_structured_output",
                            lambda self, schema, **kw: Structured(), raising=False)
        with pytest.raises(RuntimeError, match="boom"):
            llm.prompt("describe", image_path_or_url=str(img), response_format=Person)
        assert llm.llm.calls == []  # no text-only fallback call was made


class TestGovCloudBedrockStructuredOutput:
    def test_structured_wrapper_supports_ainvoke(self, monkeypatch):
        # LLM.aprompt calls ainvoke; without it, GovCloud never used native structured output
        import asyncio
        import threading
        from onprem.llm.backends import ChatGovCloudBedrock

        threads = []

        def fake_structured_generate(self, messages, pydantic_model, **kwargs):
            threads.append(threading.current_thread())
            assert messages[0].content == "who?"
            return pydantic_model(name="Ada", age=36)

        monkeypatch.setattr(ChatGovCloudBedrock, "structured_generate", fake_structured_generate)
        model = ChatGovCloudBedrock(model_id="anthropic.claude", region_name="us-gov-east-1",
                                    aws_access_key_id="x", aws_secret_access_key="y")
        wrapper = model.with_structured_output(Person)

        async def run():
            return await wrapper.ainvoke("who?"), threading.current_thread()

        result, loop_thread = asyncio.run(run())
        assert result == Person(name="Ada", age=36)
        assert threads and threads[0] is not loop_thread  # boto3 call kept off the event loop

    def test_vllm_json_schema_dict_passed_through(self, make_llm):
        llm = make_llm(['{"name": "Ada", "age": 36}'])
        fmt = {"type": "json_schema", "json_schema": {"name": "person", "schema": {}}}
        assert llm.prompt("who?", response_format=fmt) == '{"name": "Ada", "age": 36}'
        assert llm.llm.calls[-1]["kwargs"]["response_format"] == fmt


# ---------------------------------------------------------------------------
# chat()
# ---------------------------------------------------------------------------

class TestChat:
    def test_history_accumulates(self, make_llm):
        llm = make_llm(["Hi Ada!", "Your name is Ada."])
        assert llm.chat("My name is Ada.") == "Hi Ada!"
        assert llm.chat("What is my name?") == "Your name is Ada."

        second_call = llm.llm.calls[1]["messages"]
        assert [m.content for m in second_call] == [
            "My name is Ada.", "Hi Ada!", "What is my name?"]
        assert len(llm.load_chatbot()["history"]) == 4

    def test_prompt_template_applied_to_chat(self, make_llm):
        llm = make_llm(prompt_template="[INST] {prompt} [/INST]")
        llm.chat("hi")
        assert llm.llm.last_prompt == "[INST] hi [/INST]"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

class TestHelpers:
    def test_extract_json(self):
        from onprem.llm.helpers import extract_json
        assert extract_json('prefix {"a": 1} suffix') == '{"a": 1}'
        assert extract_json("no json here") == ""

    def test_parse_json_markdown(self):
        from onprem.llm.helpers import parse_json_markdown
        text = '```json\n{"items": [{"sub_question": "q1"}]}\n```'
        assert parse_json_markdown(text) == {"items": [{"sub_question": "q1"}]}

    def test_extract_title(self, make_llm):
        from onprem.llm.helpers import extract_title
        llm = make_llm(['{"title": "A Study of Things"}'])
        assert extract_title("Some document text about things.", llm=llm) == "A Study of Things"
