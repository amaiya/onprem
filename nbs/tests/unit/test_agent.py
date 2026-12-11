"""
Unit tests for onprem.pipelines.agent.AgentExecutor.

AgentExecutor builds a command line for patchpal and runs it with subprocess. These
tests replace `subprocess.Popen` with a fake that records the command and environment
and returns canned output, so no patchpal, container, LLM or network is needed.
"""

import importlib.util
import linecache
import os
import subprocess
import typing

import pytest

from onprem.pipelines.agent.base import AgentExecutor

MODEL = "openai/gpt-5-mini"


class FakePopen:
    """Stands in for subprocess.Popen: records each call, yields canned output."""

    calls = []
    output = ["working...\n", "<promise>COMPLETE</promise>\n"]
    returncode = 0

    def __init__(self, cmd, env=None, **kwargs):
        # Snapshot what the agent would see when it starts.
        task_file = next((cmd[i + 1] for i, a in enumerate(cmd) if a == "--prompt-file"), None)
        tools_dir = os.path.join(os.getcwd(), ".patchpal", "tools")
        FakePopen.calls.append({
            "cmd": cmd,
            "env": env,
            "kwargs": kwargs,
            "cwd": os.getcwd(),
            "task": open(task_file).read() if task_file and os.path.exists(task_file) else None,
            "tools": sorted(os.listdir(tools_dir)) if os.path.isdir(tools_dir) else [],
        })
        self.stdout = iter(FakePopen.output)
        self.returncode = None

    def wait(self):
        self.returncode = FakePopen.returncode


@pytest.fixture
def popen(monkeypatch):
    FakePopen.calls = []
    FakePopen.output = ["working...\n", "<promise>COMPLETE</promise>\n"]
    FakePopen.returncode = 0
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    return FakePopen


def last(popen):
    assert popen.calls, "subprocess.Popen was not called"
    return popen.calls[-1]


def add(a: int, b: int) -> int:
    """Add two numbers.

    Args:
        a: First number
        b: Second number
    """
    return a + b


# ---------------------------------------------------------------------------
# Constructor
# ---------------------------------------------------------------------------

class TestInit:
    def test_defaults(self):
        ex = AgentExecutor(model=MODEL)
        assert ex.model == MODEL
        assert ex.agent_type == "function_calling"
        assert ex.max_iterations == 50
        assert ex.sandbox is False
        assert ex.completion_promise == "COMPLETE"
        assert ex.enabled_tools == AgentExecutor.DEFAULT_TOOLS
        assert ex.allow_urls == [] and ex.custom_tools == []

    def test_ollama_is_rewritten_to_ollama_chat(self):
        assert AgentExecutor(model="ollama/llama3").model == "ollama_chat/llama3"
        assert AgentExecutor(model="ollama_chat/llama3").model == "ollama_chat/llama3"
        assert AgentExecutor(model="openai/ollama/x").model == "openai/ollama/x"  # prefix only

    def test_enabled_tools_list_is_a_copy_of_defaults(self):
        ex = AgentExecutor(model=MODEL)
        ex.enabled_tools.append("extra")
        assert "extra" not in AgentExecutor.DEFAULT_TOOLS

    def test_disable_shell_removes_run_shell(self):
        ex = AgentExecutor(model=MODEL, disable_shell=True)
        assert "run_shell" not in ex.enabled_tools
        assert len(ex.enabled_tools) == len(AgentExecutor.DEFAULT_TOOLS) - 1
        assert "run_shell" in AgentExecutor.DEFAULT_TOOLS  # class default untouched

    def test_explicit_enabled_tools_win_over_disable_shell(self):
        ex = AgentExecutor(model=MODEL, enabled_tools=["run_shell"], disable_shell=True)
        assert ex.enabled_tools == ["run_shell"]

    def test_print_default_tools(self, capsys):
        AgentExecutor.print_default_tools()
        out = capsys.readouterr().out
        for tool in AgentExecutor.DEFAULT_TOOLS:
            assert tool in out
        assert "No description available" not in out  # every default tool is described


# ---------------------------------------------------------------------------
# Command lines
# ---------------------------------------------------------------------------

class TestCommands:
    def test_direct_command(self):
        ex = AgentExecutor(model=MODEL, max_iterations=7, completion_promise="DONE")
        assert ex._build_direct_command("task.md") == [
            "patchpal-autopilot", "--model", MODEL, "--prompt-file", "task.md",
            "--completion-promise", "DONE", "--max-iterations", "7"]

    def test_sandbox_command_defaults(self):
        ex = AgentExecutor(model=MODEL, sandbox=True)
        assert ex._build_sandbox_command("task.md") == [
            "patchpal-sandbox", "--", "autopilot", "--model", MODEL, "--prompt-file", "task.md",
            "--completion-promise", "COMPLETE", "--max-iterations", "50"]

    def test_sandbox_command_options(self):
        ex = AgentExecutor(model=MODEL, sandbox=True, image="my/image:1", memory="4g", cpus=2,
                           env_file="/keys/.env", restrict_network=True,
                           allow_urls=["https://pypi.org", "https://github.com"])
        cmd = ex._build_sandbox_command("task.md")
        sandbox_args = cmd[:cmd.index("--")]
        assert sandbox_args == [
            "patchpal-sandbox", "--image", "my/image:1", "--memory", "4g", "--cpus", "2",
            "--env-file", "/keys/.env", "--restrict-network",
            "--allow-url", "https://pypi.org", "--allow-url", "https://github.com"]
        assert cmd[cmd.index("--") + 1] == "autopilot"

    @pytest.mark.parametrize("network, flag", [
        ("bridge", None), ("host", "--host-network"), ("none", "--no-network")])
    def test_sandbox_network_modes(self, network, flag):
        cmd = AgentExecutor(model=MODEL, sandbox=True, network=network)._build_sandbox_command("t")
        sandbox_args = cmd[:cmd.index("--")]
        assert sandbox_args == ["patchpal-sandbox"] + ([flag] if flag else [])

    def test_allow_urls_ignored_without_restrict_network(self):
        ex = AgentExecutor(model=MODEL, sandbox=True, allow_urls=["https://pypi.org"])
        assert "--allow-url" not in ex._build_sandbox_command("t")

    def test_sandbox_env_file_expands_tilde(self, monkeypatch):
        monkeypatch.setenv("HOME", "/home/tester")
        cmd = AgentExecutor(model=MODEL, sandbox=True, env_file="~/.env")._build_sandbox_command("t")
        assert cmd[cmd.index("--env-file") + 1] == "/home/tester/.env"


# ---------------------------------------------------------------------------
# run()
# ---------------------------------------------------------------------------

class TestRun:
    def test_returns_output_and_runs_direct_command(self, popen, tmp_path):
        out = AgentExecutor(model=MODEL, verbose=False).run("Do it", working_dir=str(tmp_path))
        assert out == "working...\n<promise>COMPLETE</promise>\n"
        call = last(popen)
        assert call["cmd"][0] == "patchpal-autopilot"
        task_file = call["cmd"][call["cmd"].index("--prompt-file") + 1]
        # relative name in the working dir (the sandbox mounts only that folder)
        assert os.path.dirname(task_file) == "" and task_file.endswith(".md")
        assert call["kwargs"]["stdout"] == subprocess.PIPE
        assert call["kwargs"]["stderr"] == subprocess.STDOUT
        assert call["kwargs"]["text"] is True

    def test_sandbox_runs_sandbox_command(self, popen, tmp_path):
        AgentExecutor(model=MODEL, sandbox=True, verbose=False).run("t", working_dir=str(tmp_path))
        assert last(popen)["cmd"][0] == "patchpal-sandbox"

    def test_task_file_has_completion_instruction(self, popen, tmp_path):
        AgentExecutor(model=MODEL, completion_promise="ALL_DONE", verbose=False).run(
            "Write hello.py", working_dir=str(tmp_path))
        task = last(popen)["task"]
        assert task.startswith("Write hello.py\n\n")
        assert task.rstrip().endswith("<promise>ALL_DONE</promise>")

    def test_runs_in_working_dir_and_restores_cwd(self, popen, tmp_path):
        work = tmp_path / "new" / "dir"  # created if missing
        before = os.getcwd()
        AgentExecutor(model=MODEL, verbose=False).run("t", working_dir=str(work))
        assert os.path.realpath(last(popen)["cwd"]) == os.path.realpath(work)
        assert os.getcwd() == before

    def test_task_file_is_removed_afterwards(self, popen, tmp_path):
        work = tmp_path / "work"  # tmp_path itself holds conftest's fake HOME
        AgentExecutor(model=MODEL, verbose=False).run("t", working_dir=str(work))
        assert last(popen)["task"] is not None
        assert list(work.iterdir()) == []

    def test_verbose_prints_output(self, popen, tmp_path, capsys):
        AgentExecutor(model=MODEL, verbose=True).run("t", working_dir=str(tmp_path))
        assert "<promise>COMPLETE</promise>" in capsys.readouterr().out

    def test_quiet_prints_nothing(self, popen, tmp_path, capsys):
        AgentExecutor(model=MODEL, verbose=False).run("t", working_dir=str(tmp_path))
        assert capsys.readouterr().out == ""

    def test_nonzero_exit_raises_and_cleans_up(self, popen, tmp_path):
        popen.returncode = 3
        work = tmp_path / "work"
        before = os.getcwd()
        with pytest.raises(RuntimeError, match="return code 3"):
            AgentExecutor(model=MODEL, custom_tools=[add], verbose=False).run(
                "t", working_dir=str(work))
        assert os.getcwd() == before
        assert list(work.iterdir()) == []  # task file and custom tools removed

    @pytest.mark.parametrize("sandbox, command", [
        (False, "patchpal command not found"), (True, "patchpal-sandbox command not found")])
    def test_missing_patchpal(self, monkeypatch, tmp_path, sandbox, command):
        def missing(*a, **k):
            raise FileNotFoundError("no such file")
        monkeypatch.setattr(subprocess, "Popen", missing)
        work = tmp_path / "work"
        before = os.getcwd()
        with pytest.raises(FileNotFoundError, match=command):
            AgentExecutor(model=MODEL, sandbox=sandbox, verbose=False).run(
                "t", working_dir=str(work))
        assert os.getcwd() == before
        assert list(work.iterdir()) == []


class TestRunEnvironment:
    def test_agent_settings(self, popen, tmp_path):
        AgentExecutor(model=MODEL, verbose=False).run("t", working_dir=str(tmp_path))
        env = last(popen)["env"]
        assert env["PATCHPAL_AUTOPILOT_CONFIRMED"] == "true"
        assert env["PATCHPAL_STREAM_OUTPUT"] == "false"
        assert env["PATCHPAL_ENABLED_TOOLS"] == ",".join(AgentExecutor.DEFAULT_TOOLS)
        assert "PATCHPAL_REACT_MODE" not in env

    def test_inherits_parent_environment_without_changing_it(self, popen, tmp_path, monkeypatch):
        monkeypatch.setenv("SOME_PARENT_VAR", "kept")
        AgentExecutor(model=MODEL, verbose=False).run("t", working_dir=str(tmp_path))
        assert last(popen)["env"]["SOME_PARENT_VAR"] == "kept"
        assert "PATCHPAL_AUTOPILOT_CONFIRMED" not in os.environ

    def test_react_mode(self, popen, tmp_path):
        AgentExecutor(model=MODEL, agent_type="react", verbose=False).run(
            "t", working_dir=str(tmp_path))
        assert last(popen)["env"]["PATCHPAL_REACT_MODE"] == "true"

    def test_custom_enabled_tools(self, popen, tmp_path):
        AgentExecutor(model=MODEL, enabled_tools=["read_file", "grep"], verbose=False).run(
            "t", working_dir=str(tmp_path))
        assert last(popen)["env"]["PATCHPAL_ENABLED_TOOLS"] == "read_file,grep"

    def test_empty_enabled_tools_means_all_tools(self, popen, tmp_path, monkeypatch):
        monkeypatch.delenv("PATCHPAL_ENABLED_TOOLS", raising=False)
        AgentExecutor(model=MODEL, enabled_tools=[], verbose=False).run(
            "t", working_dir=str(tmp_path))
        assert "PATCHPAL_ENABLED_TOOLS" not in last(popen)["env"]

    def test_env_file_is_loaded_when_not_sandboxed(self, popen, tmp_path):
        env_file = tmp_path / "keys.env"
        env_file.write_text("# API keys\n\nOPENAI_API_KEY = sk-test \nURL=http://x/?a=b\nnot a pair\n")
        work = tmp_path / "work"
        AgentExecutor(model=MODEL, env_file=str(env_file), verbose=False).run(
            "t", working_dir=str(work))
        env = last(popen)["env"]
        assert env["OPENAI_API_KEY"] == "sk-test"  # whitespace stripped
        assert env["URL"] == "http://x/?a=b"       # split on the first '=' only
        assert "not a pair" not in env and "# API keys" not in env

    def test_env_file_with_tilde(self, popen, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path))
        (tmp_path / ".env").write_text("FROM_HOME=yes\n")
        AgentExecutor(model=MODEL, env_file="~/.env", verbose=False).run(
            "t", working_dir=str(tmp_path / "work"))
        assert last(popen)["env"]["FROM_HOME"] == "yes"

    def test_missing_env_file_is_ignored(self, popen, tmp_path):
        AgentExecutor(model=MODEL, env_file=str(tmp_path / "nope.env"), verbose=False).run(
            "t", working_dir=str(tmp_path))
        assert last(popen)["env"]["PATCHPAL_AUTOPILOT_CONFIRMED"] == "true"

    def test_sandbox_passes_env_file_to_container_instead(self, popen, tmp_path):
        env_file = tmp_path / "keys.env"
        env_file.write_text("SECRET=1\n")
        AgentExecutor(model=MODEL, sandbox=True, env_file=str(env_file), verbose=False).run(
            "t", working_dir=str(tmp_path / "work"))
        call = last(popen)
        assert "SECRET" not in call["env"]  # not loaded into the host process
        assert call["cmd"][call["cmd"].index("--env-file") + 1] == str(env_file)


# ---------------------------------------------------------------------------
# Custom tools
# ---------------------------------------------------------------------------

class TestCustomTools:
    def test_tools_are_written_for_the_run_then_removed(self, popen, tmp_path):
        AgentExecutor(model=MODEL, custom_tools=[add], verbose=False).run(
            "t", working_dir=str(tmp_path))
        assert last(popen)["tools"] == ["add.py"]
        assert not (tmp_path / ".patchpal" / "tools").exists()

    def test_written_tool_is_runnable(self, tmp_path):
        AgentExecutor(model=MODEL, custom_tools=[add], verbose=False)._write_custom_tools(tmp_path)
        namespace = {}
        exec((tmp_path / "add.py").read_text(), namespace)
        assert namespace["add"](2, 3) == 5

    def test_notebook_tool_gets_imports_from_globals(self, tmp_path):
        # Simulate a function defined in a Jupyter cell: its source lives only in
        # linecache (as IPython registers it), not in a .py file on disk.
        source = (
            "def summarize(xs: List[int]) -> str:\n"
            "    \"\"\"Sum a list and return JSON.\"\"\"\n"
            "    return json.dumps({'total': math.fsum(xs)})\n")
        fname = "<ipython-input-1-abc>"
        linecache.cache[fname] = (len(source), None, source.splitlines(True), fname)
        import json
        import math
        cell_globals = {"__name__": "__main__", "List": typing.List, "Optional": typing.Optional,
                        "json": json, "math": math, "os": os}
        try:
            exec(compile(source, fname, "exec"), cell_globals)
            ex = AgentExecutor(model=MODEL, custom_tools=[cell_globals["summarize"]], verbose=False)
            ex._write_custom_tools(tmp_path)
        finally:
            linecache.cache.pop(fname, None)

        written = (tmp_path / "summarize.py").read_text()
        assert "from typing import List" in written
        assert "import json" in written and "import math" in written
        assert "Optional" not in written and "import os" not in written  # unused names
        namespace = {}
        exec(written, namespace)
        assert namespace["summarize"]([1, 2.5]) == '{"total": 3.5}'

    def test_tool_without_source_is_skipped(self, tmp_path, capsys):
        tools_dir = tmp_path / "tools"
        ex = AgentExecutor(model=MODEL, custom_tools=[len], verbose=True)  # builtin: no source
        ex._write_custom_tools(tools_dir)
        assert list(tools_dir.iterdir()) == []
        assert "Could not extract source for custom tool 'len'" in capsys.readouterr().out

    def test_no_custom_tools_writes_nothing(self, popen, tmp_path):
        AgentExecutor(model=MODEL, verbose=False).run("t", working_dir=str(tmp_path))
        assert last(popen)["tools"] == []
        assert not (tmp_path / ".patchpal").exists()


# A tool defined in a real .py file, whose imports and constants span several lines.
TOOL_MODULE = '''
import json
from os.path import (
    basename,
    join,
)
from os.path import \\
    dirname

from onprem.utils import batch_list

PREFIX = "result"
SEPARATOR = "-"
LABEL = PREFIX + SEPARATOR
UNUSED = "not used by the tool"


def my_tool(path: str) -> str:
    """Return a JSON label for a path."""
    return json.dumps({LABEL: join(dirname(path), basename(path))})
'''


class TestToolsFromModules:
    """How a tool's imports and constants are copied from the .py file that defines it."""

    @staticmethod
    def write_tool(tmp_path):
        """Load `my_tool` from a real .py file and write it out with AgentExecutor."""
        module_file = tmp_path / "my_tools.py"
        module_file.write_text(TOOL_MODULE)
        spec = importlib.util.spec_from_file_location("my_tools", module_file)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        executor = AgentExecutor(model=MODEL, custom_tools=[module.my_tool], verbose=False)
        tools_dir = tmp_path / "tools"
        executor._write_custom_tools(tools_dir)
        return (tools_dir / "my_tool.py").read_text()

    @staticmethod
    def run_tool(tool_source, *args):
        namespace = {}
        exec(compile(tool_source, "my_tool.py", "exec"), namespace)
        return namespace["my_tool"](*args)

    def test_multiline_imports_are_copied_whole(self, tmp_path):
        tool_source = self.write_tool(tmp_path)
        # Must be valid Python (a cut-off "from x import (" line is a SyntaxError).
        compile(tool_source, "my_tool.py", "exec")
        assert "from os.path import basename, join" in tool_source
        assert "from os.path import dirname" in tool_source
        assert "onprem" not in tool_source

    def test_module_constants_used_by_tool_are_copied(self, tmp_path):
        tool_source = self.write_tool(tmp_path)
        assert 'PREFIX = "result"' in tool_source
        assert 'LABEL = PREFIX + SEPARATOR' in tool_source
        assert "UNUSED" not in tool_source
        assert self.run_tool(tool_source, "/a/b.txt") == '{"result-": "/a/b.txt"}'


# ---------------------------------------------------------------------------
# run() must not touch the user's own files
# ---------------------------------------------------------------------------

class TestUserFilesPreserved:
    def test_existing_task_prompt_file_is_untouched(self, popen, tmp_path):
        (tmp_path / "task_prompt.md").write_text("the user's own file")
        AgentExecutor(model=MODEL, verbose=False).run("t", working_dir=str(tmp_path))
        assert (tmp_path / "task_prompt.md").read_text() == "the user's own file"
        assert last(popen)["task"].startswith("t\n\n")  # the agent got its own prompt file

    def test_task_file_names_are_unique(self, popen, tmp_path):
        ex = AgentExecutor(model=MODEL, verbose=False)
        ex.run("one", working_dir=str(tmp_path))
        ex.run("two", working_dir=str(tmp_path))
        names = [c["cmd"][c["cmd"].index("--prompt-file") + 1] for c in popen.calls]
        assert names[0] != names[1]

    def test_existing_patchpal_tools_are_preserved(self, popen, tmp_path):
        tools = tmp_path / ".patchpal" / "tools"
        tools.mkdir(parents=True)
        (tools / "mine.py").write_text("def mine(): pass\n")
        AgentExecutor(model=MODEL, custom_tools=[add], verbose=False).run(
            "t", working_dir=str(tmp_path))
        assert last(popen)["tools"] == ["add.py", "mine.py"]  # both visible to the agent
        assert sorted(p.name for p in tools.iterdir()) == ["mine.py"]  # only ours removed

    def test_tool_with_same_name_as_users_is_restored(self, popen, tmp_path):
        tools = tmp_path / ".patchpal" / "tools"
        tools.mkdir(parents=True)
        (tools / "add.py").write_text("# the user's own add tool\n")
        AgentExecutor(model=MODEL, custom_tools=[add], verbose=False).run(
            "t", working_dir=str(tmp_path))
        assert (tools / "add.py").read_text() == "# the user's own add tool\n"

    def test_other_patchpal_config_is_preserved(self, popen, tmp_path):
        patchpal_dir = tmp_path / ".patchpal"
        patchpal_dir.mkdir()
        (patchpal_dir / "MEMORY.md").write_text("notes")
        AgentExecutor(model=MODEL, custom_tools=[add], verbose=False).run(
            "t", working_dir=str(tmp_path))
        assert (patchpal_dir / "MEMORY.md").read_text() == "notes"
        assert not (patchpal_dir / "tools").exists()  # created by this run, so removed

    def test_files_added_by_agent_to_tools_dir_are_kept(self, monkeypatch, tmp_path):
        class AgentWritesATool(FakePopen):
            def __init__(self, cmd, env=None, **kwargs):
                super().__init__(cmd, env=env, **kwargs)
                with open(os.path.join(".patchpal", "tools", "agent_made.py"), "w") as f:
                    f.write("def agent_made(): pass\n")
        FakePopen.calls = []
        monkeypatch.setattr(subprocess, "Popen", AgentWritesATool)
        AgentExecutor(model=MODEL, custom_tools=[add], verbose=False).run(
            "t", working_dir=str(tmp_path))
        tools = tmp_path / ".patchpal" / "tools"
        assert sorted(p.name for p in tools.iterdir()) == ["agent_made.py"]

    def test_user_files_preserved_when_run_fails(self, popen, tmp_path):
        popen.returncode = 1
        (tmp_path / "task_prompt.md").write_text("keep me")
        tools = tmp_path / ".patchpal" / "tools"
        tools.mkdir(parents=True)
        (tools / "mine.py").write_text("def mine(): pass\n")
        with pytest.raises(RuntimeError):
            AgentExecutor(model=MODEL, custom_tools=[add], verbose=False).run(
                "t", working_dir=str(tmp_path))
        assert (tmp_path / "task_prompt.md").read_text() == "keep me"
        assert sorted(p.name for p in tools.iterdir()) == ["mine.py"]

    def test_write_custom_tools_reports_what_it_wrote(self, tmp_path):
        (tmp_path / "add.py").write_text("old")
        written = AgentExecutor(model=MODEL, custom_tools=[add], verbose=False) \
            ._write_custom_tools(tmp_path)
        assert written == {tmp_path / "add.py": b"old"}
        assert AgentExecutor(model=MODEL, verbose=False)._write_custom_tools(tmp_path) == {}
