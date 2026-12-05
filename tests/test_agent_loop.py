"""Steps 4 and 5 through the real FSM loop, with the sandbox and LLM replaced.

The runner and the LLM call are fakes; the state machine, patcher, ChromaDB
memory (with a fake embedder) and telemetry tracer are the real code.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import agent.agent as agent_module
from agent.agent import Agent
from agent.llm_agent import LLMResponse
from core.runners.base import ExecutionResult

BROKEN = "def f()\n    return 1\nf()\n"
FIXED = "def f():\n    return 1\nf()\n"
FAIL_TRACE = '  File "/app/x.py", line 1\n    def f()\n           ^\nSyntaxError: expected \':\'\n'


class _FakeRunner:
    def __init__(self, file_path: str):
        self.file_path = file_path

    def execute(self) -> ExecutionResult:
        source = Path(self.file_path).read_text(encoding="utf-8")
        ok = source.strip() == FIXED.strip()
        return ExecutionResult(
            success=ok,
            stage="Execution" if ok else "Compilation",
            stdout="",
            stderr="" if ok else FAIL_TRACE,
            runtime_ms=1.0,
            exit_code=0 if ok else 1,
            error=None if ok else "SyntaxError: expected ':'",
        )


@pytest.fixture
def fake_runtime(monkeypatch, tmp_path, fake_embedder):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(agent_module.RunnerFactory, "get_runner", staticmethod(lambda path: _FakeRunner(path)))
    calls = []

    def fake_llm(system_prompt, user_prompt, model_name="qwen2.5-coder:7b"):
        calls.append(user_prompt)
        return LLMResponse(content=f"```python\n{FIXED}```", prompt_tokens=120, completion_tokens=30)

    monkeypatch.setattr(agent_module, "query_debugger_with_usage", fake_llm)
    target = tmp_path / "target.py"
    target.write_text(BROKEN, encoding="utf-8")
    return target, calls


def _trace(job_id: str) -> dict:
    return json.loads(Path(f"data/telemetry/trace_{job_id}.json").read_text(encoding="utf-8"))


def test_agent_uses_given_memory_path_and_records_ollama_tokens(fake_runtime, tmp_path):
    target, calls = fake_runtime
    agent = Agent(str(target), max_retries=3, job_id="job1", memory_path=str(tmp_path / "mem/run_a"))

    assert agent.run() is True
    assert agent.memory_path == str(tmp_path / "mem/run_a")
    assert (tmp_path / "mem/run_a/chroma.sqlite3").exists()
    assert not Path("data/chroma_db").exists()
    assert len(calls) == 1

    trace = _trace("job1")
    metrics = trace["overall_metrics"]
    assert metrics["success"] is True
    assert metrics["llm_calls"] == 1
    assert metrics["prompt_tokens"] == 120
    assert metrics["completion_tokens"] == 30
    assert metrics["total_tokens"] == 150
    assert metrics["token_count_source"] == "ollama"

    action = [e for e in trace["trajectory"] if e["state"] == "ACTION_SELECTED"][0]
    assert action["metadata"]["prompt_tokens"] == 120
    assert action["metadata"]["completion_tokens"] == 30


def test_fix_is_stored_only_in_the_agents_own_memory(fake_runtime, tmp_path):
    from agent.validation import ValidationResult

    target, _ = fake_runtime
    # Only validated fixes are stored, so this run uses a validator that passes.
    Agent(str(target), max_retries=3, job_id="job1", memory_path=str(tmp_path / "mem/run_a"),
          validator=lambda path: ValidationResult(True)).run()

    from agent.memory import DebuggingMemory

    assert DebuggingMemory(str(tmp_path / "mem/run_a")).query_memory(FAIL_TRACE, "python") is not None
    assert DebuggingMemory(str(tmp_path / "mem/run_b")).query_memory(FAIL_TRACE, "python") is None


def test_default_memory_path_is_still_data_chroma_db(fake_runtime):
    target, _ = fake_runtime
    agent = Agent(str(target), max_retries=3, job_id="job2")
    assert agent.memory_path == "data/chroma_db"
    assert Path("data/chroma_db/chroma.sqlite3").exists()
