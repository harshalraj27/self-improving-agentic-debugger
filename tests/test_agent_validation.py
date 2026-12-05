"""Agent behaviour with hidden validation, using the real FSM, patcher, ChromaDB
memory (fake embedder) and telemetry; the runner, LLM and validator are fakes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import agent.agent as agent_module
from agent.agent import VALIDATION_STAGE, Agent
from agent.llm_agent import LLMResponse
from agent.memory import DebuggingMemory
from agent.validation import (
    BEHAVIOUR_MISMATCH,
    GENERIC_FAILURE_MESSAGE,
    VALIDATION_UNAVAILABLE,
    ValidationResult,
)
from core.runners.base import ExecutionResult

CRASH_TRACE = "Traceback (most recent call last):\nKeyError: 'permissions'\n"
SECRET = "hidden-expected-value-7f3a"


class _Runner:
    """Exit 0 unless the file contains the word BROKEN."""

    def __init__(self, path):
        self.path = path

    def execute(self):
        ok = "BROKEN" not in Path(self.path).read_text(encoding="utf-8")
        return ExecutionResult(success=ok, stage="Execution", stdout="", stderr="" if ok else CRASH_TRACE,
                               runtime_ms=1.0, exit_code=0 if ok else 1,
                               error=None if ok else "KeyError: 'permissions'")


class _Validator:
    """Passes once the file contains the word CORRECT."""

    def __init__(self, category=BEHAVIOUR_MISMATCH):
        self.category = category
        self.calls = 0

    def __call__(self, path):
        self.calls += 1
        if "CORRECT" in Path(path).read_text(encoding="utf-8"):
            return ValidationResult(True)
        return ValidationResult(False, self.category)

    def __repr__(self):
        return f"_Validator({SECRET})"


@pytest.fixture
def env(monkeypatch, tmp_path, fake_embedder):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(agent_module.RunnerFactory, "get_runner", staticmethod(lambda p: _Runner(p)))
    replies = []
    prompts = []

    def fake_llm(system_prompt, user_prompt, model_name="qwen2.5-coder:7b"):
        prompts.append(user_prompt)
        body = replies.pop(0)
        return LLMResponse(content=f"```python\n{body}\n```", prompt_tokens=10, completion_tokens=5)

    monkeypatch.setattr(agent_module, "query_debugger_with_usage", fake_llm)
    target = tmp_path / "target.py"
    return target, replies, prompts


def _metrics(job_id):
    return json.loads(Path(f"data/telemetry/trace_{job_id}.json").read_text(encoding="utf-8"))["overall_metrics"]


def _stored(memory_path):
    return DebuggingMemory(memory_path).query_memory(CRASH_TRACE, "python")


def test_validation_failure_feeds_back_generic_message_then_succeeds(env):
    target, replies, prompts = env
    target.write_text("BROKEN\n", encoding="utf-8")
    replies += ["print('runs but wrong')", "print('CORRECT')"]
    validator = _Validator()

    agent = Agent(str(target), max_retries=4, job_id="j1", memory_path=str(target.parent / "mem"), validator=validator)
    assert agent.run() is True

    assert validator.calls == 2
    assert len(prompts) == 2
    feedback_prompt = prompts[1]
    assert GENERIC_FAILURE_MESSAGE.format(category=BEHAVIOUR_MISMATCH) in feedback_prompt
    assert f"Stage: {VALIDATION_STAGE}" in feedback_prompt
    assert SECRET not in "".join(prompts)

    m = _metrics("j1")
    assert (m["success"], m["validated"], m["validation_category"], m["reached_exit_zero"]) == (True, True, None, True)
    assert _stored(str(target.parent / "mem")) is not None, "a validated fix should be stored"


def test_unvalidated_exit_zero_is_not_success_and_not_stored(env):
    target, replies, _ = env
    target.write_text("BROKEN\n", encoding="utf-8")
    replies += ["print('wrong')"] * 3

    agent = Agent(str(target), max_retries=3, job_id="j2", memory_path=str(target.parent / "mem"), validator=_Validator())
    assert agent.run() is False

    m = _metrics("j2")
    assert (m["success"], m["validated"], m["validation_category"], m["reached_exit_zero"]) == (
        False, False, BEHAVIOUR_MISMATCH, True)
    assert _stored(str(target.parent / "mem")) is None


def test_without_validator_success_is_exit_zero_but_nothing_is_stored(env):
    """CLI/API path: no validator, so no persistent memory writes."""
    target, replies, _ = env
    target.write_text("BROKEN\n", encoding="utf-8")
    replies += ["print('anything')"]

    agent = Agent(str(target), max_retries=3, job_id="j3", memory_path=str(target.parent / "mem"))
    assert agent.run() is True

    m = _metrics("j3")
    assert (m["success"], m["validated"]) == (True, None)
    assert _stored(str(target.parent / "mem")) is None


def test_fix_after_validation_only_failure_is_not_stored(env):
    """Program exits 0 at the start but is wrong (like bound_4): the only failure
    trace is the generic message, which must never become a memory key."""
    target, replies, _ = env
    target.write_text("print('wrong')\n", encoding="utf-8")
    replies += ["print('CORRECT')"]

    agent = Agent(str(target), max_retries=3, job_id="j4", memory_path=str(target.parent / "mem"), validator=_Validator())
    assert agent.run() is True
    assert _metrics("j4")["validated"] is True
    assert DebuggingMemory(str(target.parent / "mem"))._collection.count() == 0


def test_validation_unavailable_halts_without_retrying(env):
    target, replies, prompts = env
    target.write_text("print('wrong')\n", encoding="utf-8")
    validator = _Validator(category=VALIDATION_UNAVAILABLE)

    agent = Agent(str(target), max_retries=3, job_id="j5", memory_path=str(target.parent / "mem"), validator=validator)
    assert agent.run() is False
    assert prompts == [], "the agent must not be asked to fix an infrastructure problem"
    m = _metrics("j5")
    assert (m["validated"], m["validation_category"]) == (False, VALIDATION_UNAVAILABLE)


def test_memory_is_not_queried_with_the_generic_validation_message(env, monkeypatch):
    target, replies, _ = env
    target.write_text("print('wrong')\n", encoding="utf-8")
    replies += ["print('CORRECT')"]
    queried = []
    original = DebuggingMemory.query_memory

    def spy(self, trace, language, top_k=1):
        queried.append(trace)
        return original(self, trace, language, top_k)

    monkeypatch.setattr(DebuggingMemory, "query_memory", spy)
    Agent(str(target), max_retries=3, job_id="j6", memory_path=str(target.parent / "mem"), validator=_Validator()).run()
    assert all("hidden validation" not in q for q in queried)


def test_trace_metadata_is_recorded(env):
    target, replies, _ = env
    target.write_text("print('CORRECT')\n", encoding="utf-8")
    meta = {"suite": "v2", "benchmark": "x.py", "category": "validated"}
    Agent(str(target), job_id="j7", memory_path=str(target.parent / "mem"), validator=_Validator(), trace_metadata=meta).run()
    m = _metrics("j7")
    assert {k: m[k] for k in meta} == meta
