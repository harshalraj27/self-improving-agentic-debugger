"""The prompt the agent actually sends stays within budget when the program
floods stdout/stderr, and telemetry records how the output was bounded.

Real FSM loop, patcher, memory (fake embedder) and telemetry; the runner and
the LLM are fakes. Regression for the first v2 evaluation (timeout_03.cpp:
121,274,232 characters of stdout -> Ollama "tokenize error").
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import agent.agent as agent_module
from agent.agent import Agent
from agent.llm_agent import MAX_PROMPT_CHARS, LLMResponse
from agent.prompts import OUTPUT_KEEP_CHARS, SYSTEM_PROMPT
from core.runners.base import ExecutionResult

BROKEN = "int main() {\n    while (true) {}\n}\n"
FIXED = "int main() {\n    return 0;\n}\n"
STDOUT = "Processing packet ID: 1\n" * 2_000_000      # 48,000,000 characters
STDERR = "warning: spam\n" * 300_000                   # 4,200,000 characters


class _FloodingRunner:
    def __init__(self, path):
        self.path = path

    def execute(self):
        fixed = Path(self.path).read_text(encoding="utf-8").strip() == FIXED.strip()
        if fixed:
            return ExecutionResult(True, "Execution", "", "", 1.0, 0)
        return ExecutionResult(False, "timeout", STDOUT, STDERR, 5000.0, 124, error="TimeoutError")


@pytest.fixture
def run(monkeypatch, tmp_path, fake_embedder):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(agent_module.RunnerFactory, "get_runner", staticmethod(lambda p: _FloodingRunner(p)))
    sent = []

    def fake_llm(system_prompt, user_prompt, model_name="qwen2.5-coder:7b"):
        sent.append((system_prompt, user_prompt))
        return LLMResponse(f"```cpp\n{FIXED}```", prompt_tokens=1800, completion_tokens=40)

    monkeypatch.setattr(agent_module, "query_debugger_with_usage", fake_llm)
    target = tmp_path / "flood.cpp"
    target.write_text(BROKEN, encoding="utf-8")
    agent = Agent(str(target), max_retries=2, job_id="flood", memory_path=str(tmp_path / "mem"))
    ok = agent.run()
    trace = json.loads(Path("data/telemetry/trace_flood.json").read_text(encoding="utf-8"))
    return ok, sent, trace, agent


def test_prompt_sent_to_the_llm_is_within_budget(run):
    ok, sent, _, agent = run
    assert ok and len(sent) == 1
    system, user = sent[0]
    assert system == SYSTEM_PROMPT
    assert len(system) + len(user) <= MAX_PROMPT_CHARS
    assert BROKEN in user
    assert STDOUT[:OUTPUT_KEEP_CHARS] in user and STDOUT[-OUTPUT_KEEP_CHARS:] in user
    # The agent's own copy of the run result is untouched.
    assert len(agent.last_run_result.stdout) in (0, len(STDOUT))


def test_telemetry_records_full_and_omitted_sizes(run):
    _, sent, trace, _ = run
    evaluated = [e for e in trace["trajectory"] if e["state"] == "EVALUATED"][0]["metadata"]
    assert evaluated["output_truncated"] is True
    assert evaluated["output_bounding"]["stdout"] == {
        "full_chars": len(STDOUT), "retained_chars": 2 * OUTPUT_KEEP_CHARS,
        "omitted_chars": len(STDOUT) - 2 * OUTPUT_KEEP_CHARS,
        "omitted_line_breaks": STDOUT.count("\n", OUTPUT_KEEP_CHARS, len(STDOUT) - OUTPUT_KEEP_CHARS),
        "truncated": True,
    }
    assert evaluated["output_bounding"]["stderr"]["full_chars"] == len(STDERR)
    assert evaluated["output_bounding"]["stderr"]["omitted_chars"] == len(STDERR) - 2 * OUTPUT_KEEP_CHARS
    assert evaluated["prompt_chars"] == len(sent[0][1])

    action = [e for e in trace["trajectory"] if e["state"] == "ACTION_SELECTED"][0]["metadata"]
    assert action["prompt"] == sent[0][1]          # the bounded prompt, not 48 MB
    assert action["context_saturated"] is False
    assert action["prompt_tokens"] == 1800         # token accounting unchanged
    assert trace["overall_metrics"]["prompt_tokens"] == 1800


def test_trace_file_stays_small(run):
    assert Path("data/telemetry/trace_flood.json").stat().st_size < 100_000
