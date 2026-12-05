"""End-to-end run of the real v2 evaluation suite.

Real: evaluation suite, agent FSM, runners, patcher, hidden validator,
ChromaDB memory, telemetry, report, dataset builder.
Replaced: Docker (local executor, not a sandbox), Ollama (returns the
reference fix for validated benchmarks, a trivial program otherwise) and the
embedding model. Marked `sandbox`: needs /bin/sh and a sanitizer-capable g++
(Linux/WSL).
"""

from __future__ import annotations

import json
import shutil
from functools import partial
from pathlib import Path

import pytest

import agent.agent as agent_module
import agent.evaluate as evaluate
from agent.llm_agent import LLMResponse
from agent.validation import HiddenValidator
from core.sandbox.sandbox_run import SandboxRun
from tests.conftest import local_executor, local_run
from train.build_dataset import compile_trajectory_dataset

REPO = Path(__file__).resolve().parent.parent
CORRECT = REPO / "tests" / "fixtures" / "v2" / "correct"


def _tail_executor(host_file_path, command, timeout):
    r = local_run(host_file_path, command, timeout)
    return SandboxRun(r.exit_code, r.stdout[-4000:], r.stderr[-4000:], r.runtime_ms, r.timed_out, r.error)


def _capped_executor(host_file_path, command, timeout):
    # Keep runaway benchmarks (infinite loops that print) short and small.
    code, out, err, ms = local_executor(host_file_path, command, min(timeout, 3))
    # Keep the tail: tracebacks end with the exception line.
    return code, out[-4000:], err[-4000:], ms


@pytest.mark.sandbox
def test_full_v2_evaluation(monkeypatch, tmp_path, fake_embedder):
    shutil.copytree(REPO / "data" / "benchmarks", tmp_path / "data" / "benchmarks")
    shutil.copytree(REPO / "data" / "validation", tmp_path / "data" / "validation")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(evaluate, "VALIDATION_ROOT", Path("data/validation"))

    from core.sandbox import docker_engine

    monkeypatch.setattr(docker_engine.DockerSandboxWrapper, "__init__", lambda self: None)
    monkeypatch.setattr(docker_engine.DockerSandboxWrapper, "run_in_container",
                        lambda self, f, c, timeout=5: _capped_executor(f, c, timeout))
    # Validation keeps its real default timeout (sanitizer builds are slow);
    # only the runner's runs of hanging benchmarks are capped.
    monkeypatch.setattr(evaluate, "HiddenValidator", partial(HiddenValidator, executor=_tail_executor))

    originals = {p.name: p.read_text(encoding="utf-8") for p in Path("data/benchmarks").glob("*.*")
                 if p.suffix in (".py", ".cpp")}

    def fake_llm(system_prompt, user_prompt, model_name="qwen2.5-coder:7b"):
        for name, source in originals.items():
            if source.strip() and source.strip() in user_prompt:
                fix = CORRECT / name
                if fix.exists():
                    return LLMResponse(f"```{'cpp' if name.endswith('.cpp') else 'python'}\n"
                                       f"{fix.read_text(encoding='utf-8')}```", 100, 20)
                if name.endswith(".cpp"):
                    return LLMResponse("```cpp\nint main() { return 0; }\n```", 100, 10)
                return LLMResponse("```python\npass\n```", 100, 5)
        return LLMResponse("no code block", 100, 3)

    monkeypatch.setattr(agent_module, "query_debugger_with_usage", fake_llm)

    results_dir = Path(evaluate.run_evaluation_suite())
    info = json.loads((results_dir / "run_info.json").read_text())
    report = (results_dir / "evaluation_report.md").read_text()

    assert info["counts"] == {"validated_benchmarks": 11, "regression_benchmarks": 7,
                              "validated_fixes": 11, "regression_checks_passed": 7,
                              "infrastructure_failures": 0}
    assert "Validated Convergence Rate:** 100.00% (11/11)" in report
    assert "**Passed:** 7/7" in report

    # The unfixed bound_4 is nondeterministic under a normal build: depending on
    # memory layout it either crashes or exits 0. Either way it must not pass:
    # a crash is an ordinary failure; an exit 0 is caught by validation.
    trace = next((results_dir / "telemetry").glob("trace_*_bound_4.json"))
    trajectory = json.loads(trace.read_text())["trajectory"]
    first_observed = next(s for s in trajectory if s["state"] == "OBSERVED")["metadata"]
    bound_4_exited_zero = first_observed["exit_code"] == 0
    if bound_4_exited_zero:
        assert first_observed["validation_category"] == "MEMORY_ERROR"
    else:
        assert first_observed["success"] is False and first_observed["validation_category"] is None

    # Memory: validated fixes whose first failure was a real error trace. If
    # bound_4's only failure was the generic validation message, it is not stored.
    from agent.memory import DebuggingMemory

    expected_stored = 10 if bound_4_exited_zero else 11
    assert DebuggingMemory(info["memory_path"])._collection.count() == expected_stored

    # Training data: one record (final call) per validated fix; none from regression runs.
    out = tmp_path / "ds.jsonl"
    compile_trajectory_dataset("data/telemetry", str(out))
    assert len(out.read_text().splitlines()) == 11
