"""Steps 4 and 6: evaluation isolation, no mock substitution, report contents.

The Agent is replaced with a fake that writes a telemetry trace, so the suite's
own logic (file discovery, memory path, aggregation, report) runs for real.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import agent.evaluate as evaluate


class _FakeAgent:
    instances: list["_FakeAgent"] = []
    legacy_trace = False

    def __init__(self, file_path, max_retries=5, job_id=None, memory_path=None):
        self.file_path = file_path
        self.job_id = job_id
        self.memory_path = memory_path
        self.memory_was_empty = Path(memory_path).is_dir() and not any(Path(memory_path).iterdir())
        _FakeAgent.instances.append(self)

    def run(self):
        success = not self.file_path.endswith(".cpp")
        metrics = {
            "total_execution_time_ms": 100.0,
            "total_retry_cycles": 1,
            "success": success,
            "efficiency_score": 0.5,
        }
        if not self.legacy_trace:
            metrics.update({"total_tokens": 150.0, "token_count_source": "ollama", "llm_calls": 1})
        trace = {"job_id": self.job_id, "overall_metrics": metrics,
                 "trajectory": [{"state": "EVALUATED", "metadata": {"rag_memory_hit": False}}]}
        out = Path("data/telemetry")
        out.mkdir(parents=True, exist_ok=True)
        (out / f"trace_{self.job_id}.json").write_text(json.dumps(trace), encoding="utf-8")
        # Simulate the agent storing something in its memory directory
        # (the real DebuggingMemory creates the directory if needed).
        Path(self.memory_path).mkdir(parents=True, exist_ok=True)
        (Path(self.memory_path) / "marker").write_text("x", encoding="utf-8")
        return success


@pytest.fixture
def workspace(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(evaluate, "Agent", _FakeAgent)
    monkeypatch.setattr(_FakeAgent, "instances", [])
    monkeypatch.setattr(_FakeAgent, "legacy_trace", False)
    bench = Path("data/benchmarks")
    bench.mkdir(parents=True)
    for name in ("b_case.py", "a_case.cpp", "c_case.py"):
        (bench / name).write_text("pass\n", encoding="utf-8")
    return tmp_path


def test_each_run_starts_with_a_new_empty_memory(workspace):
    evaluate.run_evaluation_suite()
    first_paths = {a.memory_path for a in _FakeAgent.instances}
    assert len(first_paths) == 1
    first = Path(first_paths.pop())
    assert first.parent == Path("data/evaluation_memory")
    assert _FakeAgent.instances[0].memory_was_empty

    _FakeAgent.instances.clear()
    evaluate.run_evaluation_suite()
    second = Path(_FakeAgent.instances[0].memory_path)

    assert second != first
    assert _FakeAgent.instances[0].memory_was_empty
    assert (first / "marker").exists(), "earlier run's memory must be kept, not deleted"
    assert not Path("data/chroma_db").exists()


def test_memory_accumulates_within_a_run(workspace):
    evaluate.run_evaluation_suite()
    flags = [a.memory_was_empty for a in _FakeAgent.instances]
    assert flags == [True, False, False]


def test_explicit_memory_path_is_used(workspace):
    evaluate.run_evaluation_suite(memory_path="custom/mem")
    assert {a.memory_path for a in _FakeAgent.instances} == {"custom/mem"}


def test_benchmarks_run_in_filename_order(workspace):
    evaluate.run_evaluation_suite()
    names = [Path(a.file_path).name.split("_", 2)[2] for a in _FakeAgent.instances]
    assert names == ["a_case.cpp", "b_case.py", "c_case.py"]


def test_empty_benchmark_folder_is_an_error_not_a_mock(workspace):
    for f in Path("data/benchmarks").iterdir():
        f.unlink()
    with pytest.raises(FileNotFoundError):
        evaluate.run_evaluation_suite()
    assert list(Path("data/benchmarks").iterdir()) == []
    assert _FakeAgent.instances == []


def test_dummy_agent_and_mock_generator_are_gone():
    assert not hasattr(evaluate, "DummyAgent")
    assert not hasattr(evaluate, "setup_mock_benchmarks")


def test_report_includes_token_and_retry_metrics(workspace):
    evaluate.run_evaluation_suite()
    report = Path("evaluation_report.md").read_text(encoding="utf-8")

    assert "Overall System Convergence Rate:** 66.67% (2/3)" in report
    assert "Average Retry Cycles per Job:** 1.00" in report
    assert "Average Total Tokens per Job:** 150.0" in report
    assert "Token count source(s):** ollama" in report
    assert "data/evaluation_memory/run_" in report
    assert "Legacy Efficiency Score" in report
    assert "Descriptive only" in report


def test_traces_from_older_versions_still_aggregate(workspace, monkeypatch):
    monkeypatch.setattr(_FakeAgent, "legacy_trace", True)
    evaluate.run_evaluation_suite()
    report = Path("evaluation_report.md").read_text(encoding="utf-8")
    assert "Token count source(s):** unknown" in report
