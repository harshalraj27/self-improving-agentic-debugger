"""Evaluation suite: memory isolation, suite/manifest checks, separation of
validated convergence, runner regression checks and excluded outcomes.

The Agent is replaced with a fake that writes a telemetry trace; validators and
the runner used by regression checks are fakes too. The suite's own logic
(discovery, manifest coverage, memory path, aggregation, report, results
folder) runs for real.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import agent.evaluate as evaluate
from core.runners.base import ExecutionResult

MANIFEST = {
    "suite": "v2",
    "benchmarks": {
        "a_case.cpp": {"category": "validated", "kind": "cpp_stdout", "expected_stdout": "x"},
        "b_case.py": {"category": "validated", "kind": "python_stdout", "expected_stdout": "y"},
        "c_case.py": {"category": "regression", "expected_original": {"stage": "Execution",
                                                                     "stderr_contains": "ZeroDivisionError"}},
        "d_case.py": {"category": "regression", "expected_original": {"stage": "Compilation"}},
    },
}


class _FakeAgent:
    instances: list = []
    outcomes = {}              # filename -> (reached_exit_zero, validated, category)
    raises = {}                # filename -> exception raised by run()
    trace_suite_override = None

    def __init__(self, file_path, max_retries=5, job_id=None, memory_path=None, validator=None,
                 trace_metadata=None):
        self.file_path = file_path
        self.job_id = job_id
        self.memory_path = memory_path
        self.validator = validator
        self.trace_metadata = trace_metadata or {}
        self.memory_was_empty = Path(memory_path).is_dir() and not any(Path(memory_path).iterdir())
        _FakeAgent.instances.append(self)

    def run(self):
        name = self.trace_metadata["benchmark"]
        if name in self.raises:
            raise self.raises[name]
        reached, validated, category = self.outcomes.get(name, (True, True, None))
        if self.validator is None:
            validated, category = None, None
        success = validated is True if self.validator is not None else reached
        metrics = {
            "total_execution_time_ms": 100.0, "total_retry_cycles": 1, "success": success,
            "efficiency_score": 0.5, "total_tokens": 150.0, "token_count_source": "ollama", "llm_calls": 1,
            "reached_exit_zero": reached, "validated": validated, "validation_category": category,
            **self.trace_metadata,
        }
        if self.trace_suite_override:
            metrics["suite"] = self.trace_suite_override
        trace = {"job_id": self.job_id, "overall_metrics": metrics,
                 "trajectory": [{"state": "EVALUATED", "metadata": {"rag_memory_hit": False}}]}
        out = Path("data/telemetry")
        out.mkdir(parents=True, exist_ok=True)
        (out / f"trace_{self.job_id}.json").write_text(json.dumps(trace), encoding="utf-8")
        Path(self.memory_path).mkdir(parents=True, exist_ok=True)
        (Path(self.memory_path) / "marker").write_text("x", encoding="utf-8")
        return success


class _FakeValidator:
    def __init__(self, spec):
        assert spec["category"] == "validated"
        self.spec = spec


class _FakeRunner:
    observed = {"c_case.py": ("Execution", "ZeroDivisionError: division by zero"),
                "d_case.py": ("Compilation", "SyntaxError")}

    def __init__(self, path):
        self.path = path

    def execute(self):
        original = Path(self.path).name.replace("regression_", "")
        stage, stderr = self.observed[original]
        return ExecutionResult(success=False, stage=stage, stdout="", stderr=stderr, runtime_ms=1.0, exit_code=1)


@pytest.fixture
def workspace(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(evaluate, "Agent", _FakeAgent)
    monkeypatch.setattr(evaluate, "HiddenValidator", _FakeValidator)
    monkeypatch.setattr(evaluate.RunnerFactory, "get_runner", staticmethod(lambda p: _FakeRunner(p)))
    monkeypatch.setattr(evaluate, "VALIDATION_ROOT", tmp_path / "data" / "validation")
    monkeypatch.setattr(_FakeAgent, "instances", [])
    monkeypatch.setattr(_FakeAgent, "outcomes", {})
    monkeypatch.setattr(_FakeAgent, "raises", {})
    monkeypatch.setattr(_FakeAgent, "trace_suite_override", None)

    bench = Path("data/benchmarks")
    bench.mkdir(parents=True)
    for name in MANIFEST["benchmarks"]:
        (bench / name).write_text("pass\n", encoding="utf-8")
    (bench / "SUITE_VERSION").write_text("v2\n", encoding="utf-8")
    hidden = Path("data/validation/v2")
    hidden.mkdir(parents=True)
    (hidden / "manifest.json").write_text(json.dumps(MANIFEST), encoding="utf-8")
    return tmp_path


def _report(results_dir) -> str:
    return (Path(results_dir) / "evaluation_report.md").read_text(encoding="utf-8")


# --- memory isolation (from the previous round) -------------------------------

def test_each_run_starts_with_a_new_empty_memory(workspace):
    evaluate.run_evaluation_suite()
    first = Path(_FakeAgent.instances[0].memory_path)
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
    assert [a.memory_was_empty for a in _FakeAgent.instances] == [True, False, False, False]


def test_explicit_memory_path_is_used(workspace):
    evaluate.run_evaluation_suite(memory_path="custom/mem")
    # Compare as paths: on Windows the same path is spelled custom\mem.
    assert {Path(a.memory_path) for a in _FakeAgent.instances} == {Path("custom/mem")}


def test_benchmarks_run_in_filename_order(workspace):
    evaluate.run_evaluation_suite()
    assert [a.trace_metadata["benchmark"] for a in _FakeAgent.instances] == [
        "a_case.cpp", "b_case.py", "c_case.py", "d_case.py"]


def test_empty_benchmark_folder_is_an_error_not_a_mock(workspace):
    for f in Path("data/benchmarks").glob("*_case.*"):
        f.unlink()
    with pytest.raises(FileNotFoundError):
        evaluate.run_evaluation_suite()
    assert _FakeAgent.instances == []


def test_dummy_agent_and_mock_generator_are_gone():
    assert not hasattr(evaluate, "DummyAgent")
    assert not hasattr(evaluate, "setup_mock_benchmarks")


# --- suite version and manifest ----------------------------------------------

def test_missing_suite_version_is_an_error(workspace):
    Path("data/benchmarks/SUITE_VERSION").unlink()
    with pytest.raises(FileNotFoundError):
        evaluate.run_evaluation_suite()


def test_benchmark_without_manifest_entry_is_an_error(workspace):
    Path("data/benchmarks/e_new.py").write_text("pass\n", encoding="utf-8")
    with pytest.raises(ValueError, match="e_new.py"):
        evaluate.run_evaluation_suite()


def test_manifest_entry_without_file_is_an_error(workspace):
    Path("data/benchmarks/d_case.py").unlink()
    with pytest.raises(ValueError, match="d_case.py"):
        evaluate.run_evaluation_suite()


def test_traces_from_another_suite_are_refused(workspace, monkeypatch):
    monkeypatch.setattr(_FakeAgent, "trace_suite_override", "v1")
    with pytest.raises(RuntimeError, match="must not be mixed"):
        evaluate.run_evaluation_suite()


# --- categories and report ----------------------------------------------------

def test_validator_only_for_validated_benchmarks(workspace):
    evaluate.run_evaluation_suite()
    by_name = {a.trace_metadata["benchmark"]: a for a in _FakeAgent.instances}
    assert isinstance(by_name["a_case.cpp"].validator, _FakeValidator)
    assert isinstance(by_name["b_case.py"].validator, _FakeValidator)
    assert by_name["c_case.py"].validator is None
    assert by_name["d_case.py"].validator is None
    for agent in _FakeAgent.instances:
        assert agent.trace_metadata["suite"] == "v2"
        assert agent.trace_metadata["category"] == MANIFEST["benchmarks"][agent.trace_metadata["benchmark"]]["category"]


def test_report_separates_validated_regression_and_excluded(workspace, monkeypatch):
    monkeypatch.setattr(_FakeAgent, "outcomes", {
        "a_case.cpp": (True, True, None),
        "b_case.py": (True, False, "BEHAVIOUR_MISMATCH"),   # exit 0 but wrong
        "c_case.py": (True, None, None),
        "d_case.py": (False, None, None),
    })
    report = _report(evaluate.run_evaluation_suite())

    validated, rest = report.split("## 2. Runner Regression Checks", 1)
    regression, excluded = rest.split("## 3. Excluded Benchmarks", 1)

    assert "Validated Convergence Rate:** 50.00% (1/2)" in validated
    assert "Reached exit code 0 (not validated, same 2 benchmarks):** 100.00% (2/2)" in validated
    assert "| b_case.py | PY | FAIL | BEHAVIOUR_MISMATCH | yes |" in validated
    assert "c_case.py" not in validated and "d_case.py" not in validated

    assert "**Passed:** 2/2" in regression
    assert "| c_case.py | Execution | ZeroDivisionError | Execution | 1 | PASS |" in regression
    assert "a_case.cpp" not in regression

    assert "| c_case.py | yes |" in excluded
    assert "| d_case.py | no |" in excluded
    assert "a_case.cpp" not in excluded
    assert "Historical v1 results" in report


def test_regression_check_fails_on_wrong_classification(workspace, monkeypatch):
    monkeypatch.setattr(_FakeRunner, "observed", {"c_case.py": ("Execution", "ValueError"),
                                                  "d_case.py": ("Execution", "boom")})
    report = _report(evaluate.run_evaluation_suite())
    assert "**Passed:** 0/2" in report


def test_unavailable_validation_is_flagged(workspace, monkeypatch):
    monkeypatch.setattr(_FakeAgent, "outcomes", {"a_case.cpp": (True, False, "VALIDATION_UNAVAILABLE")})
    report = _report(evaluate.run_evaluation_suite())
    assert "WARNING: hidden validation unavailable for 1 benchmark(s)" in report
    assert "`a_case.cpp`: no detail recorded" in report


def test_unavailable_validation_detail_is_listed(workspace, monkeypatch):
    monkeypatch.setattr(_FakeAgent, "outcomes", {"a_case.cpp": (True, False, "VALIDATION_UNAVAILABLE")})
    original_run = _FakeAgent.run

    def run_with_detail(self):
        self.trace_metadata["validation_detail"] = "sanitizer build failed: cannot find -lasan"
        return original_run(self)

    monkeypatch.setattr(_FakeAgent, "run", run_with_detail)
    report = _report(evaluate.run_evaluation_suite())
    assert "`a_case.cpp`: sanitizer build failed: cannot find -lasan" in report


def test_results_are_stored_per_suite_with_run_info(workspace):
    results_dir = Path(evaluate.run_evaluation_suite())
    assert results_dir.parent == Path("results/v2")
    assert (results_dir / "evaluation_report.md").is_file()
    assert Path("evaluation_report.md").read_text() == (results_dir / "evaluation_report.md").read_text()
    assert len(list((results_dir / "telemetry").glob("trace_*.json"))) == 4

    info = json.loads((results_dir / "run_info.json").read_text())
    assert info["suite"] == "v2"
    assert len(info["suite_hash"]) == 64 and len(info["manifest_hash"]) == 64
    assert info["counts"] == {"validated_benchmarks": 2, "regression_benchmarks": 2,
                              "validated_fixes": 2, "regression_checks_passed": 2,
                              "infrastructure_failures": 0}
    assert info["infrastructure_failures"] == []
    assert len(info["regression_checks"]) == 2


def test_two_runs_get_separate_results_folders(workspace):
    first = evaluate.run_evaluation_suite()
    second = evaluate.run_evaluation_suite()
    assert first != second and Path(first).is_dir() and Path(second).is_dir()


# --- infrastructure failures (first v2 evaluation regression) -----------------

def _tokenize_error():
    from ollama import ResponseError
    return ResponseError("tokenize error: ", 500)


def test_one_llm_failure_does_not_abort_the_evaluation(workspace, monkeypatch):
    monkeypatch.setattr(_FakeAgent, "raises", {"a_case.cpp": _tokenize_error()})
    results_dir = evaluate.run_evaluation_suite()

    assert [Path(a.file_path).name.split("_", 2)[-1] for a in _FakeAgent.instances] == [
        "a_case.cpp", "b_case.py", "c_case.py", "d_case.py"], "every benchmark still runs"
    info = json.loads((Path(results_dir) / "run_info.json").read_text(encoding="utf-8"))
    assert info["counts"]["infrastructure_failures"] == 1
    (failure,) = info["infrastructure_failures"]
    assert failure == {
        "filename": "a_case.cpp", "category": "validated", "job_id": failure["job_id"],
        "status": "INFRASTRUCTURE_ERROR", "error_type": "ResponseError",
        "error": "tokenize error: (status code: 500)",
    }
    assert failure["job_id"].endswith("_a_case")


def test_infrastructure_failure_is_excluded_from_convergence(workspace, monkeypatch):
    monkeypatch.setattr(_FakeAgent, "raises", {"a_case.cpp": _tokenize_error()})
    monkeypatch.setattr(_FakeAgent, "outcomes", {"b_case.py": (True, True, None)})
    report = _report(evaluate.run_evaluation_suite())

    validated, rest = report.split("## 2. Runner Regression Checks", 1)
    assert "Validated Convergence Rate:** 100.00% (1/1)" in validated
    assert "Reached exit code 0 (not validated, same 1 benchmarks):** 100.00% (1/1)" in validated
    assert "1 further validated benchmark(s) had an infrastructure failure and are not counted: a_case.cpp" \
        in validated
    assert "| a_case.cpp |" not in validated, "not listed as a pass or a fail"
    assert "BEHAVIOUR_MISMATCH" not in report and "NO_EXIT_ZERO" not in report

    assert "WARNING: 1 benchmark(s) did not complete because of an infrastructure failure" in report
    infra = report.split("## 4. Infrastructure Failures (1, no verdict)", 1)[1]
    assert "| a_case.cpp | validated | INFRASTRUCTURE_ERROR | ResponseError | " \
           "tokenize error: (status code: 500) |" in infra


def test_regression_benchmark_infrastructure_failure_keeps_its_runner_check(workspace, monkeypatch):
    monkeypatch.setattr(_FakeAgent, "raises", {"c_case.py": ConnectionError("Failed to connect to Ollama.")})
    report = _report(evaluate.run_evaluation_suite())
    regression, rest = report.split("## 2. Runner Regression Checks", 1)[1].split("## 3. Excluded Benchmarks", 1)
    excluded, infra = rest.split("## 4. Infrastructure Failures", 1)
    assert "| c_case.py | Execution | ZeroDivisionError | Execution | 1 | PASS |" in regression
    assert "c_case.py" not in excluded
    assert "| c_case.py | regression | INFRASTRUCTURE_ERROR | ConnectionError | Failed to connect to Ollama. |" \
        in infra


@pytest.mark.parametrize("make_exc", [
    lambda: __import__("agent.llm_agent", fromlist=["x"]).PromptTooLargeError(100, 20_000),
    lambda: __import__("docker.errors", fromlist=["x"]).DockerException("daemon unavailable"),
    lambda: ConnectionError("refused"),
])
def test_each_infrastructure_exception_is_classified(workspace, monkeypatch, make_exc):
    exc = make_exc()
    monkeypatch.setattr(_FakeAgent, "raises", {"b_case.py": exc})
    info = json.loads((Path(evaluate.run_evaluation_suite()) / "run_info.json").read_text(encoding="utf-8"))
    assert [(f["filename"], f["error_type"]) for f in info["infrastructure_failures"]] == [
        ("b_case.py", type(exc).__name__)]


@pytest.mark.parametrize("exc", [KeyError("bug"), ValueError("bug"), TypeError("bug"), RuntimeError("bug")])
def test_programming_errors_still_stop_the_run(workspace, monkeypatch, exc):
    monkeypatch.setattr(_FakeAgent, "raises", {"a_case.cpp": exc})
    with pytest.raises(type(exc)):
        evaluate.run_evaluation_suite()


def test_all_benchmarks_failing_still_writes_a_report(workspace, monkeypatch):
    monkeypatch.setattr(_FakeAgent, "raises", {n: _tokenize_error() for n in MANIFEST["benchmarks"]})
    report = _report(evaluate.run_evaluation_suite())
    assert "Validated Convergence Rate:** 0.00% (0/0)" in report
    assert "## 4. Infrastructure Failures (4, no verdict)" in report


def test_error_detail_is_one_short_line(workspace, monkeypatch):
    from ollama import ResponseError
    monkeypatch.setattr(_FakeAgent, "raises", {"a_case.cpp": ResponseError("line1\nline2 | " + "x" * 1000, 500)})
    info = json.loads((Path(evaluate.run_evaluation_suite()) / "run_info.json").read_text(encoding="utf-8"))
    detail = info["infrastructure_failures"][0]["error"]
    assert "\n" not in detail and len(detail) <= 300 and detail.startswith("line1 line2 |")


def test_no_infrastructure_section_when_everything_completes(workspace):
    report = _report(evaluate.run_evaluation_suite())
    assert "Infrastructure Failures" not in report and "did not complete" not in report
