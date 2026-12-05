"""Benchmark evaluation for the agentic debugger.

The suite in data/benchmarks (version in SUITE_VERSION; currently v3, 40
HumanEvalFix tasks, all validated) splits benchmarks into two categories,
defined in the hidden manifest data/validation/<suite>/manifest.json:

- validated:  the agent runs with a HiddenValidator. A benchmark counts as fixed
              only when its hidden correctness checks pass. These form the
              "validated debugging convergence" rate.
- regression: no defensible correctness spec. The original file is run once
              through the runner to check it is classified as expected (runner
              regression check). The agent also runs on it, without validation;
              that outcome is reported separately and is part of no rate, and
              its fixes are never stored in memory.

A benchmark whose agent run fails because a service it depends on failed
(Ollama, Docker, or a prompt over the LLM budget) is recorded as an
infrastructure failure: it has no verdict, is listed separately, and is left
out of every rate and average. Other exceptions are programming errors and
still stop the run.

Results of different suite versions are never combined: v1 (commit 1d13c25,
success = exit code 0) and v2 (18 hand-written benchmarks, retired; kept as
validator test fixtures) are historical.
"""

import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

import matplotlib.pyplot as plt
from docker.errors import DockerException
from ollama import ResponseError

from agent.agent import Agent
from agent.llm_agent import PromptTooLargeError
from agent.validation import (
    DEFAULT_VALIDATION_ROOT,
    VALIDATION_UNAVAILABLE,
    HiddenValidator,
    load_manifest,
)
from core.factory import RunnerFactory

BENCHMARK_DIR = Path("data/benchmarks")
VALIDATION_ROOT = DEFAULT_VALIDATION_ROOT
RESULTS_ROOT = Path("results")
SUITE_VERSION_FILE = "SUITE_VERSION"

# Fresh vector memory for every evaluation run. The default store
# (data/chroma_db) is shared with the CLI/API and keeps fixes from earlier runs,
# which would let the agent "recall" fixes for the same benchmark files.
EVALUATION_MEMORY_ROOT = Path("data/evaluation_memory")

INFRASTRUCTURE_ERROR = "INFRASTRUCTURE_ERROR"
# Exceptions from agent.run() that mean a dependency failed, not the repair:
# - ollama.ResponseError: the Ollama server returned an error (e.g. HTTP 500
#   "tokenize error", 404 model not found);
# - ConnectionError: the Ollama client could not reach the server (it raises
#   the builtin ConnectionError), or another connection failure;
# - PromptTooLargeError: the prompt exceeded the LLM budget and was not sent;
# - docker.errors.DockerException: the Docker daemon or API failed outside the
#   sandbox wrapper's own handling.
# Anything else (KeyError, ValueError, ...) is a bug and is not caught.
INFRASTRUCTURE_EXCEPTIONS = (ResponseError, ConnectionError, PromptTooLargeError, DockerException)
_ERROR_DETAIL_CHARS = 300


def _infrastructure_failure(asset_path: Path, category: str, job_id: str, exc: BaseException) -> dict:
    # Only the exception type and a short, single-line message are kept. The
    # message comes from Ollama/Docker/the prompt budget, not from the hidden
    # validator, whose results never raise.
    detail = " ".join(str(exc).split())[:_ERROR_DETAIL_CHARS]
    return {
        "filename": asset_path.name,
        "category": category,
        "job_id": job_id,
        "status": INFRASTRUCTURE_ERROR,
        "error_type": type(exc).__name__,
        "error": detail,
    }


def _fresh_memory_path() -> Path:
    run_id = time.strftime("%Y%m%d-%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
    path = EVALUATION_MEMORY_ROOT / f"run_{run_id}"
    suffix = 1
    while path.exists():
        path = EVALUATION_MEMORY_ROOT / f"run_{run_id}_{suffix}"
        suffix += 1
    path.mkdir(parents=True)
    return path


def read_suite_version(benchmark_dir: Path = BENCHMARK_DIR) -> str:
    version_file = Path(benchmark_dir) / SUITE_VERSION_FILE
    if not version_file.is_file():
        raise FileNotFoundError(f"Missing {version_file}; cannot tell which benchmark suite this is.")
    version = version_file.read_text(encoding="utf-8").strip()
    if not version:
        raise ValueError(f"{version_file} is empty.")
    return version


def _hash_files(paths) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda p: p.name):
        digest.update(path.name.encode("utf-8") + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def check_manifest_coverage(manifest: dict, benchmark_files) -> None:
    names = {p.name for p in benchmark_files}
    specified = set(manifest.get("benchmarks", {}))
    missing, extra = sorted(names - specified), sorted(specified - names)
    if missing or extra:
        raise ValueError(
            f"Benchmark files and manifest '{manifest.get('suite')}' disagree. "
            f"Not in manifest: {missing}. In manifest but no file: {extra}."
        )
    for name, spec in manifest["benchmarks"].items():
        if spec.get("category") not in ("validated", "regression"):
            raise ValueError(f"Manifest entry {name} has unknown category {spec.get('category')!r}.")


def run_runner_regression(asset_path: Path, expected: dict, scratch_dir: Path) -> dict:
    """Run the original (unfixed) benchmark through the runner, without the agent,
    and check that the runner classifies the failure as expected."""
    target = scratch_dir / f"regression_{asset_path.name}"
    shutil.copy2(asset_path, target)
    result = RunnerFactory.get_runner(str(target)).execute()

    passed = (not result.success) and result.stage == expected["stage"]
    needle = expected.get("stderr_contains")
    if needle is not None:
        passed = passed and needle in (result.stderr or "")
    return {
        "filename": asset_path.name,
        "expected_stage": expected["stage"],
        "expected_stderr_contains": needle,
        "observed_stage": result.stage,
        "observed_exit_code": result.exit_code,
        "passed": passed,
    }


def _avg(values):
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def _pct(part, whole):
    return (part / whole * 100.0) if whole else 0.0



def _write_regression_sections(rf, regression_results: list, excluded_records: list) -> None:
    n_reg = len(regression_results)
    rf.write(f"## 2. Runner Regression Checks ({n_reg} benchmarks, original files, no agent)\n")
    rf.write("Checks that the runner classifies each original failure as expected. "
             "Not part of debugging convergence.\n\n")
    rf.write(f"* **Passed:** {sum(1 for r in regression_results if r['passed'])}/{n_reg}\n\n")
    rf.write("| Benchmark | Expected Stage | Expected in stderr | Observed Stage | Exit Code | Result |\n")
    rf.write("| --- | --- | --- | --- | --- | --- |\n")
    for r in regression_results:
        rf.write(f"| {r['filename']} | {r['expected_stage']} | {r['expected_stderr_contains'] or ''} "
                 f"| {r['observed_stage']} | {r['observed_exit_code']} | {'PASS' if r['passed'] else 'FAIL'} |\n")
    rf.write("\n")

    rf.write(f"## 3. Excluded Benchmarks: Agent Outcomes ({len(excluded_records)}, unvalidated)\n")
    rf.write("No defensible correctness specification exists for these, so exit code 0 is reported "
             "for information only. Not part of any rate; fixes are not stored in memory.\n\n")
    rf.write("| Benchmark | Reached Exit 0 | Retries | LLM Calls | Total Tokens |\n")
    rf.write("| --- | --- | --- | --- | --- |\n")
    for r in excluded_records:
        rf.write(f"| {r['filename']} | {'yes' if r['reached_exit_zero'] else 'no'} | {r['retry_cycles']} "
                 f"| {r['llm_calls']} | {r['total_tokens']:.0f} |\n")


def _write_report(path: Path, info: dict, validated_records: list, excluded_records: list,
                  regression_results: list, infrastructure_failures: list = ()) -> None:
    # Benchmarks with an infrastructure failure have no verdict and are not in
    # validated_records/excluded_records, so every rate below leaves them out.
    n_valid = len(validated_records)
    infra_validated = [f for f in infrastructure_failures if f["category"] == "validated"]
    validated_fixes = sum(1 for r in validated_records if r["validated"] is True)
    exit_zero = sum(1 for r in validated_records if r["reached_exit_zero"])
    unavailable = sum(1 for r in validated_records if r["validation_category"] == VALIDATION_UNAVAILABLE)

    rag_active = [r for r in validated_records if r["rag_hits"] > 0]
    rag_cold = [r for r in validated_records if r["rag_hits"] == 0]
    py = [r for r in validated_records if r["language"] == "py"]
    cpp = [r for r in validated_records if r["language"] == "cpp"]

    with open(path, "w", encoding="utf-8") as rf:
        rf.write(f"# Evaluation Report: benchmark suite {info['suite']}\n\n")
        rf.write(f"* **Suite:** {info['suite']} (benchmark hash `{info['suite_hash'][:12]}`, "
                 f"manifest hash `{info['manifest_hash'][:12]}`)\n")
        rf.write(f"* **Code commit:** `{info['commit']}`\n")
        rf.write(f"* **Vector memory for this run:** `{info['memory_path']}` (new and empty at start)\n")
        rf.write(f"* **Token count source(s):** {', '.join(info['token_sources']) or 'none'}\n")
        rf.write("* **Historical v1 results** (commit 1d13c25, success = exit code 0) are not comparable "
                 "and are not included.\n")
        if info["suite"] != "v2":
            rf.write("* **Retired suite v2** (18 hand-written benchmarks) results are not comparable "
                     "and are not included.\n")
        if infrastructure_failures:
            rf.write(f"* **WARNING: {len(infrastructure_failures)} benchmark(s) did not complete because of an "
                     "infrastructure failure** and have no verdict; they are excluded from every rate and "
                     "average below (see section 4).\n")
        rf.write("\n")

        rf.write(f"## 1. Validated Debugging Convergence ({n_valid} benchmarks)\n")
        rf.write("A benchmark counts as fixed only if the patched program passes its hidden correctness checks.\n")
        if infra_validated:
            rf.write(f"{len(infra_validated)} further validated benchmark(s) had an infrastructure failure and "
                     f"are not counted: {', '.join(f['filename'] for f in infra_validated)}.\n")
        rf.write("\n")
        rf.write(f"* **Validated Convergence Rate:** {_pct(validated_fixes, n_valid):.2f}% "
                 f"({validated_fixes}/{n_valid})\n")
        rf.write(f"* **Reached exit code 0 (not validated, same {n_valid} benchmarks):** "
                 f"{_pct(exit_zero, n_valid):.2f}% ({exit_zero}/{n_valid})\n")
        if unavailable:
            rf.write(f"* **WARNING: hidden validation unavailable for {unavailable} benchmark(s)** "
                     "(infrastructure problem; those runs have no verdict):\n")
            for r in validated_records:
                if r["validation_category"] == VALIDATION_UNAVAILABLE:
                    detail = " ".join(str(r.get("validation_detail") or "no detail recorded").split())[:300]
                    rf.write(f"  * `{r['filename']}`: {detail}\n")
        rf.write(f"* **Average Retry Cycles per Job:** {_avg(r['retry_cycles'] for r in validated_records):.2f}\n")
        rf.write(f"* **Average Total Tokens per Job:** {_avg(r['total_tokens'] for r in validated_records):.1f}\n")
        rf.write("* **Average Total Tokens per Validated Fix:** "
                 f"{_avg(r['total_tokens'] for r in validated_records if r['validated'] is True):.1f}\n")
        rf.write(f"* **Average Python Latency:** {_avg(r['latency_ms'] for r in py):.2f} ms\n")
        rf.write(f"* **Average C++ Compilation/Execution Latency:** {_avg(r['latency_ms'] for r in cpp):.2f} ms\n\n")

        rf.write("### RAG Cache Summary (validated set)\n")
        rf.write("Descriptive only: the two groups contain different benchmark files, "
                 "so differences are not a controlled measurement of the memory's effect.\n\n")
        rf.write("| Metric Dimension | Cache Hits (Active) | Cache Misses (Cold) |\n")
        rf.write("| --- | --- | --- |\n")
        rf.write(f"| Jobs | {len(rag_active)} | {len(rag_cold)} |\n")
        rf.write(f"| Validated Fixes | {sum(1 for r in rag_active if r['validated'] is True)} "
                 f"| {sum(1 for r in rag_cold if r['validated'] is True)} |\n")
        rf.write(f"| Average Retry Loop Allocation | {_avg(r['retry_cycles'] for r in rag_active):.2f} cycles "
                 f"| {_avg(r['retry_cycles'] for r in rag_cold):.2f} cycles |\n")
        rf.write(f"| Average Total Tokens per Job | {_avg(r['total_tokens'] for r in rag_active):.1f} "
                 f"| {_avg(r['total_tokens'] for r in rag_cold):.1f} |\n")
        rf.write("| Legacy Efficiency Score (code change per 1k estimated tokens) "
                 f"| {_avg(r['efficiency_score'] for r in rag_active):.2f} "
                 f"| {_avg(r['efficiency_score'] for r in rag_cold):.2f} |\n\n")

        rf.write("### Per-File Results (validated set)\n")
        rf.write("| Benchmark | Language | Validated | Failure Category | Reached Exit 0 | Latency | Retries "
                 "| LLM Calls | Total Tokens | Token Source | Legacy Efficiency Score |\n")
        rf.write("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n")
        for r in validated_records:
            rf.write(
                f"| {r['filename']} | {r['language'].upper()} | {'PASS' if r['validated'] is True else 'FAIL'} "
                f"| {'' if r['validated'] is True else (r['validation_category'] or 'NO_EXIT_ZERO')} "
                f"| {'yes' if r['reached_exit_zero'] else 'no'} | {r['latency_ms']:.1f} ms | {r['retry_cycles']} "
                f"| {r['llm_calls']} | {r['total_tokens']:.0f} | {r['token_count_source']} "
                f"| {r['efficiency_score']:.2f} |\n"
            )
        rf.write("\n")

        n_reg = len(regression_results)
        if not regression_results and not excluded_records:
            # A suite with only validated benchmarks (v3): sections 2-3 would be empty.
            rf.write("Sections 2-3 (runner regression checks, excluded benchmarks) are empty: "
                     "every benchmark in this suite is validated.\n")
        else:
            _write_regression_sections(rf, regression_results, excluded_records)

        if infrastructure_failures:
            rf.write(f"\n## 4. Infrastructure Failures ({len(infrastructure_failures)}, no verdict)\n")
            rf.write("The agent run stopped because a dependency failed (Ollama, Docker or the LLM prompt "
                     "budget). These are not wrong fixes and are excluded from all rates and averages.\n\n")
            rf.write("| Benchmark | Category | Status | Error Type | Detail |\n")
            rf.write("| --- | --- | --- | --- | --- |\n")
            for f in infrastructure_failures:
                detail = f["error"].replace("|", "\\|")
                rf.write(f"| {f['filename']} | {f['category']} | {f['status']} | {f['error_type']} | {detail} |\n")


def _write_chart(path: Path, records: list) -> None:
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, ax = plt.subplots(figsize=(10, 6))

    py_records = [r for r in records if r["language"] == "py"]
    cpp_records = [r for r in records if r["language"] == "cpp"]

    ax.scatter(
        [r["retry_cycles"] for r in py_records],
        [r["latency_ms"] for r in py_records],
        color="#3776AB", s=150, alpha=0.85, edgecolors='black', linewidths=1.5, label="Python Target Stack"
    )
    ax.scatter(
        [r["retry_cycles"] for r in cpp_records],
        [r["latency_ms"] for r in cpp_records],
        color="#00599C", s=150, alpha=0.85, edgecolors='black', linewidths=1.5, marker="s",
        label="C++ Compiler Target Stack"
    )

    ax.set_title("System Infrastructure Scaling: Execution Latency Overhead vs. Retry Allocation", fontsize=14,
                 fontweight='bold', pad=15)
    ax.set_xlabel("FSM Retry Loop Allocation Count (Cycles)", fontsize=12, fontweight='semibold')
    ax.set_ylabel("Total Job Processing Latency Footprint (ms)", fontsize=12, fontweight='semibold')

    all_cycles = [r["retry_cycles"] for r in records]
    ax.set_xticks(range(min(all_cycles) if all_cycles else 0, (max(all_cycles) if all_cycles else 4) + 2))

    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none", shadow=True)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def run_evaluation_suite(memory_path=None):
    """Run every benchmark of the current suite and write a report.

    memory_path: vector-memory directory for this run. By default a new, empty
    directory under data/evaluation_memory/ is created, so the run starts with
    no stored fixes. Memory still accumulates across files within the run.

    Returns the results directory (results/<suite>/<timestamp>_<commit>/).
    """
    benchmark_dir = BENCHMARK_DIR
    scratch_dir = Path("data/evaluation_scratch")
    telemetry_dir = Path("data/telemetry")

    benchmark_files = []
    for ext in ("*.py", "*.cpp"):
        benchmark_files.extend(benchmark_dir.glob(ext))

    if not benchmark_files:
        raise FileNotFoundError(
            f"No benchmark programs (*.py, *.cpp) found in '{benchmark_dir}'. "
            "Refusing to evaluate an empty or substituted benchmark set."
        )

    # Sorted so memory accumulates in the same order on every run.
    benchmark_files.sort(key=lambda p: p.name)

    suite = read_suite_version(benchmark_dir)
    manifest = load_manifest(suite, VALIDATION_ROOT)
    check_manifest_coverage(manifest, benchmark_files)

    commit = _git_commit()
    info = {
        "suite": suite,
        "suite_hash": _hash_files(benchmark_files),
        "manifest_hash": hashlib.sha256(
            (Path(VALIDATION_ROOT) / suite / "manifest.json").read_bytes()).hexdigest(),
        "commit": commit,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }

    if scratch_dir.exists():
        shutil.rmtree(scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)

    run_memory_path = Path(memory_path) if memory_path is not None else _fresh_memory_path()
    info["memory_path"] = str(run_memory_path)

    results_dir = RESULTS_ROOT / suite / f"{time.strftime('%Y%m%d-%H%M%S')}_{commit}"
    suffix = 1
    while results_dir.exists():
        results_dir = RESULTS_ROOT / suite / f"{time.strftime('%Y%m%d-%H%M%S')}_{commit}_{suffix}"
        suffix += 1
    (results_dir / "telemetry").mkdir(parents=True)

    evaluation_records = []
    regression_results = []
    infrastructure_failures = []

    print(f"[*] Suite {suite}: processing {len(benchmark_files)} benchmark assets across isolation layer...")
    print(f"[*] Vector memory for this run: {run_memory_path}")

    for asset_path in benchmark_files:
        spec = manifest["benchmarks"][asset_path.name]
        category = spec["category"]

        if category == "regression":
            regression_results.append(run_runner_regression(asset_path, spec["expected_original"], scratch_dir))

        timestamp_token = int(time.time() * 1000)
        scratch_file_target = scratch_dir / f"eval_{timestamp_token}_{asset_path.name}"
        shutil.copy2(asset_path, scratch_file_target)

        current_job_id = f"eval_{int(time.time() * 1000)}_{asset_path.stem}"

        agent_instance = Agent(
            file_path=str(scratch_file_target),
            max_retries=5,
            job_id=current_job_id,
            memory_path=str(run_memory_path),
            validator=HiddenValidator(spec) if category == "validated" else None,
            trace_metadata={
                "suite": suite,
                "suite_hash": info["suite_hash"],
                "manifest_hash": info["manifest_hash"],
                "benchmark": asset_path.name,
                "category": category,
            },
        )
        try:
            agent_instance.run()
        except INFRASTRUCTURE_EXCEPTIONS as exc:
            failure = _infrastructure_failure(asset_path, category, current_job_id, exc)
            infrastructure_failures.append(failure)
            print(f"[Warning] {asset_path.name}: {INFRASTRUCTURE_ERROR} ({failure['error_type']}: "
                  f"{failure['error']}). No verdict; continuing with the next benchmark.")
            continue

        trace_file_path = telemetry_dir / f"trace_{agent_instance.job_id}.json"
        if not trace_file_path.exists():
            print(f"[Warning] Telemetry trace file missing for Job ID: {agent_instance.job_id}. Skipping record.")
            continue

        with open(trace_file_path, "r", encoding="utf-8") as f:
            trace_data = json.load(f)
        shutil.copy2(trace_file_path, results_dir / "telemetry" / trace_file_path.name)

        overall_metrics = trace_data.get("overall_metrics", {})
        if overall_metrics.get("suite") != suite:
            raise RuntimeError(
                f"Trace {trace_file_path.name} belongs to suite {overall_metrics.get('suite')!r}, "
                f"not {suite!r}. Results from different suites must not be mixed."
            )

        rag_hits_count = sum(
            1 for step in trace_data.get("trajectory", [])
            if step.get("metadata", {}).get("rag_memory_hit") is True
        )

        evaluation_records.append({
            "filename": asset_path.name,
            "language": asset_path.suffix.replace(".", ""),
            "category": category,
            "success": overall_metrics.get("success", False),
            "validated": overall_metrics.get("validated"),
            "validation_category": overall_metrics.get("validation_category"),
            "validation_detail": overall_metrics.get("validation_detail"),
            "reached_exit_zero": overall_metrics.get("reached_exit_zero", False),
            "latency_ms": overall_metrics.get("total_execution_time_ms", 0.0),
            "retry_cycles": overall_metrics.get("total_retry_cycles", 0),
            "efficiency_score": overall_metrics.get("efficiency_score", 0.0),
            "total_tokens": overall_metrics.get("total_tokens", 0.0),
            "token_count_source": overall_metrics.get("token_count_source", "unknown"),
            "llm_calls": overall_metrics.get("llm_calls", 0),
            "rag_hits": rag_hits_count,
        })

    validated_records = [r for r in evaluation_records if r["category"] == "validated"]
    excluded_records = [r for r in evaluation_records if r["category"] == "regression"]
    info["token_sources"] = sorted({r["token_count_source"] for r in evaluation_records})
    info["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    info["counts"] = {
        "validated_benchmarks": sum(1 for s in manifest["benchmarks"].values() if s["category"] == "validated"),
        "regression_benchmarks": sum(1 for s in manifest["benchmarks"].values() if s["category"] == "regression"),
        "validated_fixes": sum(1 for r in validated_records if r["validated"] is True),
        "regression_checks_passed": sum(1 for r in regression_results if r["passed"]),
        "infrastructure_failures": len(infrastructure_failures),
    }

    report_path = results_dir / "evaluation_report.md"
    _write_report(report_path, info, validated_records, excluded_records, regression_results,
                  infrastructure_failures)
    (results_dir / "run_info.json").write_text(
        json.dumps({**info, "regression_checks": regression_results,
                    "infrastructure_failures": infrastructure_failures}, indent=2), encoding="utf-8")
    shutil.copy2(report_path, Path("evaluation_report.md"))
    print(f"[+] Report written to: {report_path} (copied to evaluation_report.md)")

    if validated_records:
        chart_path = results_dir / "analytics_chart.png"
        _write_chart(chart_path, validated_records)
        shutil.copy2(chart_path, Path("analytics_chart.png"))
        print(f"[+] Chart written to: {chart_path}")

    return results_dir


if __name__ == "__main__":
    run_evaluation_suite()
