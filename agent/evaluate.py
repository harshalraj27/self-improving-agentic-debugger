import json
import os
import shutil
import time
from difflib import SequenceMatcher
from pathlib import Path
import matplotlib.pyplot as plt
from agent.agent import Agent
import uuid

# Fresh vector memory for every evaluation run. The default store
# (data/chroma_db) is shared with the CLI/API and keeps fixes from earlier runs,
# which would let the agent "recall" fixes for the same benchmark files.
EVALUATION_MEMORY_ROOT = Path("data/evaluation_memory")


def _fresh_memory_path() -> Path:
    run_id = time.strftime("%Y%m%d-%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
    path = EVALUATION_MEMORY_ROOT / f"run_{run_id}"
    suffix = 1
    while path.exists():
        path = EVALUATION_MEMORY_ROOT / f"run_{run_id}_{suffix}"
        suffix += 1
    path.mkdir(parents=True)
    return path


def run_evaluation_suite(memory_path=None):
    """Run every benchmark through the agent and write evaluation_report.md.

    memory_path: vector-memory directory for this run. By default a new, empty
    directory under data/evaluation_memory/ is created, so the run starts with
    no stored fixes. Memory still accumulates across files within the run.
    """
    benchmark_dir = Path("data/benchmarks")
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

    if scratch_dir.exists():
        shutil.rmtree(scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)

    run_memory_path = Path(memory_path) if memory_path is not None else _fresh_memory_path()

    evaluation_records = []

    print(f"[*] Core initialized. Processing {len(benchmark_files)} benchmark assets across isolation layer...")
    print(f"[*] Vector memory for this run: {run_memory_path}")

    for asset_path in benchmark_files:
        timestamp_token = int(time.time() * 1000)
        scratch_filename = f"eval_{timestamp_token}_{asset_path.name}"
        scratch_file_target = scratch_dir / scratch_filename

        shutil.copy2(asset_path, scratch_file_target)

        current_job_id = f"eval_{int(time.time() * 1000)}_{asset_path.stem}"

        agent_instance = Agent(
            file_path=str(scratch_file_target),
            max_retries=5,
            job_id=current_job_id,
            memory_path=str(run_memory_path),
        )
        agent_instance.run()

        associated_job_id = agent_instance.job_id

        trace_file_path = telemetry_dir / f"trace_{associated_job_id}.json"

        if not trace_file_path.exists():
            print(f"[Warning] Telemetry trace file missing for Job ID: {associated_job_id}. Skipping record.")
            continue

        with open(trace_file_path, "r", encoding="utf-8") as f:
            trace_data = json.load(f)

        overall_metrics = trace_data.get("overall_metrics", {})
        trajectory = trace_data.get("trajectory", [])

        success_outcome = overall_metrics.get("success", False)
        total_latency = overall_metrics.get("total_execution_time_ms", 0.0)
        retry_cycles = overall_metrics.get("total_retry_cycles", 0)
        efficiency_score = overall_metrics.get("efficiency_score", 0.0)
        total_tokens = overall_metrics.get("total_tokens", 0.0)
        token_count_source = overall_metrics.get("token_count_source", "unknown")
        llm_calls = overall_metrics.get("llm_calls", 0)

        rag_hits_count = 0
        for step in trajectory:
            metadata = step.get("metadata", {})
            if metadata.get("rag_memory_hit") is True:
                rag_hits_count += 1

        evaluation_records.append({
            "filename": asset_path.name,
            "language": asset_path.suffix.replace(".", ""),
            "success": success_outcome,
            "latency_ms": total_latency,
            "retry_cycles": retry_cycles,
            "efficiency_score": efficiency_score,
            "total_tokens": total_tokens,
            "token_count_source": token_count_source,
            "llm_calls": llm_calls,
            "rag_hits": rag_hits_count
        })

    if not evaluation_records:
        print("[!] Execution loop finished with zero telemetry outputs recorded. Terminating.")
        return

    total_jobs = len(evaluation_records)
    successful_jobs = sum(1 for rec in evaluation_records if rec["success"])
    system_convergence_rate = (successful_jobs / total_jobs) * 100.0

    python_latencies = [rec["latency_ms"] for rec in evaluation_records if rec["language"] == "py"]
    cpp_latencies = [rec["latency_ms"] for rec in evaluation_records if rec["language"] == "cpp"]

    avg_py_latency = sum(python_latencies) / len(python_latencies) if python_latencies else 0.0
    avg_cpp_latency = sum(cpp_latencies) / len(cpp_latencies) if cpp_latencies else 0.0

    rag_active_group = [rec for rec in evaluation_records if rec["rag_hits"] > 0]
    rag_cold_group = [rec for rec in evaluation_records if rec["rag_hits"] == 0]

    avg_rag_retries = sum(r["retry_cycles"] for r in rag_active_group) / len(
        rag_active_group) if rag_active_group else 0.0
    avg_cold_retries = sum(r["retry_cycles"] for r in rag_cold_group) / len(rag_cold_group) if rag_cold_group else 0.0

    avg_rag_efficiency = sum(r["efficiency_score"] for r in rag_active_group) / len(
        rag_active_group) if rag_active_group else 0.0
    avg_cold_efficiency = sum(r["efficiency_score"] for r in rag_cold_group) / len(
        rag_cold_group) if rag_cold_group else 0.0

    def _avg(values):
        values = list(values)
        return sum(values) / len(values) if values else 0.0

    avg_retries_all = _avg(r["retry_cycles"] for r in evaluation_records)
    avg_tokens_all = _avg(r["total_tokens"] for r in evaluation_records)
    avg_tokens_success = _avg(r["total_tokens"] for r in evaluation_records if r["success"])
    avg_rag_tokens = _avg(r["total_tokens"] for r in rag_active_group)
    avg_cold_tokens = _avg(r["total_tokens"] for r in rag_cold_group)
    token_sources = sorted({r["token_count_source"] for r in evaluation_records})

    report_path = Path("evaluation_report.md")
    with open(report_path, "w", encoding="utf-8") as rf:
        rf.write("# System Performance Audit Report\n\n")
        rf.write(f"* **Benchmark programs:** {total_jobs}\n")
        rf.write(f"* **Vector memory for this run:** `{run_memory_path}`\n")
        rf.write(f"* **Token count source(s):** {', '.join(token_sources)}\n")
        rf.write("* **Success criterion:** process exit code 0 (no output correctness check yet)\n\n")

        rf.write("## High-Level System Performance Matrices\n")
        rf.write(f"* **Overall System Convergence Rate:** {system_convergence_rate:.2f}% "
                 f"({successful_jobs}/{total_jobs})\n")
        rf.write(f"* **Average Python Latency:** {avg_py_latency:.2f} ms\n")
        rf.write(f"* **Average C++ Compilation/Execution Latency:** {avg_cpp_latency:.2f} ms\n")
        rf.write(f"* **Average Retry Cycles per Job:** {avg_retries_all:.2f}\n")
        rf.write(f"* **Average Total Tokens per Job:** {avg_tokens_all:.1f}\n")
        rf.write(f"* **Average Total Tokens per Successful Job:** {avg_tokens_success:.1f}\n\n")

        rf.write("## RAG Cache Impact Summary\n")
        rf.write("Descriptive only: the two groups contain different benchmark files, "
                 "so differences are not a controlled measurement of the memory's effect.\n\n")
        rf.write("| Metric Dimension | Cache Hits (Active) | Cache Misses (Cold) |\n")
        rf.write("| --- | --- | --- |\n")
        rf.write(f"| Jobs | {len(rag_active_group)} | {len(rag_cold_group)} |\n")
        rf.write(f"| Average Retry Loop Allocation | {avg_rag_retries:.2f} cycles | {avg_cold_retries:.2f} cycles |\n")
        rf.write(f"| Average Total Tokens per Job | {avg_rag_tokens:.1f} | {avg_cold_tokens:.1f} |\n")
        rf.write(f"| Legacy Efficiency Score (code change per 1k estimated tokens) "
                 f"| {avg_rag_efficiency:.2f} | {avg_cold_efficiency:.2f} |\n\n")

        rf.write("## Per-File Granular Performance Analytics\n")
        rf.write(
            "| Target Asset Filename | Language | Success Status | Execution Latency | Retries "
            "| LLM Calls | Total Tokens | Token Source | Legacy Efficiency Score |\n")
        rf.write("| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n")
        for rec in evaluation_records:
            status_symbol = "PASS" if rec["success"] else "FAIL"
            rf.write(
                f"| {rec['filename']} "
                f"| {rec['language'].upper()} "
                f"| {status_symbol} "
                f"| {rec['latency_ms']:.1f} ms "
                f"| {rec['retry_cycles']} "
                f"| {rec['llm_calls']} "
                f"| {rec['total_tokens']:.0f} "
                f"| {rec['token_count_source']} "
                f"| {rec['efficiency_score']:.2f} |\n"
            )

    print(f"[+] Automated markdown metric report compiled successfully into: {report_path}")

    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, ax = plt.subplots(figsize=(10, 6))

    py_records = [r for r in evaluation_records if r["language"] == "py"]
    cpp_records = [r for r in evaluation_records if r["language"] == "cpp"]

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

    all_cycles = [r["retry_cycles"] for r in evaluation_records]
    ax.set_xticks(range(min(all_cycles) if all_cycles else 0, (max(all_cycles) if all_cycles else 4) + 2))

    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none", shadow=True)
    plt.tight_layout()

    chart_path = Path("analytics_chart.png")
    plt.savefig(chart_path, dpi=200)
    plt.close()

    print(f"[+] System analytics visualization asset rendered securely into: {chart_path}")

if __name__ == "__main__":
    run_evaluation_suite()