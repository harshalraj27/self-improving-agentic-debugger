# Agentic Debugger

A self-improving AI agent that debugs Python and C++ code by running programs, analyzing runtime errors, applying fixes, and learning from past sessions.

Unlike one-shot code assistants, it follows an agentic loop: run buggy code in a sandbox, form a hypothesis about the failure, attempt a fix, re-run, and repeat — until the issue is resolved or a stopping condition is met. Successful debugging sessions are stored as structured traces, then reused via retrieval and fine-tuning to improve future runs.

---

## Motivation

Traditional LLM-based code tools are stateless. They analyze code statically, suggest edits, and carry no memory of prior runtime failures. This project takes an execution-driven approach and addresses three core questions:

- **Debugging by Execution** — Can an agent converge on correct code purely through sandboxed trial, error-trace evaluation, and iterative patching?
- **Evolutionary Memory** — Does semantic retrieval over past successful trajectories reduce multi-turn reasoning overhead for recurring exception patterns?
- **Ablation Under Bounds** — Which exception profiles (e.g., semantic logic bugs vs. structural syntax errors) benefit most from a vector memory layer vs. raw model inference?

---

## Architecture

The system separates its **Control Plane** (state management and orchestration) from its **Compute Plane** (isolated, transient execution environments) to guarantee host isolation, zero side-effects, and horizontal scaling.

```
                           [ EVALUATION SUITE ]
                                    │
                 Runs each benchmark program in turn
                                    │
                                    ▼
┌───────────────────────────────────────────────────────────────────┐
│                      API GATEWAY (FastAPI)                        │
│  Ingests multi-tenant code submissions & manages task queues      │
│  via BackgroundTasks                                              │
└─────────────────────────────────┬─────────────────────────────────┘
                                  │
                                  ▼
┌───────────────────────────────────────────────────────────────────┐
│                 ORCHESTRATION PLANE (Agent Core)                  │
│  Drives the event FSM, captures system state metrics,             │
│  logs training trajectories                                       │
└─────────────────────────────────┬─────────────────────────────────┘
                                  │
         ┌────────────────────────┴────────────────────────┐
         ▼                                                 ▼
┌──────────────────────────┐                   ┌───────────────────────────────┐
│     COMPUTE SANDBOX      │                   │      EVOLUTIONARY MEMORY      │
│  Isolated, transient     │                   │  ChromaDB vector persistence  │
│  Docker container        │                   │  for multi-agent historical   │
│  runtimes                │                   │  lookups                      │
└──────────────────────────┘                   └───────────────────────────────┘
```

### Core Subsystems

| Plane    | Component                 | Role                                                                                                                                                                                    |
| -------- | ------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Control  | FSM Orchestrator          | Drives a closed-loop, event-driven state machine via a lightweight transition engine. Eliminates loop deadlocks by enforcing deterministic state changes via explicit execution tokens. |
| Compute  | Isolation Sandbox         | Abstracts language runtimes through a unified factory runner. All compilation and execution cycles run inside temporary, unprivileged Docker containers.                                |
| Memory   | Vector RAG Core           | Indexes successful multi-step trajectory repairs into a vector space, surfacing past solutions to inform current debugging passes.                                                      |
| Data     | Telemetry Tracer          | Profiles state execution intervals, code mutation magnitude, and token expenditure per job.                                                                                             |
| Learning | Dataset & Tuning Pipeline | Curates successful multi-turn trajectory logs into chat-format (`messages`) JSONL and runs parameter-efficient optimization via low-rank adapters.                                        |

---

## Production Infrastructure

### 1. Compute Sandboxing

Untrusted code is mounted and executed via the Docker SDK inside an isolated Linux container built on `python:3.11-slim`.

- **Security constraints:** Containers run with network disabled (`network_disabled=True`), a hard memory ceiling (`mem_limit="128m"`), and a non-root system profile (`sandbox_user`).
- **Volume isolation:** Target directories are absolute-resolved and mounted as read-only (`mode: "ro"`).
- **Chained execution (C++):** Multi-step workflows (compile + run) are piped into a single bash payload that redirects outputs to an isolated scratch partition:

```
/bin/sh -c "g++ -Wall target.cpp -o /tmp/temp_exec && /tmp/temp_exec"
```

- **Fault-tolerant named pipes:** Windows pipe connection drops (`ConnectionError` / `ReadTimeout`) on hard processing timeouts are caught, the runaway process is force-killed, and the lifecycle state maps to POSIX exit code `124`.

### 2. Event-Driven Finite State Machine

The agent loop transitions across a strict state graph via Python pattern matching, avoiding the fragility of generic prompt chains.

| State             | Action                                                                                         |
| ----------------- | ---------------------------------------------------------------------------------------------- |
| `READY`           | Invokes `RunnerFactory` to map the runtime context and trigger containerized execution.        |
| `OBSERVED`        | Evaluates the captured `ExecutionResult` to trigger either a progress or halting vector.       |
| `EVALUATED`       | Reads fresh file text from disk and queries vector memory for context injection.               |
| `ACTION_SELECTED` | Queries the local Ollama daemon (`qwen2.5-coder:7b`) with temperature locked to `0.0`.         |
| `ACTED`           | Applies regex parsing to isolate the code fence and overwrites the disk scratch path in-place. |
| `TERMINATED`      | Sink state — resource de-allocation, metric calculation, and trajectory dataset serialization. |

### 3. Vector Memory Cache

When a complex exception is resolved across multiple iterations, the initial `stderr` footprint is indexed alongside the working patch in a local ChromaDB persistence layer.

- **Only verified fixes are stored:** a fix enters memory only when it passes hidden correctness validation (see [Benchmarking](#benchmarking)). The CLI and API have no validator yet, so they read from memory but never write to it.
- **Semantic vectorization:** Raw text maps to a 384-dimensional dense vector using `all-MiniLM-L6-v2` (SentenceTransformers).
- **Heuristic filter gate:** Distance lookups apply a cosine similarity threshold (≤ 0.55) to prevent false-positive context injection.

### 4. Async Multi-Tenant Web Gateway

The platform implements an async job-polling pattern via FastAPI and Uvicorn.

- Multi-tenant payloads are ingested via async endpoints, mapped to unique filesystem workspaces, and offloaded to worker pools via `BackgroundTasks`.
- Clients receive an immediate `202 Accepted` tracking token.

### 5. Trajectory Curation & PEFT Fine-Tuning

**`build_dataset.py`** — Processes raw telemetry logs, keeps only traces whose fix passed hidden validation, takes the prompt-response pair from the final `ACTION_SELECTED` frame (the call that produced the verified fix), and compiles them into a chat-format JSONL dataset (one `{"messages": [{"role": ..., "content": ...}]}` record per line, with `system`, `user` and `assistant` turns).

**`fine_tune.py`** — Runs a parameter-efficient training harness targeting base models (e.g., `Qwen/Qwen2.5-Coder-1.5B`). Features `bfloat16`/`fp16` precision, gradient checkpointing, and LoRA adapters targeting attention layers (`q_proj`, `v_proj`, `k_proj`, `o_proj`).

---

## Design Decisions & Trade-offs

I built this in five layers, each replacing a simpler approach I tried first and abandoned for a specific reason.

**FSM orchestration.** My first version was a plain while-loop calling the LLM repeatedly until the code ran clean. It worked on easy bugs but had no principled way to detect that it was stuck retrying the same broken fix, or to recover cleanly from a malformed patch. I replaced it with an event-driven FSM using Python's structural pattern matching (`match`/`case`) over explicit state objects — `READY → OBSERVED → EVALUATED → ACTION_SELECTED → ACTED → TERMINATED`. Each transition is a deterministic function of the current state and the last execution result, so there's no ambiguity about what happens next and no risk of looping indefinitely.

**Docker sandboxing.** Running LLM-generated code directly on my own machine was a non-starter — a bad patch could do anything, and I had no way to bound that risk with a plain subprocess call. I isolated execution into transient containers (`python:3.11-slim`) with the network disabled, a 128MB memory ceiling, a non-root `sandbox_user`, and read-only volume mounts. I hit a specific bug while testing this on Windows: named-pipe connections to the Docker daemon would silently drop mid-execution (`ConnectionError` / `ReadTimeout`) on longer C++ compiles, crashing the run with no usable error message. I added a wrapper that catches that specific failure mode, force-kills the container, and maps it to a clean POSIX exit code `124` (timeout) instead of an unhandled exception.

**Vector memory (RAG cache).** Without memory, every recurring exception — the same `IndexError` pattern showing up across different test files, for instance — triggered a full multi-turn debugging loop from scratch every time. I indexed each resolved exception's `stderr` output alongside its working patch into ChromaDB using `all-MiniLM-L6-v2` embeddings, gated by a cosine similarity threshold of ≤ 0.55 so a weak match doesn't get injected as if it were relevant context. This is the layer I validated most carefully: token efficiency went from 0.04 on a cache miss to 0.66 on a cache hit (a 16.5x improvement), and retries on repeat exceptions dropped from ~1.25 cycles to 1.0 (historical v1 suite results; see [Benchmarking](#benchmarking)). Those numbers came from the v1 setup, where the memory already held fixes for the same benchmarks; the first v3 run, with a fresh memory per run, did not show a measurable benefit, so the memory's effect is an open question rather than a result.

**Async API gateway.** I originally ran this as a blocking CLI script — one debugging session at a time, no way to exercise concurrent load. I rebuilt the entry point as a FastAPI + Uvicorn service: each submission gets its own filesystem workspace, gets queued via `BackgroundTasks`, and the client gets back an immediate `202 Accepted` tracking token instead of blocking on the full debug loop.

**Telemetry.** Early on I was eyeballing print statements to judge whether a run was making progress, which made it impossible to compare runs systematically or spot which exception types were expensive. `agent/telemetry.py` now tracks per-job latency, code mutation magnitude (sequence similarity between the input and patched code, via `difflib.SequenceMatcher`), and the token efficiency score described above — this is what the evaluation suite aggregates into `evaluation_report.md`.

**Fine-tuning pipeline.** Once enough successful trajectories were logged, I built `train/build_dataset.py` to convert them into chat-format (`messages`) JSONL, and `train/fine_tune.py` to run LoRA fine-tuning on `Qwen2.5-Coder-1.5B` (targeting `q_proj`/`v_proj`/`k_proj`/`o_proj`, with bf16/fp16 precision and gradient checkpointing) so it stays runnable on a single consumer GPU.

---

## Telemetry & Metrics

The tracer layer (`agent/telemetry.py`) records execution graphs per job.

**Code Mutation Magnitude** — Measures how structurally different the patched code is from the initial broken snapshot:

```
ΔCode Similarity = 1.0 - SequenceMatcher(initial_code, patched_code).ratio()
```

**Token Counts** — For each LLM call, the agent records the prompt and completion token counts reported by Ollama (`prompt_eval_count`, `eval_count`). Per job, the tracer reports `prompt_tokens`, `completion_tokens`, `total_tokens`, `llm_calls` and `token_count_source` (`ollama`, `estimated`, `mixed` or `none`). Where Ollama does not report a count, that field falls back to the character heuristic below. Ollama's prompt count covers the tokens it actually evaluated, so prompt-prefix caching can make it lower than the full prompt length.

**Token Expenditure Estimate** — Character-to-token heuristic, used for the legacy score and as the fallback above:

```
Estimated Tokens = len(string) / 4
```

**Legacy Efficiency Score** (`efficiency_score`, reported in earlier versions as the "Token Expenditure Efficiency Score") — unchanged formula, kept so new runs stay comparable with earlier ones. It measures how much the code changed per estimated token, not how many tokens were saved:

```
Efficiency Score = (ΔCode Similarity / Estimated Tokens) × 1000
```

**Code Change per 1k Tokens** (`code_change_per_1k_tokens`) — the same ratio computed with the recorded token counts:

```
Code Change per 1k Tokens = (ΔCode Similarity / total_tokens) × 1000
```

---

## Benchmarking

`evaluate.py` copies each benchmark program into a scratch directory, runs the agent on the programs one at a time (in filename order), aggregates telemetry, and compiles reports with visualization scatter plots. Each evaluation run uses a new, empty vector memory under `data/evaluation_memory/`, separate from the `data/chroma_db/` store used by the CLI and API, so fixes stored by earlier runs cannot carry over. The suite stops with an error if `data/benchmarks/` is empty.

### Benchmark suites

| Suite | Where | Success criterion |
| ----- | ----- | ----------------- |
| **v1** (historical) | commit `1d13c25` | process exit code 0 |
| **v2** (retired) | 18 hand-written programs, kept as validator test fixtures in `tests/fixtures/v2/` | hidden correctness validation |
| **v3** (current) | `data/benchmarks/` (`SUITE_VERSION`): 40 tasks from HumanEvalFix | hidden correctness validation |

Results from different suites are never combined. v1 and v2 results are historical.

**v3** is a fixed, reproducible sample of [HumanEvalFix](https://huggingface.co/datasets/bigcode/humanevalpack) (HumanEvalPack, MIT licence; Muennighoff et al., *OctoPack*, 2023): 20 Python and 20 C++ tasks drawn with seed `20261205` from dataset revision `9a41762f`, among tasks that have a visible example test (C++: and need no Boost). `tools/import_humanevalfix.py` regenerates the files, the manifest and the reference fixtures from the two pinned dataset files; the manifest records the dataset revision, file hashes and selected task ids.

Each benchmark file contains the task's docstring, the **buggy** function and the dataset's visible example test, which is what the agent runs and sees fail (for two C++ tasks, `is_bored` and `is_equal_to_sum_even`, the example test does not catch the bug: the program exits 0 and only hidden validation fails it). A fix counts only if it passes the dataset's **full** test set, converted into hidden cases in `data/validation/v3/manifest.json`:

- **Python:** the patched function is called on each hidden input in an isolated child process and its return value is compared on the host with Python `==` semantics (or `abs(actual - expected) < tolerance` where the dataset's assert uses one).
- **C++:** a generated harness includes the candidate (its own `main` renamed), calls the function on each hidden input under AddressSanitizer/UBSan and prints the results; the host compares them with the expected values.

On failure the agent sees only a generic message with a category (`BEHAVIOUR_MISMATCH`, `MEMORY_ERROR`, `MISSING_ENTRY_POINT`, `VALIDATION_TIMEOUT`) and keeps debugging. Expected values never enter the sandbox: each validation run mounts a fresh temporary folder holding only a copy of the candidate, the inputs are passed to the harness, and all comparisons happen on the host.

**Caveat:** HumanEval is widely used and very likely part of the model's training data, so v3 scores may be optimistic compared with unseen code.

Each run writes `results/<suite>/<timestamp>_<commit>/` with the report (validated convergence, plus runner regression checks and excluded outcomes for suites that have them, such as v2), `run_info.json` (suite and manifest hashes, commit, counts) and the raw telemetry.

### Results: suite v3 (commit `935affb`, run of 2026-12-05)

One run on WSL2 + Docker with `qwen2.5-coder:7b` (Q4_K_M) via Ollama, temperature 0, up to 5 repair attempts per task, fresh vector memory. A task counts as fixed only if the patched program passes the task's full hidden test set.

| | Fixed (hidden tests pass) | Reached exit code 0 |
| --- | --- | --- |
| Python | 17/20 (85%) | 17/20 |
| C++ | 13/20 (65%) | 14/20 |
| **Total** | **30/40 (75.0%)** | 31/40 (77.5%) |

- 29 of the 30 fixes came from the first patch (`filter_by_prefix` took two); average 2.02 repair cycles and 2,194 tokens per task (prompt + completion, as reported by Ollama).
- 9 tasks never passed their visible example test within 5 attempts (Python: `odd_count`, `maximum`, `cycpattern_check`; C++: `prime_fib`, `is_multiply_prime`, `is_happy`, `get_row`, `f`, `fix_spaces`).
- `is_bored` (C++) reached exit code 0 on every attempt but never passed hidden validation. `is_equal_to_sum_even`, whose visible example misses the bug, was fixed from the generic validation feedback alone.
- **Not comparable** with published HumanEvalFix scores (usually a single attempt without execution feedback) or with the v1/v2 numbers. HumanEval is likely in the model's training data, so results on unseen code may be lower. This run did not show a benefit from the vector memory (cache hits averaged 2.09 cycles vs 1.67 for misses, on different tasks); the cache-hit/miss split in the report is descriptive only.

### Historical Sample Report (suite v1, commit `1d13c25`, success = exit code 0)

These numbers were produced by the v1 suite and the earlier evaluation code (shared persistent memory, estimated tokens, no correctness check). They are not comparable with v2 or v3 results.

**High-Level Performance** *(n = 18 test scripts)*

| Metric                          | Value       |
| ------------------------------- | ----------- |
| Overall System Convergence Rate | 88.89%      |
| Average Python Latency          | 3705.14 ms  |
| Average C++ Latency             | 62187.46 ms |

**RAG Cache Impact**

| Metric                             | Cache Hits  | Cache Misses |
| ----------------------------------- | ----------- | ------------ |
| Average Retry Loop Allocation      | 1.00 cycles | 1.25 cycles  |
| Token Expenditure Efficiency Score | 0.66        | 0.04         |

---

## Supported Exception Profiles

| Category             | Examples                                                                         |
| --------------------- | ---------------------------------------------------------------------------------- |
| Syntax Breaks        | Missing definitions, trailing block errors, invalid syntax boundaries            |
| Name Crashes         | Reference faults, uninitialized variables (`NameError`)                          |
| Type Inconsistencies | Multi-type concatenations, illegal primitive conversions (`TypeError`)           |
| Boundary Exceptions  | Out-of-bounds iterable operations, key mapping misses (`IndexError`, `KeyError`) |
| Logic Errors         | Wrong output caught by a failing assertion (most of suite v3: wrong operators, values or variables, missing or extra logic) |
| Memory Errors (C++)  | Out-of-bounds reads/writes caught by AddressSanitizer/UBSan                      |
| Non-termination      | Infinite loops and runaway recursion, stopped by the sandbox timeout             |

---

## Scope & Limitations

This is a research-focused MLOps artifact for studying agentic optimization behavior under strict constraints. It does not target:

- Multi-file architectural defects
- Complex distributed deadlocks
- Logic bugs with no failing check: the agent needs an observable failure (an error, a failing assertion or a timeout). Where a program runs cleanly but is wrong, only hidden validation can catch it, and the agent then gets only a generic failure category (in v3 this worked for `is_equal_to_sum_even` but not for `is_bored`).

---

## Repository Structure

```
agentic-debugger/
├── agent/
│   ├── agent.py            # FSM loop orchestrator (telemetry & memory hooks)
│   ├── states.py           # Event-driven state machine transition gates
│   ├── memory.py           # ChromaDB cosine vector space memory
│   ├── telemetry.py        # High-precision tracer & code delta calculation
│   ├── llm_agent.py        # Stateless Ollama client completion API wrapper
│   ├── validation.py       # Hidden correctness validation (host-side comparison)
│   └── evaluate.py         # Empirical benchmarking framework
├── core/
│   ├── sandbox/
│   │   ├── Dockerfile      # Secure non-root Linux container configuration
│   │   └── docker_engine.py# Docker SDK fault-tolerant sandbox mounter
│   ├── runners/            # Decoupled language runners (python_runner.py / cpp_runner.py)
│   └── patcher.py          # Regex fenced markdown parsing & file overwriter
├── train/
│   ├── build_dataset.py    # Trajectory filtering & chat-format JSONL compiler
│   └── fine_tune.py        # PEFT LoRA Hugging Face training harness
├── tools/
│   └── import_humanevalfix.py # Rebuilds benchmark suite v3 from the pinned dataset
├── tests/                  # pytest suite (no Docker or Ollama required)
├── data/
│   ├── benchmarks/         # Benchmark suite v3 (40 HumanEvalFix tasks + SUITE_VERSION)
│   ├── validation/v3/      # Hidden correctness specs (never mounted into a sandbox)
│   ├── evaluation_scratch/ # Isolated runtime temporary directories (generated)
│   ├── evaluation_memory/  # Fresh vector memory per evaluation run (generated)
│   ├── telemetry/          # Serialized JSON trajectory logs (generated)
│   ├── chroma_db/          # Persistent vector storage for CLI/API (generated)
│   └── tuning_dataset.jsonl# Instruction fine-tuning dataset (generated)
├── models/
│   └── patched_qwen_lora/  # LoRA checkpoints & weights (generated)
├── results/<suite>/        # Per-run reports, run_info.json and telemetry (generated)
├── requirements.txt
├── requirements-dev.txt    # Adds pytest and httpx for the test suite
└── app.py                  # Async FastAPI web gateway
```

---

## Dependencies

- **Python 3.11+**
- **Docker Desktop** — containers won't spin up without it
- **Ollama** — runs `qwen2.5-coder:7b` locally ([ollama.com](https://ollama.com))
- **Hugging Face** — `Qwen/Qwen2.5-Coder-1.5B` downloads automatically via `transformers` on first fine-tuning run

---

## Getting Started

### 1. Setup

Clone the repo, create a virtual environment, and install:

```
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Pull the inference model:

```
ollama pull qwen2.5-coder:7b
```

Build the sandbox image the Docker runner expects (`agentic-sandbox:latest`):

```
docker build -t agentic-sandbox:latest core/sandbox
```

### 2. Benchmarks

The 40 benchmark programs of suite v3 are included in `data/benchmarks/`, and their hidden specifications in `data/validation/v3/`. The evaluation suite stops with an error if the folder is empty, if `SUITE_VERSION` is missing, or if the files and the manifest disagree. To regenerate them, download the two pinned parquet files named in `tools/import_humanevalfix.py`, install the dev requirements and run `python tools/import_humanevalfix.py PYTHON_PARQUET CPP_PARQUET`.

### 3. Run the Evaluation Suite

Runs the FSM across all 40 benchmarks in Docker, each with hidden validation, collects metrics, and writes the charts:

```
python -m agent.evaluate
```

Outputs: `results/v3/<timestamp>_<commit>/` containing `evaluation_report.md`, `run_info.json`, `analytics_chart.png` and the run's telemetry. The latest report and chart are also copied to the repository root.

### 4. Start the Web Gateway

```
uvicorn app:app --reload --port 8000
```

Swagger UI at `http://127.0.0.1:8000/docs`.

### 5. Fine-Tuning

```
# Build the dataset from telemetry logs
python -m train.build_dataset

# Run LoRA fine-tuning
python -m train.fine_tune
```

### 6. Run the Tests

The test suite stubs out Docker, Ollama and the embedding model, so it runs without those services. Validation and runner tests use a local executor instead of Docker; the C++ validation tests need `g++` with AddressSanitizer support and are skipped without it:

```
pip install -r requirements-dev.txt
python -m pytest
```
