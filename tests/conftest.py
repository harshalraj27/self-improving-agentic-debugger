"""Shared test setup.

The suite does not need Docker, an Ollama daemon, or the embedding model:
- Docker is only contacted when a runner is created, and tests replace runners.
- The Ollama client is created at import time but only connects on .chat(),
  which tests replace.
- SentenceTransformer is replaced with a small deterministic embedder.

If sentence-transformers itself is not installed (it pulls in torch), a minimal
stand-in module is registered so agent.memory can be imported. Tests never use
the real model either way.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import pytest

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

if importlib.util.find_spec("sentence_transformers") is None:
    _stub = types.ModuleType("sentence_transformers")

    class _UnavailableSentenceTransformer:  # pragma: no cover - replaced in tests
        def __init__(self, *args, **kwargs):
            raise RuntimeError("sentence-transformers is not installed in this test environment")

    _stub.SentenceTransformer = _UnavailableSentenceTransformer
    sys.modules["sentence_transformers"] = _stub


class FakeEmbedder:
    """Deterministic 8-dimensional embedding: identical text -> identical vector."""

    def __init__(self, *args, **kwargs):
        pass

    def encode(self, text, convert_to_numpy=True):
        import numpy as np

        digest = hashlib.sha256(text.encode("utf-8")).digest()
        vector = np.frombuffer(digest[:8], dtype=np.uint8).astype(np.float32) + 1.0
        return vector / np.linalg.norm(vector)


@pytest.fixture
def fake_embedder(monkeypatch):
    import agent.memory as memory_module

    monkeypatch.setattr(memory_module, "SentenceTransformer", FakeEmbedder)
    return FakeEmbedder


def local_executor(host_file_path, command, timeout):
    """Local stand-in for DockerSandboxWrapper.run_in_container.

    Same contract: the directory containing host_file_path is the working
    directory and appears as /app; returns (exit_code, stdout, stderr, ms);
    a timeout returns exit code 124. Only a minimal environment is passed.
    This is NOT a sandbox; it exists so validation and runner logic can be
    tested without Docker. Python commands run with this test run's own
    interpreter. Shell/C++ commands need a POSIX host (see the `sandbox` marker).
    """
    mount = Path(host_file_path).resolve().parent
    cmd = map_command(command, mount)
    start = time.perf_counter()
    # On POSIX, use a new process group so a timeout also kills grandchildren
    # (e.g. the binary that `sh -c "g++ ... && ./a.out"` starts). Docker does
    # this by killing the container; without it, infinite loops keep running.
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=str(mount),
                            env=_minimal_env(), start_new_session=(os.name == "posix"))
    try:
        out, err = proc.communicate(timeout=timeout)
        return proc.returncode, out, err, (time.perf_counter() - start) * 1000.0
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            proc.kill()
        out, _ = proc.communicate()
        return 124, out or "", f"Execution exceeded timeout of {timeout}s", (time.perf_counter() - start) * 1000.0


def _minimal_env():
    env = {"PATH": os.environ.get("PATH", "")}
    if os.name == "nt":  # Windows processes (incl. Python) need these to start reliably
        for key in ("SYSTEMROOT", "SystemRoot", "TEMP", "TMP"):
            if key in os.environ:
                env[key] = os.environ[key]
    return env


def map_command(command, mount):
    """Translate a sandbox command for local execution.

    /app paths become real paths under `mount`. The Python checker's JSON input
    is parsed and rewritten (never string-replaced), so Windows paths with
    backslashes stay valid JSON. `python3` becomes this test run's interpreter.
    """
    mount = Path(mount)

    def path_for(container_path):
        return str(mount / container_path[len("/app/"):])

    if len(command) >= 5 and command[:3] == ["python3", "-I", "-c"]:
        payload = json.loads(command[4])
        if str(payload.get("module", "")).startswith("/app/"):
            payload["module"] = path_for(payload["module"])
        return [sys.executable, "-I", "-c", command[3], json.dumps(payload)] + list(command[5:])

    if command and command[0] == "/bin/sh":
        # POSIX-only (sandbox marker): /app/... paths embedded in the shell
        # string are replaced with quoted real paths.
        return [re.sub(r"/app/(\S+)", lambda m: shlex.quote(path_for(m.group(0))), part) for part in command]

    mapped = [path_for(part) if part.startswith("/app/") else part for part in command]
    if mapped and mapped[0] == "python3":
        mapped[0] = sys.executable
    return mapped


# --- sandbox-emulating tests ------------------------------------------------
# Some tests run the Linux sandbox's own commands (/bin/sh, /tmp, g++ with
# AddressSanitizer/UBSan) directly on the host. They are meaningful only on a
# POSIX host with a sanitizer-capable g++ (Linux, WSL). Elsewhere they are
# skipped with a visible reason; with AGENTDBG_REQUIRE_SANDBOX_TESTS=1 they
# fail instead, so they cannot silently disappear on Linux/WSL/CI.

REQUIRE_SANDBOX_ENV = "AGENTDBG_REQUIRE_SANDBOX_TESTS"
DISABLE_SANDBOX_ENV = "AGENTDBG_DISABLE_SANDBOX_EMULATION"  # to preview the Windows skip list


@functools.lru_cache(maxsize=1)
def sandbox_emulation_status():
    """(available, reason) for running the sandbox's commands on this host."""
    if os.environ.get(DISABLE_SANDBOX_ENV) == "1":
        return False, f"disabled by {DISABLE_SANDBOX_ENV}=1"
    if os.name != "posix" or not Path("/bin/sh").exists():
        return False, f"needs a POSIX host with /bin/sh (this is {sys.platform}); run in WSL/Linux"
    if shutil.which("g++") is None:
        return False, "g++ not found; install g++ (e.g. apt install g++)"
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "probe.cpp"
        src.write_text("int main() { int a[2] = {0, 1}; return a[0]; }\n", encoding="utf-8")
        try:
            build = subprocess.run(["g++", "-fsanitize=address,undefined", str(src), "-o", str(Path(tmp) / "probe")],
                                   capture_output=True, text=True, timeout=120)
            if build.returncode != 0:
                return False, "g++ cannot build with -fsanitize=address,undefined: " + " ".join(build.stderr.split())[-200:]
            run = subprocess.run([str(Path(tmp) / "probe")], capture_output=True, text=True, timeout=60,
                                 env={**_minimal_env(), "ASAN_OPTIONS": "detect_leaks=0"})
            if run.returncode != 0:
                return False, "sanitizer runtime does not work here: " + " ".join(run.stderr.split())[-200:]
        except (OSError, subprocess.SubprocessError) as exc:
            return False, f"sanitizer probe failed: {type(exc).__name__}: {exc}"
    return True, "available"


def sandbox_tests_required():
    return os.environ.get(REQUIRE_SANDBOX_ENV) == "1"


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "sandbox: runs the Linux sandbox's commands (/bin/sh, g++ with sanitizers) on the host; "
        f"skipped where unavailable, required with {REQUIRE_SANDBOX_ENV}=1",
    )


def pytest_report_header(config):
    available, reason = sandbox_emulation_status()
    mode = "required" if sandbox_tests_required() else "skipped if unavailable"
    return f"sandbox-emulating tests: {'available' if available else 'UNAVAILABLE - ' + reason} ({mode})"


_SKIPPED_SANDBOX_TESTS = []


def pytest_runtest_logreport(report):
    if report.skipped and "sandbox test:" in str(report.longrepr):
        _SKIPPED_SANDBOX_TESTS.append(report.nodeid)


def pytest_terminal_summary(terminalreporter):
    if not _SKIPPED_SANDBOX_TESTS:
        return
    _, reason = sandbox_emulation_status()
    terminalreporter.section(f"sandbox tests skipped on this host ({len(_SKIPPED_SANDBOX_TESTS)})")
    terminalreporter.write_line(f"reason: {reason}")
    terminalreporter.write_line(f"run them on Linux/WSL with {REQUIRE_SANDBOX_ENV}=1")
    for nodeid in _SKIPPED_SANDBOX_TESTS:
        terminalreporter.write_line(f"  SKIPPED {nodeid}")


def pytest_runtest_setup(item):
    if item.get_closest_marker("sandbox") is None:
        return
    available, reason = sandbox_emulation_status()
    if available:
        return
    message = f"sandbox test: {reason}"
    if sandbox_tests_required():
        pytest.fail(f"{message} ({REQUIRE_SANDBOX_ENV}=1)", pytrace=False)
    pytest.skip(message)


@pytest.fixture
def local_sandbox(monkeypatch):
    """Route DockerSandboxWrapper (used by runners) to the local executor."""
    from core.sandbox import docker_engine

    monkeypatch.setattr(docker_engine.DockerSandboxWrapper, "__init__", lambda self: None)
    monkeypatch.setattr(
        docker_engine.DockerSandboxWrapper,
        "run_in_container",
        lambda self, host_file_path, command, timeout=5: local_executor(host_file_path, command, timeout),
    )
    return local_executor
