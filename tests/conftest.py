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


def unprivileged_prefix():
    """Command prefix that runs as the unprivileged user `nobody`, like the
    sandbox image's non-root user. [] when not root; None when root but
    setpriv is unavailable (the validator's checker refuses to run as root)."""
    if os.name != "posix" or os.geteuid() != 0:
        return []
    setpriv = shutil.which("setpriv")
    if setpriv is None:
        return None
    return [setpriv, "--reuid=65534", "--regid=65534", "--clear-groups", "--inh-caps=-all", "--bounding-set=-all"]


def local_run(host_file_path, command, timeout, *, unprivileged=True):
    """Local stand-in for DockerSandboxWrapper.run (returns a SandboxRun).

    Same contract: the command sees /app; a timeout is reported as
    timed_out=True (exit_code -1). Only a minimal environment is passed. This
    is NOT a sandbox; it exists so validation and runner logic can be tested
    without Docker. `python3` resolves to this test run's interpreter.

    Validator runs (unprivileged=True, the default):
    - /app is a dedicated staging directory holding only a copy of the file,
      read-only (dir 0555, file 0444), like the sandbox's read-only mount. The
      caller's directory and any sibling files are never touched.
    - When the tests run as root, the command runs as the unprivileged user
      `nobody`, like the sandbox image's non-root user.
    Runner runs (unprivileged=False) keep using the file's own directory.
    Every run gets a private TMPDIR (so the harness's mktemp files and
    directories land there), removed afterwards together with the staging copy.
    Shell commands need Linux (see the `posix` and `sandbox` markers).
    """
    from core.sandbox.sandbox_run import SandboxRun

    source = Path(host_file_path).resolve()
    prefix = unprivileged_prefix() if unprivileged else []
    run_tmp = Path(tempfile.mkdtemp(prefix="agentdbg_run_"))
    staging = None
    try:
        mount = source.parent
        if unprivileged:
            staging = Path(tempfile.mkdtemp(prefix="agentdbg_mount_"))
            shutil.copyfile(source, staging / source.name)
            (staging / source.name).chmod(0o444)
            staging.chmod(0o555)
            mount = staging
        if prefix:
            run_tmp.chmod(0o777)   # the unprivileged user creates its temp files here
        cmd = (prefix or []) + map_command(command, mount)
        env = _minimal_env()
        env["TMPDIR"] = str(run_tmp)
        start = time.perf_counter()
        # On POSIX, use a new process group so a timeout also kills grandchildren
        # (e.g. the binary that `sh -c "g++ ... && ./a.out"` starts). Docker does
        # this by killing the container; without it, infinite loops keep running.
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=str(mount),
                                env=env, start_new_session=(os.name == "posix"))
        try:
            out, err = proc.communicate(timeout=timeout)
            return SandboxRun(proc.returncode, out, err, (time.perf_counter() - start) * 1000.0)
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                proc.kill()
            out, err = proc.communicate()
            return SandboxRun(-1, out or "", err or "", (time.perf_counter() - start) * 1000.0, timed_out=True)
    finally:
        _remove_tree(staging)
        _remove_tree(run_tmp)


def _remove_tree(path):
    """Remove a run's temporary tree, including read-only entries."""
    if path is None or not path.exists():
        return
    for root, dirs, files in os.walk(path):
        for name in dirs:
            try:
                os.chmod(os.path.join(root, name), 0o700)
            except OSError:
                pass
        for name in files:
            try:
                os.chmod(os.path.join(root, name), 0o600)
            except OSError:
                pass
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass
    shutil.rmtree(path, ignore_errors=True)


def local_executor(host_file_path, command, timeout):
    """Legacy 4-tuple form (DockerSandboxWrapper.run_in_container contract),
    used for the runners: a timeout becomes exit code 124. Runs as the current
    user (runner behaviour is outside the validator's isolation)."""
    result = local_run(host_file_path, command, timeout, unprivileged=False)
    if result.timed_out:
        return 124, result.stdout, result.stderr or f"Execution exceeded timeout of {timeout}s", result.runtime_ms
    return result.exit_code, result.stdout, result.stderr, result.runtime_ms


def _minimal_env():
    # This interpreter's directory first, so `python3` inside harness scripts
    # resolves to the same Python as the test run.
    env = {"PATH": os.pathsep.join([str(Path(sys.executable).parent), os.environ.get("PATH", "")])}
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
        # POSIX-only (posix/sandbox markers). Arguments that are /app paths map
        # to real paths; /app paths embedded in a script string are replaced
        # with quoted real paths.
        return [path_for(part) if part.startswith("/app/")
                else re.sub(r"/app/(\S+)", lambda m: shlex.quote(path_for(m.group(0))), part)
                for part in command]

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
def posix_shell_status():
    """(available, reason) for running /bin/sh harness commands on this host."""
    if os.environ.get(DISABLE_SANDBOX_ENV) == "1":
        return False, f"disabled by {DISABLE_SANDBOX_ENV}=1"
    if not sys.platform.startswith("linux") or not Path("/bin/sh").exists():
        return False, f"needs Linux with /bin/sh for the validation harness (this is {sys.platform}); run in WSL2/Linux"
    if unprivileged_prefix() is None:
        return False, "tests run as root but setpriv is unavailable to run the harness unprivileged"
    return True, "available"


@functools.lru_cache(maxsize=1)
def sandbox_emulation_status():
    """(available, reason) for running the sandbox's commands on this host."""
    if os.environ.get(DISABLE_SANDBOX_ENV) == "1":
        return False, f"disabled by {DISABLE_SANDBOX_ENV}=1"
    available, reason = posix_shell_status()
    if not available:
        return False, reason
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
    config.addinivalue_line(
        "markers",
        "posix: runs the validation harness's /bin/sh commands on the host (no sanitizers needed); "
        f"skipped where unavailable, required with {REQUIRE_SANDBOX_ENV}=1",
    )


def pytest_report_header(config):
    mode = "required" if sandbox_tests_required() else "skipped if unavailable"
    lines = []
    for label, status in (("posix", posix_shell_status), ("sandbox", sandbox_emulation_status)):
        available, reason = status()
        lines.append(f"{label}-marked tests: {'available' if available else 'UNAVAILABLE - ' + reason} ({mode})")
    return lines


_SKIPPED_SANDBOX_TESTS = []


def pytest_runtest_logreport(report):
    if report.skipped and ("sandbox test:" in str(report.longrepr) or "posix test:" in str(report.longrepr)):
        _SKIPPED_SANDBOX_TESTS.append(report.nodeid)


def pytest_terminal_summary(terminalreporter):
    if not _SKIPPED_SANDBOX_TESTS:
        return
    _, reason = sandbox_emulation_status()
    terminalreporter.section(f"posix/sandbox tests skipped on this host ({len(_SKIPPED_SANDBOX_TESTS)})")
    terminalreporter.write_line(f"reason: {reason}")
    terminalreporter.write_line(f"run them on Linux/WSL with {REQUIRE_SANDBOX_ENV}=1")
    for nodeid in _SKIPPED_SANDBOX_TESTS:
        terminalreporter.write_line(f"  SKIPPED {nodeid}")


def pytest_runtest_setup(item):
    if item.get_closest_marker("sandbox") is not None:
        available, reason = sandbox_emulation_status()
        label = "sandbox"
    elif item.get_closest_marker("posix") is not None:
        available, reason = posix_shell_status()
        label = "posix"
    else:
        return
    if available:
        return
    message = f"{label} test: {reason}"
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
    monkeypatch.setattr(
        docker_engine.DockerSandboxWrapper,
        "run",
        lambda self, host_file_path, command, timeout=5: local_run(host_file_path, command, timeout),
    )
    return local_executor


@pytest.fixture
def shared_dir():
    """A temporary directory the unprivileged validation harness can use
    (pytest's own temp directories are private to the current user)."""
    path = Path(tempfile.mkdtemp(prefix="agentdbg_test_"))
    path.chmod(0o777)
    yield path
    shutil.rmtree(path, ignore_errors=True)
