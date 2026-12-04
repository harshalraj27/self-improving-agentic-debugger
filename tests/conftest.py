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

import hashlib
import importlib.util
import os
import shutil
import signal
import subprocess
import sys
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


HAS_GPP = shutil.which("g++") is not None
requires_gpp = pytest.mark.skipif(not HAS_GPP, reason="g++ not available")


def local_executor(host_file_path, command, timeout):
    """Local stand-in for DockerSandboxWrapper.run_in_container.

    Same contract: the directory containing host_file_path is the working
    directory and appears as /app; returns (exit_code, stdout, stderr, ms);
    a timeout returns exit code 124. Only PATH is passed to the process.
    This is NOT a sandbox; it exists so validation and runner logic can be
    tested without Docker.
    """
    mount = str(Path(host_file_path).resolve().parent)
    cmd = [_map_app(part, mount, command) for part in command]
    start = time.perf_counter()
    # Own process group, so a timeout also kills grandchildren (e.g. the binary
    # that `sh -c "g++ ... && ./a.out"` starts). Docker does this by killing
    # the container; without it, infinite-loop benchmarks would keep running.
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=mount,
                            env={"PATH": os.environ.get("PATH", "")}, start_new_session=True)
    try:
        out, err = proc.communicate(timeout=timeout)
        return proc.returncode, out, err, (time.perf_counter() - start) * 1000.0
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out, _ = proc.communicate()
        return 124, out or "", f"Execution exceeded timeout of {timeout}s", (time.perf_counter() - start) * 1000.0


def _map_app(part, mount, command):
    # The Python driver source is passed verbatim; only paths are remapped.
    if len(command) >= 4 and command[:3] == ["python3", "-I", "-c"] and part is command[3]:
        return part
    return part.replace("/app", mount)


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
