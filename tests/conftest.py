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
import sys
import types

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
