"""Step 4: memory location is configurable, and separate paths do not share fixes."""

from __future__ import annotations

from agent.memory import DEFAULT_MEMORY_PATH, DebuggingMemory

TRACE = "Traceback (most recent call last):\nKeyError: 'permissions'\n"


def test_default_path_is_unchanged_for_cli_and_api():
    assert DEFAULT_MEMORY_PATH == "data/chroma_db"


def test_stored_fix_is_found_in_same_store(tmp_path, fake_embedder):
    memory = DebuggingMemory(storage_path=str(tmp_path / "store"))
    memory.add_experience(TRACE, "python", "fixed source")

    hit = memory.query_memory(TRACE, "python")
    assert hit == {"error_trace": TRACE, "successful_patch": "fixed source"}


def test_separate_paths_do_not_share_fixes(tmp_path, fake_embedder):
    first = DebuggingMemory(storage_path=str(tmp_path / "run_a"))
    first.add_experience(TRACE, "python", "fixed source")

    second = DebuggingMemory(storage_path=str(tmp_path / "run_b"))
    assert second.query_memory(TRACE, "python") is None


def test_language_filter_still_applies(tmp_path, fake_embedder):
    memory = DebuggingMemory(storage_path=str(tmp_path / "store"))
    memory.add_experience(TRACE, "python", "fixed source")
    assert memory.query_memory(TRACE, "cpp") is None
