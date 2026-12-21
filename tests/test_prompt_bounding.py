"""Execution output in the LLM prompt is bounded (regression for the
timeout_03 / timeout_02 prompt-size failures of the first v2 evaluation).

Measured in that run: unfixed timeout_03.cpp produced 121,274,232 characters
of stdout through the Docker runner, and the 121,274,970-character prompt made
Ollama fail with "tokenize error (status code: 500)". timeout_02.py's
alternating RecursionError traceback (~3,000 lines) was silently cut to the
server's 2k context on every call.
"""

from __future__ import annotations

import dataclasses

import pytest

from agent.llm_agent import MAX_PROMPT_CHARS
from agent.prompts import (
    OUTPUT_CHAR_LIMIT,
    OUTPUT_KEEP_CHARS,
    SYSTEM_PROMPT,
    bound_output,
    generate_user_prompt,
    generate_user_prompt_with_stats,
    omission_marker,
)
from core.runners.base import ExecutionResult

SOURCE = "#include <iostream>\nint main() {\n    // ünïcödé comment\n    return 0;\n}\n"
LINE = "Processing packet ID: 1\n"
LINES = 5_053_093
TIMEOUT_03_STDOUT_CHARS = 121_274_232  # measured through the real runner


def _result(stdout="", stderr="", stage="timeout", exit_code=124):
    return ExecutionResult(success=False, stage=stage, stdout=stdout, stderr=stderr,
                           runtime_ms=5000.0, exit_code=exit_code, error="TimeoutError")


@pytest.fixture(scope="module")
def huge_stdout():
    text = LINE * LINES
    assert len(text) == TIMEOUT_03_STDOUT_CHARS
    return text


def _alternating_traceback(frames=1_500):
    body = "".join(
        f'  File "/app/timeout_02.py", line {7 if i % 2 else 9}, in infinite_traversal\n'
        f"    return infinite_traversal({i % 2})\n"
        for i in range(frames)
    )
    return "Traceback (most recent call last):\n" + body + "RecursionError: maximum recursion depth exceeded\n"


# --- bound_output -------------------------------------------------------------

def test_timeout_03_sized_stdout_keeps_exact_head_and_tail(huge_stdout):
    bounded = bound_output(huge_stdout)
    head = bounded.text.split("\n[agentic-debugger:", 1)[0]
    assert bounded.text.startswith(huge_stdout[:OUTPUT_KEEP_CHARS] + "\n[agentic-debugger: ")
    assert bounded.text.endswith("]\n" + huge_stdout[-OUTPUT_KEEP_CHARS:])
    assert head == huge_stdout[:OUTPUT_KEEP_CHARS]

    omitted = TIMEOUT_03_STDOUT_CHARS - 2 * OUTPUT_KEEP_CHARS
    assert (bounded.full_chars, bounded.retained_chars, bounded.omitted_chars, bounded.truncated) == (
        TIMEOUT_03_STDOUT_CHARS, 2 * OUTPUT_KEEP_CHARS, omitted, True)
    expected_breaks = huge_stdout.count("\n", OUTPUT_KEEP_CHARS, TIMEOUT_03_STDOUT_CHARS - OUTPUT_KEEP_CHARS)
    assert bounded.omitted_line_breaks == expected_breaks
    assert omission_marker(omitted, expected_breaks, TIMEOUT_03_STDOUT_CHARS) in bounded.text
    assert "121,270,232 characters (5,052,926 line breaks) omitted" in bounded.text
    assert len(bounded.text) < OUTPUT_CHAR_LIMIT


@pytest.mark.parametrize("length", [0, 1, OUTPUT_KEEP_CHARS * 2, OUTPUT_CHAR_LIMIT])
def test_short_output_is_unchanged(length):
    text = ("abc\n" * length)[:length]
    bounded = bound_output(text)
    assert bounded.text is text
    assert (bounded.full_chars, bounded.retained_chars, bounded.omitted_chars, bounded.truncated) == (
        length, length, 0, False)


def test_one_character_over_the_limit_is_bounded():
    text = "x" * (OUTPUT_CHAR_LIMIT + 1)
    bounded = bound_output(text)
    assert bounded.truncated and bounded.omitted_chars == OUTPUT_CHAR_LIMIT + 1 - 2 * OUTPUT_KEEP_CHARS


def test_unicode_is_counted_in_characters_and_stays_valid():
    # Multi-byte characters right at both cut points.
    text = "é" * OUTPUT_KEEP_CHARS + "😀" * 3_000 + "中" * OUTPUT_KEEP_CHARS
    bounded = bound_output(text)
    assert bounded.text.startswith("é" * OUTPUT_KEEP_CHARS + "\n[")
    assert bounded.text.endswith("]\n" + "中" * OUTPUT_KEEP_CHARS)
    assert bounded.omitted_chars == 3_000
    assert "😀" not in bounded.text
    bounded.text.encode("utf-8")  # no split surrogates or invalid sequences


def test_input_string_is_not_modified(huge_stdout):
    before = (len(huge_stdout), hash(huge_stdout))
    bound_output(huge_stdout)
    assert (len(huge_stdout), hash(huge_stdout)) == before


# --- generate_user_prompt -----------------------------------------------------

def test_timeout_03_prompt_is_bounded_and_fits_the_budget(huge_stdout):
    result = _result(stdout=huge_stdout, stderr="Execution exceeded timeout of 5s")
    prompt, stats = generate_user_prompt_with_stats(SOURCE, result)

    assert len(SYSTEM_PROMPT) + len(prompt) <= MAX_PROMPT_CHARS
    assert SOURCE in prompt
    assert stats["stdout"]["omitted_chars"] == TIMEOUT_03_STDOUT_CHARS - 2 * OUTPUT_KEEP_CHARS
    assert stats["stdout"]["full_chars"] == TIMEOUT_03_STDOUT_CHARS
    assert stats["stderr"] == {"full_chars": 32, "retained_chars": 32, "omitted_chars": 0,
                               "omitted_line_breaks": 0, "truncated": False}
    assert "Execution exceeded timeout of 5s" in prompt
    # The runner result keeps the full output (validation and telemetry use it).
    assert len(result.stdout) == TIMEOUT_03_STDOUT_CHARS


def test_alternating_recursion_traceback_keeps_its_end():
    trace = _alternating_traceback()
    assert len(trace) > OUTPUT_CHAR_LIMIT
    prompt, stats = generate_user_prompt_with_stats(SOURCE, _result(stderr=trace, stage="Execution", exit_code=1))
    assert stats["stderr"]["truncated"] is True
    assert prompt.rstrip().count("RecursionError: maximum recursion depth exceeded") == 1
    assert trace[-OUTPUT_KEEP_CHARS:] in prompt
    assert len(SYSTEM_PROMPT) + len(prompt) <= MAX_PROMPT_CHARS


def test_short_outputs_produce_the_same_prompt_as_before():
    result = _result(stdout="partial\n", stderr="boom\n", stage="Execution", exit_code=1)
    prompt, stats = generate_user_prompt_with_stats(SOURCE, result)
    assert prompt == "\n".join([
        "Source file:", SOURCE, "", "Stage: Execution", "Exit code: 1", "Runtime (ms): 5000.0",
        "", "stdout:", "partial\n", "", "stderr:", "boom\n", "", "Error: TimeoutError",
        "", "Return the full fixed file in a single ```python or ```cpp code block.",
    ])
    assert not any(s["truncated"] for s in stats.values())
    assert generate_user_prompt(SOURCE, result) == prompt


def test_source_and_memory_patch_are_never_bounded():
    long_source = "x = 1\n" * 2_000           # 12,000 characters, over the output limit
    long_patch = "y = 2\n" * 2_000
    past_fix = {"error_trace": "E" * 50_000, "successful_patch": long_patch}
    prompt, stats = generate_user_prompt_with_stats(long_source, _result(stderr="err"), past_fix=past_fix)
    assert long_source in prompt
    assert long_patch in prompt
    assert stats["memory_error_trace"]["truncated"] is True
    assert stats["memory_error_trace"]["omitted_chars"] == 50_000 - 2 * OUTPUT_KEEP_CHARS
    assert "E" * (OUTPUT_KEEP_CHARS + 1) not in prompt
    assert past_fix["error_trace"] == "E" * 50_000


def test_result_object_is_unchanged():
    result = _result(stdout="o" * 20_000, stderr="e" * 20_000)
    snapshot = dataclasses.asdict(result)
    generate_user_prompt_with_stats(SOURCE, result)
    assert dataclasses.asdict(result) == snapshot
