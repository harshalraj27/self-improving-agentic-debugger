from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional

from core.runners.base import ExecutionResult

SYSTEM_PROMPT: str = (
    "You are an autonomous code debugger. Given a source file and execution "
    "failure details, produce the complete corrected source in exactly one "
    "markdown fenced code block tagged python or cpp. Output only that block."
)

# Execution output sent to the model is bounded; the source file and memory
# patches never are. A stream longer than OUTPUT_CHAR_LIMIT keeps its first and
# last OUTPUT_KEEP_CHARS characters, with an explicit marker in between saying
# exactly how much was left out. The limit sits a little above 2 * keep so a
# stream just over 4,000 characters is not cut by a handful of characters.
# Counts are Python characters (Unicode code points), not bytes or tokens.
OUTPUT_KEEP_CHARS: int = 2_000
OUTPUT_CHAR_LIMIT: int = 5_000


@dataclass(frozen=True)
class BoundedOutput:
    """How one stream was represented in the prompt (counts for telemetry)."""

    text: str
    full_chars: int
    retained_chars: int
    omitted_chars: int
    omitted_line_breaks: int
    truncated: bool

    def stats(self) -> dict[str, Any]:
        data = asdict(self)
        del data["text"]
        return data


def omission_marker(omitted_chars: int, omitted_line_breaks: int, full_chars: int,
                    keep: int = OUTPUT_KEEP_CHARS) -> str:
    return (
        f"[agentic-debugger: {omitted_chars:,} characters ({omitted_line_breaks:,} line breaks) "
        f"omitted from the middle of this {full_chars:,}-character output; "
        f"showing the first and last {keep:,} characters]"
    )


def bound_output(text: str, keep: int = OUTPUT_KEEP_CHARS, limit: int = OUTPUT_CHAR_LIMIT) -> BoundedOutput:
    """Return the representation of `text` to put in a prompt.

    Short text is returned unchanged. Longer text becomes
    head + "\\n" + marker + "\\n" + tail, where head and tail are the first and
    last `keep` characters. The input string is never modified; callers keep
    the original for everything else (validation, runner results).
    """
    if limit < 2 * keep:
        raise ValueError("limit must be at least 2 * keep")
    full = len(text)
    if full <= limit:
        return BoundedOutput(text, full, full, 0, 0, False)

    head, tail = text[:keep], text[-keep:]
    omitted = full - 2 * keep
    line_breaks = text.count("\n", keep, full - keep)
    marker = omission_marker(omitted, line_breaks, full, keep)
    return BoundedOutput(f"{head}\n{marker}\n{tail}", full, 2 * keep, omitted, line_breaks, True)


def generate_user_prompt_with_stats(
    source_code: str,
    result: ExecutionResult,
    past_fix: Optional[dict[str, str]] = None,
) -> tuple[str, dict[str, dict[str, Any]]]:
    """Build the user prompt. Returns (prompt, bounding stats per stream).

    stdout, stderr and a retrieved memory error trace go through bound_output;
    the source code and the memory's successful patch are included in full.
    """
    stats: dict[str, dict[str, Any]] = {}
    sections: list[str] = [
        "Source file:",
        source_code,
        "",
        f"Stage: {result.stage}",
        f"Exit code: {result.exit_code}",
        f"Runtime (ms): {result.runtime_ms}",
    ]
    if result.stdout:
        bounded = bound_output(result.stdout)
        stats["stdout"] = bounded.stats()
        sections.extend(["", "stdout:", bounded.text])
    if result.stderr:
        bounded = bound_output(result.stderr)
        stats["stderr"] = bounded.stats()
        sections.extend(["", "stderr:", bounded.text])
    if result.error:
        sections.extend(["", f"Error: {result.error}"])
    if result.line_number is not None:
        sections.extend(["", f"Line: {result.line_number}"])
    if past_fix:
        bounded = bound_output(past_fix.get("error_trace", ""))
        stats["memory_error_trace"] = bounded.stats()
        sections.extend(
            [
                "",
                "Similar past failure:",
                bounded.text,
                "",
                "Successful patch from memory:",
                past_fix.get("successful_patch", ""),
            ]
        )
    sections.extend(
        [
            "",
            "Return the full fixed file in a single ```python or ```cpp code block.",
        ]
    )
    return "\n".join(sections), stats


def generate_user_prompt(
    source_code: str,
    result: ExecutionResult,
    past_fix: Optional[dict[str, str]] = None,
) -> str:
    return generate_user_prompt_with_stats(source_code, result, past_fix)[0]
