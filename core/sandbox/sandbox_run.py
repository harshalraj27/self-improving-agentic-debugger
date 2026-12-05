from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class SandboxRun:
    """Outcome of one sandbox run, with timeouts and infrastructure errors
    reported out of band instead of as exit codes.

    exit_code is the process's own exit code. It is meaningful only when
    timed_out is False and error is None; otherwise it is -1.
    """

    exit_code: int
    stdout: str
    stderr: str
    runtime_ms: float
    timed_out: bool = False
    error: Optional[str] = None
