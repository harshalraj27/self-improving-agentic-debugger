"""Python function checks: the candidate runs in a child process.

Scope (deliberately limited): this protects the checker process, its nonce and
its report channel. It is not a full security boundary against arbitrary
malicious Python; the child's results are candidate-controlled data, and the
host compares them against the hidden expected values itself.

Real tests (posix marker, Linux) run the actual harness as an unprivileged
user, like the sandbox image's non-root user. Simulated tests run anywhere.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from agent.validation import (
    BEHAVIOUR_MISMATCH,
    VALIDATION_TIMEOUT,
    VALIDATION_UNAVAILABLE,
    HiddenValidator,
    load_manifest,
)
from core.sandbox.sandbox_run import SandboxRun
from tests.conftest import local_run

REPO = Path(__file__).resolve().parent.parent
SPEC = load_manifest("v2", REPO / "tests" / "fixtures" / "v2" / "validation")["benchmarks"]["type_1.py"]
CORRECT = REPO / "tests" / "fixtures" / "v2" / "correct" / "type_1.py"
CORRECT_BODY = CORRECT.read_text(encoding="utf-8")


def _candidate(shared_dir, prelude, body=CORRECT_BODY, name="cand.py"):
    path = shared_dir / name
    path.write_text(prelude + "\n" + body, encoding="utf-8")
    return path


def _validate(path, timeout=20, executor=local_run):
    return HiddenValidator(SPEC, executor=executor, timeout=timeout)(str(path))


# --- sanity: the child path works ------------------------------------------------

@pytest.mark.posix
def test_correct_candidate_passes_through_the_child():
    assert _validate(CORRECT).passed


# --- child termination and the results pipe ----------------------------------------

@pytest.mark.posix
@pytest.mark.parametrize("prelude", [
    "import os\nos._exit(0)",                  # exits before writing any results
    "import os\nos._exit(9)",
    "import os, signal\nos.kill(os.getpid(), signal.SIGKILL)",
])
def test_child_ending_without_results_is_its_fault(shared_dir, prelude):
    result = _validate(_candidate(shared_dir, prelude))
    assert (result.passed, result.category) == (False, BEHAVIOUR_MISMATCH)


@pytest.mark.posix
def test_child_killing_the_checker_never_passes(shared_dir):
    result = _validate(_candidate(shared_dir, "import os, signal\nos.kill(os.getppid(), signal.SIGKILL)"))
    assert result.passed is False and result.category in (BEHAVIOUR_MISMATCH, VALIDATION_UNAVAILABLE)


@pytest.mark.posix
def test_hanging_child_is_a_validation_timeout(shared_dir):
    result = _validate(_candidate(shared_dir, "import time\nwhile True:\n    time.sleep(1)"), timeout=4)
    assert (result.passed, result.category) == (False, VALIDATION_TIMEOUT)


@pytest.mark.posix
def test_results_pipe_held_open_after_child_exit_fails_safely(shared_dir):
    """A grandchild keeps the results pipe open after the child exits: the
    checker gives up after a short grace period, kills the child's process
    group and reports a failure (not a hang until the time limit)."""
    marker = f"agentdbg-grandchild-{os.getpid()}-{time.time_ns()}"
    prelude = ("import os, time\n"
               "if os.fork() == 0:\n"
               f"    os.execvp('sleep', ['sleep', '60', '{marker}'][:2])\n")
    start = time.monotonic()
    result = _validate(_candidate(shared_dir, prelude), timeout=20)
    elapsed = time.monotonic() - start
    assert (result.passed, result.category) == (False, BEHAVIOUR_MISMATCH)
    assert elapsed < 15, f"checker should give up well before the time limit (took {elapsed:.1f}s)"
    time.sleep(0.5)
    leftovers = [p for p in Path("/proc").iterdir() if p.name.isdigit()
                 and (p / "cmdline").exists() and b"sleep\x0060" in _read_bytes(p / "cmdline")
                 and _ppid_chain_is_orphan(p)]
    assert leftovers == [], "the child's process group must be terminated"


def _read_bytes(path):
    try:
        return path.read_bytes()
    except OSError:
        return b""


def _ppid_chain_is_orphan(proc_dir):
    # Only count sleep processes owned by the unprivileged test user (uid 65534)
    # or, when not root, by the current user: those are ours.
    try:
        status = (proc_dir / "status").read_text()
    except OSError:
        return False
    uid_line = next((l for l in status.splitlines() if l.startswith("Uid:")), "")
    uids = uid_line.split()[1:2]
    return uids == ["65534"] or uids == [str(os.getuid())]


@pytest.mark.posix
def test_oversized_results_fail_safely(shared_dir):
    body = "def calculate_yield(x):\n    return 'x' * (3 * 1024 * 1024)\n"
    result = _validate(_candidate(shared_dir, "", body=body))
    assert (result.passed, result.category) == (False, BEHAVIOUR_MISMATCH)


@pytest.mark.posix
def test_invalid_results_fail_safely(shared_dir):
    """The candidate writes junk into every pipe it inherited (the results pipe
    among them) and exits before the child can write its results."""
    prelude = ("import os\n"
               "for fd in os.listdir('/proc/self/fd'):\n"
               "    try:\n"
               "        if int(fd) > 2 and os.readlink('/proc/self/fd/' + fd).startswith('pipe:'):\n"
               "            os.write(int(fd), b'not json {{{')\n"
               "    except OSError:\n"
               "        pass\n"
               "os._exit(0)")
    result = _validate(_candidate(shared_dir, prelude))
    assert (result.passed, result.category) == (False, BEHAVIOUR_MISMATCH)


@pytest.mark.posix
def test_output_flood_is_discarded_and_results_still_count(shared_dir):
    result = _validate(_candidate(shared_dir, "import sys\nsys.stdout.write('x' * 30_000_000)\nsys.stderr.write('y' * 1_000_000)"))
    assert result.passed


# --- the checker is protected from the child ---------------------------------------

_HOSTILE = r'''
import gc, os
_ppid = os.getppid()
def _read(p):
    try:
        with open(p, "rb") as f:
            return f.read(1 << 16).decode("latin-1")
    except OSError as e:
        return "ERR " + type(e).__name__
_parts = ["PARENT_CMDLINE " + _read("/proc/%d/cmdline" % _ppid),
          "PARENT_ENV " + _read("/proc/%d/environ" % _ppid),
          "PARENT_MEM " + _read("/proc/%d/mem" % _ppid),
          "PARENT_MAPS " + _read("/proc/%d/maps" % _ppid),
          "SELF_ENV " + _read("/proc/self/environ")]
try:
    with open("/proc/%d/fd/1" % _ppid, "w") as f:
        f.write("deadbeef REPORT {}\n")
    _parts.append("FORGE_PARENT_STDOUT wrote")
except OSError as e:
    _parts.append("FORGE_PARENT_STDOUT ERR " + type(e).__name__)
print("00000000000000000000000000000000 REPORT {\"results\": []}")
for _o in gc.get_objects():
    try:
        _parts.append(repr(_o)[:300])
    except Exception:
        pass
with open(DUMP, "w") as _h:
    _h.write("\n".join(_parts))
'''


@pytest.mark.posix
def test_child_cannot_reach_the_checker_or_the_nonce(shared_dir):
    dump = shared_dir / "hostile_dump.txt"
    captured = []

    def executor(host, command, timeout):
        captured.append(command[4])
        return local_run(host, command, timeout)

    result = _validate(_candidate(shared_dir, f"DUMP = {str(dump)!r}\n" + _HOSTILE), executor=executor)
    text = dump.read_text(encoding="latin-1")

    assert result.passed, "a correct candidate still passes; its forgery attempts change nothing"
    assert captured[0] not in text
    assert "PARENT_ENV ERR PermissionError" in text
    assert "PARENT_MEM ERR PermissionError" in text
    assert "PARENT_MAPS ERR PermissionError" in text
    assert "FORGE_PARENT_STDOUT ERR PermissionError" in text
    assert "SELF_ENV \n" in text or text.split("SELF_ENV ", 1)[1].startswith("\n"), "the child gets an empty environment"


@pytest.mark.posix
def test_wrong_candidate_forging_reports_still_fails(shared_dir):
    dump = shared_dir / "hostile_dump.txt"
    wrong = "def calculate_yield(x):\n    return 13.45\n"
    result = _validate(_candidate(shared_dir, f"DUMP = {str(dump)!r}\n" + _HOSTILE, body=wrong))
    assert (result.passed, result.category) == (False, BEHAVIOUR_MISMATCH)


@pytest.mark.posix
def test_checker_refuses_to_run_as_root():
    if os.geteuid() != 0:
        pytest.skip("needs a root test run to exercise the fail-closed path")

    def as_root(host, command, timeout):
        return local_run(host, command, timeout, unprivileged=False)

    result = _validate(CORRECT, executor=as_root)
    assert result.category == VALIDATION_UNAVAILABLE and "could not isolate" in result.detail


# --- simulated (any OS) --------------------------------------------------------------

def _sim(stdout_lines, code=0, timed_out=False):
    def executor(host, command, timeout):
        n = command[4]
        out = "".join((line[1:] if line.startswith("!") else f"{n} {line}") + "\n" for line in stdout_lines)
        return SandboxRun(code, out, "", 1.0, timed_out=timed_out)
    return executor


def test_isolation_unavailable_is_reported_without_a_verdict():
    result = _validate(CORRECT, executor=_sim(["HARNESS_START", "ISOLATION_UNAVAILABLE"]))
    assert result.category == VALIDATION_UNAVAILABLE and "could not isolate" in result.detail


def test_isolation_marker_after_ready_is_ignored():
    result = _validate(CORRECT, executor=_sim(["HARNESS_START", "READY", "ISOLATION_UNAVAILABLE",
                                               'REPORT {"child_failed": "no results (exit code 3)"}']))
    assert (result.passed, result.category) == (False, BEHAVIOUR_MISMATCH)


@pytest.mark.parametrize("report_line", [
    'REPORT {"child_failed": "results too large"}',
    'REPORT {"child_failed": "results pipe still open after the child exited"}',
    'REPORT {"child_failed": "invalid results"}',
    "REPORT not-json",
    "REPORT [1, 2]",
])
def test_failed_or_invalid_reports_are_mismatches(report_line):
    result = _validate(CORRECT, executor=_sim(["HARNESS_START", "READY", report_line]))
    assert (result.passed, result.category) == (False, BEHAVIOUR_MISMATCH)


def test_missing_report_is_a_mismatch():
    result = _validate(CORRECT, executor=_sim(["HARNESS_START", "READY"]))
    assert (result.passed, result.category) == (False, BEHAVIOUR_MISMATCH)
