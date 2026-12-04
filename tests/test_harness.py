"""The test harness itself: portable command mapping and sandbox-test gating."""

from __future__ import annotations

import json
import sys
from pathlib import PureWindowsPath

import pytest

import tests.conftest as harness
from agent.validation import DRIVER_SOURCE

WINDOWS_MOUNT = str(PureWindowsPath(r"C:\Users\Harshal Raj\AppData\Local\Temp\agentdbg_validation_abc"))


def test_checker_input_stays_valid_json_with_windows_paths():
    payload = json.dumps({"nonce": "n", "module": "/app/candidate.py", "function": "f", "cases": [[1]]})
    mapped = harness.map_command(["python3", "-I", "-c", DRIVER_SOURCE, payload], WINDOWS_MOUNT)

    decoded = json.loads(mapped[4])          # the bug seen on Windows made this raise
    assert decoded["module"].startswith(WINDOWS_MOUNT)
    assert decoded["module"].endswith("candidate.py")
    assert decoded["cases"] == [[1]] and decoded["nonce"] == "n"
    assert mapped[3] is DRIVER_SOURCE        # checker source passed through untouched


def test_python3_runs_this_test_runs_interpreter():
    assert harness.map_command(["python3", "-I", "/app/x.py"], "/m")[0] == sys.executable
    payload = json.dumps({"nonce": "n", "module": "/app/c.py", "function": "f", "cases": []})
    assert harness.map_command(["python3", "-I", "-c", "src", payload], "/m")[0] == sys.executable


def test_app_paths_map_into_the_mount_and_other_args_are_untouched():
    mapped = harness.map_command(["python3", "-I", "/app/candidate.py", "--flag"], "/mnt/x")
    assert mapped[2].endswith("candidate.py") and "/app/" not in mapped[2]
    assert mapped[3] == "--flag"


class _Item:
    def __init__(self, marked):
        self._marked = marked

    def get_closest_marker(self, name):
        return object() if (self._marked and name == "sandbox") else None


def test_unavailable_sandbox_tests_are_skipped_with_reason(monkeypatch):
    monkeypatch.setattr(harness, "sandbox_emulation_status", lambda: (False, "needs a POSIX host"))
    monkeypatch.delenv(harness.REQUIRE_SANDBOX_ENV, raising=False)
    with pytest.raises(pytest.skip.Exception, match="needs a POSIX host"):
        harness.pytest_runtest_setup(_Item(marked=True))


def test_unavailable_sandbox_tests_fail_when_required(monkeypatch):
    monkeypatch.setattr(harness, "sandbox_emulation_status", lambda: (False, "needs a POSIX host"))
    monkeypatch.setenv(harness.REQUIRE_SANDBOX_ENV, "1")
    with pytest.raises(pytest.fail.Exception, match="AGENTDBG_REQUIRE_SANDBOX_TESTS=1"):
        harness.pytest_runtest_setup(_Item(marked=True))


def test_unmarked_tests_are_never_gated(monkeypatch):
    monkeypatch.setattr(harness, "sandbox_emulation_status", lambda: (False, "x"))
    monkeypatch.setenv(harness.REQUIRE_SANDBOX_ENV, "1")
    assert harness.pytest_runtest_setup(_Item(marked=False)) is None


def test_sandbox_status_reports_a_reason():
    available, reason = harness.sandbox_emulation_status()
    assert isinstance(available, bool) and reason


def test_shell_commands_get_quoted_real_paths():
    mapped = harness.map_command(["/bin/sh", "-c", "g++ -o /tmp/x /app/candidate.cpp && /tmp/x"], "/tmp/with space")
    assert "'/tmp/with space/candidate.cpp'" in mapped[2]
    assert "/tmp/x" in mapped[2] and "/app/" not in mapped[2]
