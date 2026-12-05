"""The test harness itself: portable command mapping and sandbox-test gating."""

from __future__ import annotations

import json
import sys
from pathlib import Path, PureWindowsPath

import pytest

import tests.conftest as harness
from agent.validation import DRIVER_SOURCE

REPO = Path(__file__).resolve().parent.parent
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


def test_shell_harness_arguments_map_without_quotes():
    mapped = harness.map_command(["/bin/sh", "-c", "script", "sh", "n0nce", "/app/candidate.cpp"], "/tmp/with space")
    assert mapped[5] == "/tmp/with space/candidate.cpp"
    assert mapped[:5] == ["/bin/sh", "-c", "script", "sh", "n0nce"]


class _PosixItem:
    def get_closest_marker(self, name):
        return object() if name == "posix" else None


def test_unavailable_posix_tests_are_skipped_with_reason(monkeypatch):
    monkeypatch.setattr(harness, "posix_shell_status", lambda: (False, "needs /bin/sh"))
    monkeypatch.delenv(harness.REQUIRE_SANDBOX_ENV, raising=False)
    with pytest.raises(pytest.skip.Exception, match="posix test: needs /bin/sh"):
        harness.pytest_runtest_setup(_PosixItem())


def test_unavailable_posix_tests_fail_when_required(monkeypatch):
    monkeypatch.setattr(harness, "posix_shell_status", lambda: (False, "needs /bin/sh"))
    monkeypatch.setenv(harness.REQUIRE_SANDBOX_ENV, "1")
    with pytest.raises(pytest.fail.Exception, match="AGENTDBG_REQUIRE_SANDBOX_TESTS=1"):
        harness.pytest_runtest_setup(_PosixItem())


def test_local_run_reports_timeouts_out_of_band(shared_dir):
    script = shared_dir / "s.py"
    script.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
    result = harness.local_run(str(script), ["python3", "/app/s.py"], 1)
    assert (result.timed_out, result.exit_code) == (True, -1)
    legacy = harness.local_executor(str(script), ["python3", "/app/s.py"], 1)
    assert legacy[0] == 124


def _modes(paths):
    return {p.name: (p.stat().st_mode, p.read_bytes() if p.is_file() else None) for p in paths}


def test_validator_runs_never_touch_the_callers_directory(tmp_path):
    """local_run stages a read-only copy of the file; the caller's directory,
    its sibling files and their permissions stay exactly as they were."""
    candidate = tmp_path / "candidate.py"
    candidate.write_text("print('hi')\n", encoding="utf-8")
    script = tmp_path / "tool.sh"
    script.write_text("#!/bin/sh\n", encoding="utf-8")
    script.chmod(0o755)
    secret = tmp_path / "private.txt"
    secret.write_text("sibling", encoding="utf-8")
    secret.chmod(0o600)
    subdir = tmp_path / "sub"
    subdir.mkdir()
    subdir.chmod(0o711)
    before = _modes([tmp_path, candidate, script, secret, subdir])

    result = harness.local_run(str(candidate), ["python3", "-c",
                               "import os; print(sorted(os.listdir('.')))"], 20)

    assert result.stdout.strip() == "['candidate.py']", "only the staged candidate is visible"
    assert _modes([tmp_path, candidate, script, secret, subdir]) == before


def test_each_run_gets_a_private_tmpdir_that_is_removed(tmp_path):
    candidate = tmp_path / "c.py"
    candidate.write_text("", encoding="utf-8")
    code = "import os, tempfile; d = tempfile.mkdtemp(); open(os.path.join(d, 'f'), 'w').close(); print(os.environ['TMPDIR'])"
    result = harness.local_run(str(candidate), ["python3", "-c", code], 20)
    run_tmp = Path(result.stdout.strip())
    assert run_tmp.name.startswith("agentdbg_run_")
    assert not run_tmp.exists(), "the run's TMPDIR (and everything created in it) is removed"


@pytest.mark.posix
def test_staged_mount_is_read_only_for_the_command(tmp_path):
    candidate = tmp_path / "c.py"
    candidate.write_text("x = 1\n", encoding="utf-8")
    code = ("import os\n"
            "for target in ('new_file', 'c.py'):\n"
            "    try:\n"
            "        open(target, 'a').close(); print(target, 'WRITABLE')\n"
            "    except OSError as e:\n"
            "        print(target, type(e).__name__)\n")
    result = harness.local_run(str(candidate), ["python3", "-c", code], 20)
    assert result.stdout.split() == ["new_file", "PermissionError", "c.py", "PermissionError"]
    assert candidate.read_text(encoding="utf-8") == "x = 1\n"


@pytest.mark.sandbox
def test_cpp_validation_leaves_no_temporary_files():
    import tempfile as _tempfile

    from agent.validation import HiddenValidator, load_manifest

    root = Path(_tempfile.gettempdir())

    def snapshot():
        return {p.name for p in root.iterdir() if p.name.startswith(("agentdbg_run_", "agentdbg_mount_"))}

    before = snapshot()
    spec = load_manifest("v2", REPO / "tests" / "fixtures" / "v2" / "validation")["benchmarks"]["cpp_syntax.cpp"]
    result = HiddenValidator(spec, executor=harness.local_run)(str(REPO / "tests/fixtures/v2/correct/cpp_syntax.cpp"))
    assert result.passed
    assert snapshot() == before
