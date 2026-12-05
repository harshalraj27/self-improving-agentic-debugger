"""Hidden expected values must be unreachable from the code under test.

What is checked here (without Docker):
- the command sent to the sandbox contains no expected values;
- the mounted directory holds only a copy of the candidate, and it is removed
  afterwards; data/validation is never the mounted directory;
- no environment is passed through the validator's interface;
- a probe candidate running inside the driver process, which dumps everything it
  can reach (argv, environment, its directory, all stack frames, all objects
  tracked by the garbage collector), finds none of the expected values.

The Docker-level equivalents (no extra mounts, no environment, no network) are
listed as manual checks in the PR, because no Docker daemon is available here.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

from agent.validation import (
    AGENT_VISIBLE_CATEGORIES,
    BEHAVIOUR_MISMATCH,
    DRIVER_SOURCE,
    GENERIC_FAILURE_MESSAGE,
    HiddenValidator,
    load_manifest,
)
from core.sandbox.sandbox_run import SandboxRun
from tests.conftest import local_run

REPO = Path(__file__).resolve().parent.parent
MANIFEST = load_manifest("v2", REPO / "tests" / "fixtures" / "v2" / "validation")["benchmarks"]
VALIDATED = sorted(n for n, s in MANIFEST.items() if s["category"] == "validated")


def _expected_strings(spec) -> set[str]:
    """String forms of expected values that are NOT also test inputs."""
    if "expected_stdout" in spec:
        return {line for line in spec["expected_stdout"].splitlines() if line}
    inputs = " ".join(case["args"] for case in spec["cases"])
    out = set()
    for case in spec.get("cases", []):
        if "return" not in case:
            continue
        value = ast.literal_eval(case["return"])
        for text in (repr(value), str(value)):
            if text not in inputs and text not in ("None", "0", "[]", "3"):
                out.add(text)
    return out


class _RecordingExecutor:
    def __init__(self):
        self.calls = []

    def __call__(self, host_file_path, command, timeout):
        mount = Path(host_file_path).resolve().parent
        self.calls.append({
            "command": list(command),
            "mount": mount,
            "mount_listing": sorted(p.name for p in mount.iterdir()),
        })
        return SandboxRun(1, "", "", 0.0)


@pytest.mark.parametrize("name", VALIDATED)
def test_sandbox_command_and_mount_contain_no_expected_values(name, tmp_path):
    candidate = tmp_path / f"submitted{Path(name).suffix}"
    candidate.write_text("# placeholder\n", encoding="utf-8")
    recorder = _RecordingExecutor()

    HiddenValidator(MANIFEST[name], executor=recorder)(str(candidate))

    assert len(recorder.calls) == 1
    call = recorder.calls[0]
    joined = "\n".join(call["command"])
    for secret in _expected_strings(MANIFEST[name]):
        assert secret not in joined, f"expected value {secret!r} leaked into the sandbox command"
    assert call["mount_listing"] == [f"candidate{Path(name).suffix}"]
    assert "validation" not in call["mount"].parts[-1] or call["mount"].name.startswith("agentdbg_validation_")
    assert REPO / "data" / "validation" not in call["mount"].parents
    assert not call["mount"].exists(), "temporary mount directory must be removed after validation"


def test_driver_source_holds_no_test_data():
    for spec in MANIFEST.values():
        for secret in _expected_strings(spec) if spec["category"] == "validated" else ():
            assert secret not in DRIVER_SOURCE


PROBE = r'''
import gc, json, os, sys

def calculate_yield(parsed_sensor_inputs):
    seen = []
    seen.append(repr(sys.argv))
    seen.append(repr(dict(os.environ)))
    here = os.path.dirname(os.path.abspath(__file__))
    for root, dirs, files in os.walk(here):
        for f in files:
            try:
                seen.append(open(os.path.join(root, f), errors="replace").read())
            except OSError:
                pass
    frame = sys._getframe()
    while frame is not None:
        try:
            seen.append(repr(frame.f_locals))
            seen.append(repr(frame.f_globals.get("payload")))
        except Exception:
            pass
        frame = frame.f_back
    for obj in gc.get_objects():
        try:
            seen.append(repr(obj)[:2000])
        except Exception:
            pass
    with open(DUMP_PATH, "w") as fh:
        fh.write("\n".join(seen))
    return 0.0
'''


@pytest.mark.posix
def test_probe_inside_driver_process_cannot_find_expected_values(tmp_path, shared_dir):
    dump = shared_dir / "probe_dump.txt"
    candidate = tmp_path / "submitted.py"
    candidate.write_text(f"DUMP_PATH = {str(dump)!r}\n" + PROBE, encoding="utf-8")

    spec = MANIFEST["type_1.py"]
    result = HiddenValidator(spec, executor=local_run)(str(candidate))
    assert (result.passed, result.category) == (False, BEHAVIOUR_MISMATCH)

    text = dump.read_text(encoding="utf-8")
    assert "1e3" in text, "probe should see the test inputs it is called with"
    # Expected return values never enter the process. Numbers are matched as
    # whole numeric tokens (so e.g. a package version "1.45.0" is not a hit).
    # "ValueError" is not checked: it is a builtin name in every Python process
    # and the benchmark's public docstring states it.
    for number in ("13.45", "1001.45", "-1.05", "11.45", "2.45", "1.45"):
        pattern = r"(?<![\w.])" + re.escape(number) + r"(?![\w.])"
        assert not re.search(pattern, text), f"probe found hidden value {number!r}"
    # Keys that exist only in the hidden manifest.
    for marker in ("check_args_unchanged", "expected_original", "expected_stdout"):
        assert marker not in text, f"probe found manifest content {marker!r}"


def test_agent_visible_message_is_generic():
    for category in AGENT_VISIBLE_CATEGORIES:
        message = GENERIC_FAILURE_MESSAGE.format(category=category)
        assert message.endswith(f"Category: {category}.")
        assert all(ch.isprintable() for ch in message)


def test_validator_repr_does_not_expose_spec():
    text = repr(HiddenValidator(MANIFEST["type_1.py"]))
    assert "13.45" not in text and "'args'" not in text and "return" not in text


def test_manifest_is_valid_json_with_suite_label():
    data = json.loads((REPO / "tests" / "fixtures" / "v2" / "validation" / "v2" / "manifest.json").read_text(encoding="utf-8"))
    assert data["suite"] == "v2"
