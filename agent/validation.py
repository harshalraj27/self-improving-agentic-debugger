"""Hidden correctness validation for benchmark suite v2.

A benchmark counts as fixed only when the patched program passes the hidden
checks in data/validation/<suite>/manifest.json, not merely when it exits 0.

Isolation from the code under test:
- Expected values and the comparison logic stay on the host. They are never
  written into a container, a mounted directory, an environment variable or a
  command line.
- Each validation run mounts a fresh temporary directory (read-only) that holds
  only a copy of the candidate file. data/validation/ is never mounted.
- For Python, a generic driver (no expected values) is passed with `python3 -I -c`.
  It imports the candidate, calls the named function with each test input and
  prints the encoded results. Inputs are necessarily visible to the candidate,
  because it is called with them.
- For C++, the candidate is compiled with AddressSanitizer/UBSan and run; its
  stdout is compared on the host.

The agent only ever receives GENERIC_FAILURE_MESSAGE with one of the
AGENT_VISIBLE_CATEGORIES. It never sees inputs, expected values, counts or
exception text from hidden runs.
"""

from __future__ import annotations

import ast
import json
import math
import secrets
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

BEHAVIOUR_MISMATCH = "BEHAVIOUR_MISMATCH"
MEMORY_ERROR = "MEMORY_ERROR"
MISSING_ENTRY_POINT = "MISSING_ENTRY_POINT"
VALIDATION_TIMEOUT = "VALIDATION_TIMEOUT"
# Infrastructure problem (e.g. sanitizer runtime missing, Docker unreachable).
# Not the candidate's fault: the agent halts instead of being told to retry.
VALIDATION_UNAVAILABLE = "VALIDATION_UNAVAILABLE"

AGENT_VISIBLE_CATEGORIES = frozenset(
    {BEHAVIOUR_MISMATCH, MEMORY_ERROR, MISSING_ENTRY_POINT, VALIDATION_TIMEOUT}
)

GENERIC_FAILURE_MESSAGE = (
    "Program exited with code 0 but failed hidden validation. Category: {category}."
)

# Includes compiling C++ with sanitizers, which is slow under Docker Desktop.
VALIDATION_TIMEOUT_S = 20
_TIMEOUT_EXIT_CODE = 124
_COMMAND_NOT_FOUND_EXIT_CODE = 127
_READY_SUFFIX = "READY"
_SANITIZER_COMPILE_FAILED_EXIT_CODE = 97
_CANDIDATE_DOES_NOT_COMPILE_EXIT_CODE = 98
_CONTAINER_DIR = "/app"
DEFAULT_VALIDATION_ROOT = Path("data/validation")

# (host_file_path, command, timeout) -> (exit_code, stdout, stderr, runtime_ms)
# Same contract as DockerSandboxWrapper.run_in_container, which mounts the
# directory containing host_file_path at /app (read-only).
Executor = Callable[[str, list, int], Tuple[int, str, str, float]]


# Encoding shared by the in-container driver and the host, so both sides
# describe Python values identically (tuples, dict keys, floats, None, bools).
_ENCODER_SOURCE = r'''
def encode(o, _depth=0):
    if _depth > 100:
        return {"t": "too_deep"}
    if o is None:
        return {"t": "none"}
    if isinstance(o, bool):
        return {"t": "bool", "v": o}
    if isinstance(o, int):
        return {"t": "int", "v": str(int(o))}
    if isinstance(o, float):
        return {"t": "float", "v": repr(float(o))}
    if isinstance(o, str):
        return {"t": "str", "v": str(o)}
    if isinstance(o, tuple):
        return {"t": "tuple", "v": [encode(x, _depth + 1) for x in o]}
    if isinstance(o, list):
        return {"t": "list", "v": [encode(x, _depth + 1) for x in o]}
    if isinstance(o, dict):
        return {"t": "dict", "v": [[encode(k, _depth + 1), encode(v, _depth + 1)] for k, v in o.items()]}
    return {"t": "other", "v": type(o).__name__}
'''

_encoder_namespace: Dict[str, Any] = {}
exec(_ENCODER_SOURCE, _encoder_namespace)
encode = _encoder_namespace["encode"]

# Generic driver run inside the sandbox. Contains no test data or expected values.
DRIVER_SOURCE = _ENCODER_SOURCE + r'''
import importlib.util, inspect, json, sys

def _main():
    payload = json.loads(sys.argv[1])
    del sys.argv[1:]
    nonce = payload["nonce"]
    # The checker has started and read its input; anything that fails after
    # this point happens while loading or calling the candidate.
    sys.__stdout__.write("\n" + nonce + "READY\n")
    sys.__stdout__.flush()
    out = {}
    try:
        spec = importlib.util.spec_from_file_location("candidate", payload["module"])
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        fn = getattr(module, payload["function"], None)
    except BaseException as exc:
        out = {"import_error": type(exc).__name__}
        fn = None
    if fn is None and not out:
        out = {"entry": "missing"}
    elif fn is not None and not callable(fn):
        out = {"entry": "missing"}
    elif fn is not None:
        results = []
        for args in payload["cases"]:
            try:
                inspect.signature(fn).bind(*args)
            except TypeError:
                results.append({"signature": True})
                continue
            except ValueError:
                pass
            try:
                returned = fn(*args)
                results.append({"returned": encode(returned), "args_after": encode(args)})
            except BaseException as exc:
                results.append({"raised": type(exc).__name__, "args_after": encode(args)})
        out = {"results": results}
    try:
        sys.stdout.flush()
    except Exception:
        pass
    sys.__stdout__.write("\n" + nonce + json.dumps(out) + "\n")
    sys.__stdout__.flush()

_main()
'''

# If the sanitizer build fails, a plain syntax check decides whose fault it
# is: the candidate does not compile ({candidate_invalid}) or the toolchain
# lacks sanitizer support ({compile_failed}).
_CPP_COMMAND = (
    "g++ -w -fsanitize=address,undefined -fno-omit-frame-pointer "
    "-o /tmp/validation_exec {source} "
    "|| {{ g++ -w -fsyntax-only {source} || exit {candidate_invalid}; exit {compile_failed}; }}; "
    "ASAN_OPTIONS=detect_leaks=0:detect_stack_use_after_return=1 "
    "UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=0 "
    "/tmp/validation_exec"
)

_SANITIZER_STARTUP_FAILURES = (
    "failed to allocate",
    "Shadow memory range interleaves",
    "CHECK failed",
    "ASan doesn't work",
)


@dataclass(frozen=True)
class ValidationResult:
    passed: bool
    category: Optional[str] = None
    # Host-only diagnostic for VALIDATION_UNAVAILABLE (why the check could not
    # run). Recorded in traces and reports; never shown to the agent.
    detail: Optional[str] = None


def manifest_path(suite: str, root: Path = DEFAULT_VALIDATION_ROOT) -> Path:
    return Path(root) / suite / "manifest.json"


def load_manifest(suite: str, root: Path = DEFAULT_VALIDATION_ROOT) -> Dict[str, Any]:
    path = manifest_path(suite, root)
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("suite") != suite:
        raise ValueError(f"Manifest {path} declares suite {data.get('suite')!r}, expected {suite!r}.")
    return data


def normalize_stdout(text: str) -> str:
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").split("\n")]
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def _values_equal(actual: Any, expected: Any, float_tolerance: bool) -> bool:
    if not isinstance(actual, dict) or actual.get("t") != expected.get("t"):
        return False
    kind = expected["t"]
    if kind == "float":
        try:
            a, e = float(actual["v"]), float(expected["v"])
        except (TypeError, ValueError, KeyError):
            return False
        if math.isnan(a) or math.isnan(e):
            return math.isnan(a) and math.isnan(e)
        if float_tolerance:
            return math.isclose(a, e, rel_tol=1e-9, abs_tol=1e-9)
        return a == e
    if kind in ("tuple", "list"):
        a_items, e_items = actual.get("v"), expected["v"]
        return (
            isinstance(a_items, list)
            and len(a_items) == len(e_items)
            and all(_values_equal(a, e, float_tolerance) for a, e in zip(a_items, e_items))
        )
    if kind == "dict":
        a_items, e_items = actual.get("v"), expected["v"]
        if not isinstance(a_items, list) or len(a_items) != len(e_items):
            return False
        return all(
            any(
                isinstance(pair, list) and len(pair) == 2
                and _values_equal(pair[0], ek, float_tolerance)
                and _values_equal(pair[1], ev, float_tolerance)
                for pair in a_items
            )
            for ek, ev in e_items
        )
    return actual == expected


def _tail(text: str, limit: int = 300) -> str:
    return " ".join((text or "").split())[-limit:]


def _unavailable(detail: str) -> ValidationResult:
    return ValidationResult(False, VALIDATION_UNAVAILABLE, detail)


def _driver_started(stdout: str, nonce: str) -> bool:
    return any(line == nonce + _READY_SUFFIX for line in stdout.splitlines())


def _extract_report(stdout: str, nonce: str) -> Optional[Dict[str, Any]]:
    for line in reversed(stdout.splitlines()):
        if line.startswith(nonce) and line != nonce + _READY_SUFFIX:
            try:
                report = json.loads(line[len(nonce):])
            except json.JSONDecodeError:
                return None
            return report if isinstance(report, dict) else None
    return None


class HiddenValidator:
    """Validates a patched benchmark file against one hidden manifest entry."""

    def __init__(self, spec: Dict[str, Any], executor: Optional[Executor] = None,
                 timeout: int = VALIDATION_TIMEOUT_S) -> None:
        if spec.get("category") != "validated":
            raise ValueError("HiddenValidator only accepts 'validated' manifest entries.")
        self._spec = spec
        self._executor = executor
        self._timeout = timeout

    def __repr__(self) -> str:  # never expose expected values in logs
        return f"HiddenValidator(kind={self._spec.get('kind')!r})"

    def _run(self, host_file: Path, command: list) -> Tuple[int, str, str, float]:
        if self._executor is None:
            from core.sandbox.docker_engine import DockerSandboxWrapper

            self._executor = DockerSandboxWrapper().run_in_container
        return self._executor(str(host_file), command, self._timeout)

    def __call__(self, file_path: str) -> ValidationResult:
        workdir = Path(tempfile.mkdtemp(prefix="agentdbg_validation_"))
        try:
            candidate = workdir / f"candidate{Path(file_path).suffix}"
            shutil.copyfile(file_path, candidate)
            kind = self._spec.get("kind")
            if kind == "python_cases":
                return self._python_cases(candidate)
            if kind == "python_stdout":
                return self._python_stdout(candidate)
            if kind == "cpp_stdout":
                return self._cpp_stdout(candidate)
            return _unavailable(f"unknown validation kind {kind!r}")
        except Exception as exc:
            return _unavailable(f"validator error: {type(exc).__name__}: {exc}")
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    def _python_cases(self, candidate: Path) -> ValidationResult:
        cases = self._spec["cases"]
        inputs = [ast.literal_eval(case["args"]) for case in cases]
        nonce = secrets.token_hex(16)
        payload = json.dumps({
            "nonce": nonce,
            "module": f"{_CONTAINER_DIR}/{candidate.name}",
            "function": self._spec["function"],
            "cases": inputs,
        })
        exit_code, stdout, stderr, _ = self._run(candidate, ["python3", "-I", "-c", DRIVER_SOURCE, payload])
        if exit_code == _TIMEOUT_EXIT_CODE:
            return ValidationResult(False, VALIDATION_TIMEOUT)
        if not _driver_started(stdout, nonce):
            # The checker never got as far as loading the candidate (e.g. no
            # Python in the image, unreadable input): not the candidate's fault.
            return _unavailable(f"checker did not start (exit code {exit_code}): {_tail(stderr)}")

        report = _extract_report(stdout, nonce)
        if report is None or "import_error" in report:
            return ValidationResult(False, BEHAVIOUR_MISMATCH)
        if report.get("entry") == "missing":
            return ValidationResult(False, MISSING_ENTRY_POINT)
        results = report.get("results")
        if not isinstance(results, list) or len(results) != len(cases):
            return ValidationResult(False, BEHAVIOUR_MISMATCH)

        float_tolerance = self._spec.get("compare") == "float"
        check_args = self._spec.get("check_args_unchanged", False)
        for case, args, result in zip(cases, inputs, results):
            if not isinstance(result, dict):
                return ValidationResult(False, BEHAVIOUR_MISMATCH)
            if result.get("signature"):
                return ValidationResult(False, MISSING_ENTRY_POINT)
            if check_args:
                original = encode(json.loads(json.dumps(args)))
                if not _values_equal(result.get("args_after"), original, False):
                    return ValidationResult(False, BEHAVIOUR_MISMATCH)
            if "raises" in case:
                if result.get("raised") != case["raises"]:
                    return ValidationResult(False, BEHAVIOUR_MISMATCH)
                continue
            if "raised" in result:
                return ValidationResult(False, BEHAVIOUR_MISMATCH)
            expected = encode(ast.literal_eval(case["return"]))
            if not _values_equal(result.get("returned"), expected, float_tolerance):
                return ValidationResult(False, BEHAVIOUR_MISMATCH)
        return ValidationResult(True)

    def _python_stdout(self, candidate: Path) -> ValidationResult:
        exit_code, stdout, stderr, _ = self._run(
            candidate, ["python3", "-I", f"{_CONTAINER_DIR}/{candidate.name}"]
        )
        if exit_code == _TIMEOUT_EXIT_CODE:
            return ValidationResult(False, VALIDATION_TIMEOUT)
        if exit_code == _COMMAND_NOT_FOUND_EXIT_CODE and "not found" in stderr:
            return _unavailable(f"python3 not available in the sandbox: {_tail(stderr)}")
        if exit_code != 0:
            return ValidationResult(False, BEHAVIOUR_MISMATCH)
        if normalize_stdout(stdout) != normalize_stdout(self._spec["expected_stdout"]):
            return ValidationResult(False, BEHAVIOUR_MISMATCH)
        return ValidationResult(True)

    def _cpp_stdout(self, candidate: Path) -> ValidationResult:
        shell = _CPP_COMMAND.format(
            source=f"{_CONTAINER_DIR}/{candidate.name}",
            compile_failed=_SANITIZER_COMPILE_FAILED_EXIT_CODE,
            candidate_invalid=_CANDIDATE_DOES_NOT_COMPILE_EXIT_CODE,
        )
        exit_code, stdout, stderr, _ = self._run(candidate, ["/bin/sh", "-c", shell])
        if exit_code == _TIMEOUT_EXIT_CODE:
            return ValidationResult(False, VALIDATION_TIMEOUT)
        if exit_code == _CANDIDATE_DOES_NOT_COMPILE_EXIT_CODE:
            return ValidationResult(False, BEHAVIOUR_MISMATCH)
        if exit_code == _SANITIZER_COMPILE_FAILED_EXIT_CODE:
            # The candidate compiles, but not with sanitizers: the toolchain
            # lacks sanitizer support.
            return _unavailable(f"sanitizer build failed: {_tail(stderr)}")
        if any(marker in stderr for marker in _SANITIZER_STARTUP_FAILURES):
            return _unavailable(f"sanitizer runtime failed to start: {_tail(stderr)}")
        if "Sanitizer" in stderr or "runtime error:" in stderr:
            return ValidationResult(False, MEMORY_ERROR)
        if exit_code != 0:
            return ValidationResult(False, BEHAVIOUR_MISMATCH)
        if normalize_stdout(stdout) != normalize_stdout(self._spec["expected_stdout"]):
            return ValidationResult(False, BEHAVIOUR_MISMATCH)
        return ValidationResult(True)
