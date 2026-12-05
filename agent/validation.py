"""Hidden correctness validation for benchmark suite v2.

A benchmark counts as fixed only when the patched program passes the hidden
checks in data/validation/<suite>/manifest.json, not merely when it exits 0.

Isolation from the code under test:
- Expected values and the comparison logic stay on the host. They are never
  written into a container, a mounted directory, an environment variable or a
  command line.
- Each validation run mounts a fresh temporary directory (read-only) that holds
  only a copy of the candidate file. data/validation/ is never mounted.
- For Python, a generic driver (no expected values) imports the candidate,
  calls the named function with each test input and prints the encoded
  results. Inputs are necessarily visible to the candidate, because it is
  called with them.
- For C++, the candidate is compiled with AddressSanitizer/UBSan and run; its
  stdout is compared on the host.

Attribution (who is at fault, and in which phase) never relies on exit codes
the candidate could produce. Each run gets a random nonce. A small /bin/sh
harness writes exact "<nonce> <PHASE>" marker lines before the candidate
starts; the host trusts only the leading markers, up to the one that hands
control to the candidate (READY / RUN_START) or ends the run. Timeouts and
Docker errors come from the sandbox wrapper (SandboxRun), not exit codes.
The nonce reaches the harness as a /bin/sh argument; the harness `exec`s
(C++) or hands it to Python through a private file that is deleted before the
candidate is loaded, so it is not in the candidate's argv or environment.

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
from typing import Any, Callable, Dict, List, Optional

from core.sandbox.sandbox_run import SandboxRun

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
_CONTAINER_DIR = "/app"
DEFAULT_VALIDATION_ROOT = Path("data/validation")

# (host_file_path, command, timeout) -> SandboxRun
# Same contract as DockerSandboxWrapper.run, which mounts the directory
# containing host_file_path at /app (read-only).
Executor = Callable[[str, list, int], SandboxRun]

# Phase markers written by the harness ("<nonce> <NAME>", exact lines).
HARNESS_START = "HARNESS_START"
READY = "READY"                                    # Python checker read its input and isolated itself
ISOLATION_UNAVAILABLE = "ISOLATION_UNAVAILABLE"    # checker runs as root or cannot make itself non-dumpable
RUN_START = "RUN_START"                            # candidate is about to run
TOOLCHAIN_MISSING = "TOOLCHAIN_MISSING"
SANITIZER_BUILD_UNSUPPORTED = "SANITIZER_BUILD_UNSUPPORTED"
SANITIZER_RUNTIME_UNAVAILABLE = "SANITIZER_RUNTIME_UNAVAILABLE"
CANDIDATE_BUILD_START = "CANDIDATE_BUILD_START"
CANDIDATE_BUILD_FAILED = "CANDIDATE_BUILD_FAILED"                       # compile or link error
CANDIDATE_SANITIZER_BUILD_FAILED = "CANDIDATE_SANITIZER_BUILD_FAILED"   # builds only without sanitizers
_REPORT = "REPORT"

_CPP_MARKERS = frozenset({
    HARNESS_START, TOOLCHAIN_MISSING, SANITIZER_BUILD_UNSUPPORTED, SANITIZER_RUNTIME_UNAVAILABLE,
    CANDIDATE_BUILD_START, CANDIDATE_BUILD_FAILED, CANDIDATE_SANITIZER_BUILD_FAILED, RUN_START,
})
_CPP_FINAL = frozenset({
    TOOLCHAIN_MISSING, SANITIZER_BUILD_UNSUPPORTED, SANITIZER_RUNTIME_UNAVAILABLE,
    CANDIDATE_BUILD_FAILED, CANDIDATE_SANITIZER_BUILD_FAILED, RUN_START,
})
_PREFLIGHT_FAILURES = {
    TOOLCHAIN_MISSING: "g++ is not available in the sandbox",
    SANITIZER_BUILD_UNSUPPORTED: "the toolchain cannot build with -fsanitize=address,undefined",
    SANITIZER_RUNTIME_UNAVAILABLE: "the sanitizer runtime does not start in the sandbox",
}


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

# Child process that runs the candidate (python_cases). It reads the whole
# request ({function, cases}) from stdin before loading the candidate, and
# writes the encoded results as JSON to the results pipe (argv[1] = fd).
# It never sees the nonce, expected values or the harness markers.
CHILD_SOURCE = _ENCODER_SOURCE + r'''
import importlib.util, inspect, json, os, sys

def _main():
    results_fd, module_path = int(sys.argv[1]), sys.argv[2]
    del sys.argv[1:]
    request = json.loads(sys.stdin.read())
    out = {}
    try:
        spec = importlib.util.spec_from_file_location("candidate", module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        fn = getattr(module, request["function"], None)
    except BaseException as exc:
        out = {"import_error": type(exc).__name__}
        fn = None
    if fn is None and not out:
        out = {"entry": "missing"}
    elif fn is not None and not callable(fn):
        out = {"entry": "missing"}
    elif fn is not None:
        results = []
        for args in request["cases"]:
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
    with os.fdopen(results_fd, "w", encoding="utf-8") as channel:
        channel.write(json.dumps(out))

_main()
'''

# Checker (parent) for python_cases. argv: <nonce file> <module path> <json payload>.
# Holds the nonce and writes the harness markers; never imports the candidate.
# Protects itself, not the host: it refuses to run as root, makes itself
# non-dumpable (other processes of the same user cannot read its memory,
# environment or file descriptors), and runs the candidate in a child with an
# empty environment, no inherited descriptors except the results pipe, and
# output discarded. The host still compares the results against the hidden
# expected values itself.
_DRIVER_TEMPLATE = r'''
import ctypes, json, os, select, signal, subprocess, sys, time

CHILD_SOURCE = __CHILD_SOURCE__
RESULT_LIMIT = 1 << 20          # bytes of results accepted from the child
STALL_GRACE_S = 2.0             # results pipe may stay open this long after the child exits


def _isolate():
    if os.geteuid() == 0:
        return False
    try:
        return ctypes.CDLL(None, use_errno=True).prctl(4, 0, 0, 0, 0) == 0    # PR_SET_DUMPABLE, 0
    except (OSError, AttributeError):
        return False


def _read_results(fd, child):
    chunks, size, exited_at = [], 0, None
    try:
        while True:
            ready, _, _ = select.select([fd], [], [], 0.2)
            if ready:
                block = os.read(fd, 65536)
                if not block:
                    return b"".join(chunks), None
                size += len(block)
                if size > RESULT_LIMIT:
                    return b"", "results too large"
                chunks.append(block)
                continue
            if child.poll() is not None:
                exited_at = exited_at or time.monotonic()
                if time.monotonic() - exited_at > STALL_GRACE_S:
                    return b"", "results pipe still open after the child exited"
    finally:
        os.close(fd)


def _terminate(child):
    # The child runs in its own process group: end it and anything it started.
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        child.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def _run_child(module_path, payload):
    read_fd, write_fd = os.pipe()
    try:
        child = subprocess.Popen(
            [sys.executable, "-I", "-c", CHILD_SOURCE, str(write_fd), module_path],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            env={}, close_fds=True, pass_fds=(write_fd,), start_new_session=True,
        )
    finally:
        os.close(write_fd)
    try:
        child.stdin.write(json.dumps({"function": payload["function"], "cases": payload["cases"]}).encode("utf-8"))
        child.stdin.close()
    except OSError:
        pass
    data, problem = _read_results(read_fd, child)
    _terminate(child)
    if problem:
        return {"child_failed": problem}
    if not data:
        return {"child_failed": "no results (exit code %s)" % child.returncode}
    try:
        report = json.loads(data.decode("utf-8"))
    except ValueError:
        return {"child_failed": "invalid results"}
    return report if isinstance(report, dict) else {"child_failed": "invalid results"}


def _main():
    nonce_file, module_path, raw_payload = sys.argv[1], sys.argv[2], sys.argv[3]
    del sys.argv[1:]
    with open(nonce_file, encoding="ascii") as handle:
        nonce = handle.read().strip()
    os.unlink(nonce_file)
    payload = json.loads(raw_payload)

    def emit(text):
        sys.stdout.write("\n" + nonce + " " + text + "\n")
        sys.stdout.flush()

    if not _isolate():
        emit("ISOLATION_UNAVAILABLE")
        return
    # The checker has started, read its input and isolated itself; anything
    # that fails after this point happens while loading or calling the candidate.
    emit("READY")
    emit("REPORT " + json.dumps(_run_child(module_path, payload)))

_main()
'''
DRIVER_SOURCE = _DRIVER_TEMPLATE.replace("__CHILD_SOURCE__", repr(CHILD_SOURCE))

# Runs a script as __main__ like `python3 file.py`. argv: <nonce file> <path>.
# Writes RUN_START to stderr, then forgets the nonce before running the file.
LAUNCHER_SOURCE = r'''
import os, runpy, sys
_nonce_file, _path = sys.argv[1], sys.argv[2]
with open(_nonce_file, encoding="ascii") as _handle:
    _nonce = _handle.read().strip()
os.unlink(_nonce_file)
sys.stderr.write(_nonce + " RUN_START\n")
sys.stderr.flush()
del _nonce, _handle, _nonce_file
sys.argv = [_path]
runpy.run_path(_path, run_name="__main__")
'''

# /bin/sh harnesses. Arguments after the script: $0="sh", $1=nonce, then the
# rest. The nonce is never exported and never passed on a candidate's argv.

# Python: announce the harness, stash the nonce in a private temp file for the
# Python process ($F; deleted by it before the candidate is loaded), and exec.
# Markers go to stdout for python_cases (ordered with the report) and to
# stderr for python_stdout (stdout belongs to the candidate).
_PY_HARNESS = (
    'M="$1"; shift; '
    'echo "$M HARNESS_START"{redirect}; '
    'F=$(mktemp) || exit 0; '
    'printf "%s" "$M" > "$F" || exit 0; '
    'S="$1"; shift; '
    'exec python3 -I -c "$S" "$F" "$@"'
)

# C++: preflight with a harness-written probe, then build the candidate
# (cpp_cases: with $3 set, a generated test harness that #includes the
# candidate with its own main renamed is built instead; it holds only the
# inputs, never the expected values)
# (sanitizers; on failure a plain full compile+link decides whose fault it is),
# then exec the candidate. The candidate never runs before RUN_START. All build
# products live in a private per-run directory ($D).
_CPP_HARNESS = r'''M="$1"; SRC="$2"; H="$3"
echo "$M HARNESS_START" >&2
command -v g++ >/dev/null 2>&1 || { echo "$M TOOLCHAIN_MISSING" >&2; exit 0; }
D=$(mktemp -d) || exit 0
if [ -n "$H" ]; then
  { printf '#define main agentdbg_candidate_main\n#include "%s"\n#undef main\n' "$SRC"; printf '%s\n' "$H"; } \
    > "$D/validation_harness.cpp" || exit 0
  SRC="$D/validation_harness.cpp"
fi
printf 'int main() { volatile int a[2] = {0, 1}; return a[0]; }\n' > "$D/validation_probe.cpp"
g++ -fsanitize=address,undefined -o "$D/validation_probe" "$D/validation_probe.cpp" \
  || { echo "$M SANITIZER_BUILD_UNSUPPORTED" >&2; exit 0; }
ASAN_OPTIONS=detect_leaks=0 "$D/validation_probe" \
  || { echo "$M SANITIZER_RUNTIME_UNAVAILABLE" >&2; exit 0; }
echo "$M CANDIDATE_BUILD_START" >&2
if ! g++ -w -fsanitize=address,undefined -fno-omit-frame-pointer -o "$D/validation_exec" "$SRC"; then
  if g++ -w -o "$D/validation_plain" "$SRC"; then echo "$M CANDIDATE_SANITIZER_BUILD_FAILED" >&2
  else echo "$M CANDIDATE_BUILD_FAILED" >&2; fi
  exit 0
fi
rm -f "$D/validation_harness.cpp"
echo "$M RUN_START" >&2
export ASAN_OPTIONS=detect_leaks=0:detect_stack_use_after_return=1
export UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=0
exec "$D/validation_exec"
'''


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


def decode(o: Any) -> Any:
    """Inverse of encode() for the value types it describes.

    Input comes from the candidate's process, so anything malformed raises
    ValueError (treated as a mismatch, never as a pass).
    """
    if not isinstance(o, dict):
        raise ValueError("not an encoded value")
    kind, value = o.get("t"), o.get("v")
    if kind == "none":
        return None
    if kind == "bool" and isinstance(value, bool):
        return value
    if kind == "int" and isinstance(value, str):
        return int(value)
    if kind == "float" and isinstance(value, str):
        return float(value)
    if kind == "str" and isinstance(value, str):
        return value
    if kind in ("tuple", "list") and isinstance(value, list):
        items = [decode(item) for item in value]
        return tuple(items) if kind == "tuple" else items
    if kind == "dict" and isinstance(value, list):
        result = {}
        for pair in value:
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError("bad dict item")
            result[decode(pair[0])] = decode(pair[1])
        return result
    raise ValueError(f"cannot decode {kind!r}")


def _python_eq(encoded_actual: Any, expected: Any, abs_tol: Optional[float]) -> bool:
    """Compare like an imported test's assert: `==`, or `abs(actual - expected) < tol`."""
    try:
        actual = decode(encoded_actual)
        if abs_tol is not None:
            return bool(abs(actual - expected) < abs_tol)
        return bool(actual == expected)
    except Exception:  # undecodable, unhashable, non-numeric under tolerance, ...
        return False


def _json_same(actual: Any, expected: Any) -> bool:
    """Structural equality that keeps bool, int and float apart (C++ results)."""
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(_json_same(a, e) for a, e in zip(actual, expected))
    return actual == expected


# Printing helpers for the generated C++ test harness: results are written as
# JSON (bool, integers, floating point with 17 significant digits, strings,
# nested vectors). Non-finite floats print as null.
_CPP_PUT_SOURCE = r'''#include <cstdio>
#include <string>
#include <vector>
namespace agentdbg_harness {
inline void put(bool v) { std::fputs(v ? "true" : "false", stdout); }
inline void put(int v) { std::printf("%d", v); }
inline void put(long v) { std::printf("%ld", v); }
inline void put(long long v) { std::printf("%lld", v); }
inline void put(unsigned v) { std::printf("%u", v); }
inline void put(unsigned long v) { std::printf("%lu", v); }
inline void put(unsigned long long v) { std::printf("%llu", v); }
inline void put(double v) {
    if (v != v || v - v != 0) std::fputs("null", stdout); else std::printf("%.17g", v);
}
inline void put(float v) { put(static_cast<double>(v)); }
inline void put(const std::string& s) {
    std::fputc('"', stdout);
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { std::fputc('\\', stdout); std::fputc(c, stdout); }
        else if (c < 0x20) std::printf("\\u%04x", c);
        else std::fputc(c, stdout);
    }
    std::fputc('"', stdout);
}
inline void put(const char* s) { put(std::string(s)); }
template <typename T> void put(const std::vector<T>& v);
template <typename T> void put(const std::vector<T>& v) {
    std::fputc('[', stdout);
    bool first = true;
    for (const auto& item : v) { if (!first) std::fputc(',', stdout); first = false; put(item); }
    std::fputc(']', stdout);
}
}  // namespace agentdbg_harness
'''


def cpp_cases_harness(calls: List[str], token: str) -> str:
    """Test harness for cpp_cases: calls the candidate's function on each input
    and prints "<token> CASE <i> <json>" lines, then "<token> DONE <n>".

    Contains the inputs (the call expressions) and a per-run token, never the
    expected values. The sandbox harness prepends the #include of the candidate
    with its main() renamed. Each result line is surrounded by newlines so
    candidate output without a trailing newline cannot run into it.
    """
    body = []
    for index, call in enumerate(calls):
        body.append(
            f"    {{ auto agentdbg_result = {call};\n"
            f"      std::fputs(\"\\n{token} CASE {index} \", stdout);\n"
            f"      agentdbg_harness::put(agentdbg_result); std::fputs(\"\\n\", stdout); std::fflush(stdout); }}"
        )
    body.append(f"    std::fputs(\"\\n{token} DONE {len(calls)}\\n\", stdout); std::fflush(stdout);")
    return _CPP_PUT_SOURCE + "int main() {\n" + "\n".join(body) + "\n    return 0;\n}\n"


def _cpp_case_results(stdout: str, token: str, count: int) -> Optional[List[Any]]:
    """Results printed by the harness, or None if any are missing or garbled."""
    results: Dict[int, Any] = {}
    done = False
    case_prefix, done_line = f"{token} CASE ", f"{token} DONE {count}"
    for raw in stdout.splitlines():
        line = raw.rstrip("\r")
        if line == done_line:
            done = True
        elif line.startswith(case_prefix):
            index_text, _, value_text = line[len(case_prefix):].partition(" ")
            try:
                index = int(index_text)
                value = json.loads(value_text)
            except ValueError:
                return None
            if index in results or not 0 <= index < count:
                return None
            results[index] = value
    if not done or len(results) != count:
        return None
    return [results[i] for i in range(count)]


def _tail(text: str, limit: int = 300) -> str:
    return " ".join((text or "").split())[-limit:]


def _unavailable(detail: str) -> ValidationResult:
    return ValidationResult(False, VALIDATION_UNAVAILABLE, detail)


def _trusted_markers(text: str, nonce: str, allowed: frozenset, final: frozenset) -> List[str]:
    """Leading phase markers written by the harness.

    Only exact "<nonce> <NAME>" lines with a known NAME count; lines with
    another nonce, extra text or leading spaces are ignored. Scanning stops at
    the first marker in `final` (e.g. RUN_START): anything after it may come
    from the candidate and is never trusted.
    """
    found: List[str] = []
    prefix = nonce + " "
    for raw in text.splitlines():
        line = raw.rstrip("\r")
        if not line.startswith(prefix):
            continue
        name = line[len(prefix):]
        if name not in allowed:
            continue
        found.append(name)
        if name in final:
            break
    return found


def _text_after_marker(text: str, nonce: str, name: str) -> str:
    lines = text.splitlines()
    for index, raw in enumerate(lines):
        if raw.rstrip("\r") == f"{nonce} {name}":
            return "\n".join(lines[index + 1:])
    return ""


def _extract_report(stdout: str, nonce: str) -> Optional[Dict[str, Any]]:
    prefix = f"{nonce} {_REPORT} "
    for raw in reversed(stdout.splitlines()):
        line = raw.rstrip("\r")
        if line.startswith(prefix):
            try:
                report = json.loads(line[len(prefix):])
            except json.JSONDecodeError:
                return None
            return report if isinstance(report, dict) else None
    return None


def _not_started(run: SandboxRun) -> ValidationResult:
    if run.timed_out:
        return _unavailable("timed out before the validation harness started")
    return _unavailable(f"validation harness did not start (exit code {run.exit_code}): {_tail(run.stderr)}")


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

    def _run(self, host_file: Path, command: list) -> SandboxRun:
        if self._executor is None:
            from core.sandbox.docker_engine import DockerSandboxWrapper

            self._executor = DockerSandboxWrapper().run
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
            if kind == "cpp_cases":
                return self._cpp_cases(candidate)
            return _unavailable(f"unknown validation kind {kind!r}")
        except Exception as exc:
            return _unavailable(f"validator error: {type(exc).__name__}: {exc}")
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    def _python_cases(self, candidate: Path) -> ValidationResult:
        cases = self._spec["cases"]
        inputs = [ast.literal_eval(case["args"]) for case in cases]
        nonce = secrets.token_hex(16)
        payload = json.dumps({"function": self._spec["function"], "cases": inputs})
        run = self._run(candidate, [
            "/bin/sh", "-c", _PY_HARNESS.format(redirect=""), "sh", nonce,
            DRIVER_SOURCE, f"{_CONTAINER_DIR}/{candidate.name}", payload,
        ])
        if run.error is not None:
            return _unavailable(f"sandbox error: {run.error}")
        markers = _trusted_markers(run.stdout, nonce, frozenset({HARNESS_START, ISOLATION_UNAVAILABLE, READY}),
                                   frozenset({ISOLATION_UNAVAILABLE, READY}))
        if not markers or markers[0] != HARNESS_START:
            return _not_started(run)
        if markers[-1] == ISOLATION_UNAVAILABLE:
            return _unavailable("the checker could not isolate itself from the candidate "
                                "(running as root, or prctl(PR_SET_DUMPABLE) unavailable)")
        if markers[-1] != READY:
            # The Python checker never got as far as reading its input (e.g.
            # no Python in the image): not the candidate's fault.
            if run.timed_out:
                return _unavailable("timed out before the checker started")
            return _unavailable(f"checker did not start (exit code {run.exit_code}): {_tail(run.stderr)}")
        if run.timed_out:
            return ValidationResult(False, VALIDATION_TIMEOUT)

        report = _extract_report(run.stdout, nonce)
        # child_failed: the candidate's process died, stalled the results pipe,
        # or sent oversized/invalid results. Fail safe: no verdict in its favour.
        if report is None or "import_error" in report or "child_failed" in report:
            return ValidationResult(False, BEHAVIOUR_MISMATCH)
        if report.get("entry") == "missing":
            return ValidationResult(False, MISSING_ENTRY_POINT)
        results = report.get("results")
        if not isinstance(results, list) or len(results) != len(cases):
            return ValidationResult(False, BEHAVIOUR_MISMATCH)

        compare = self._spec.get("compare")
        float_tolerance = compare == "float"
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
            if compare == "python_eq":
                # Python `==` semantics (or abs(actual - expected) < abs_tol),
                # mirroring an imported test's assert.
                if not _python_eq(result.get("returned"), ast.literal_eval(case["return"]), case.get("abs_tol")):
                    return ValidationResult(False, BEHAVIOUR_MISMATCH)
                continue
            expected = encode(ast.literal_eval(case["return"]))
            if not _values_equal(result.get("returned"), expected, float_tolerance):
                return ValidationResult(False, BEHAVIOUR_MISMATCH)
        return ValidationResult(True)

    def _python_stdout(self, candidate: Path) -> ValidationResult:
        nonce = secrets.token_hex(16)
        run = self._run(candidate, [
            "/bin/sh", "-c", _PY_HARNESS.format(redirect=" >&2"), "sh", nonce,
            LAUNCHER_SOURCE, f"{_CONTAINER_DIR}/{candidate.name}",
        ])
        if run.error is not None:
            return _unavailable(f"sandbox error: {run.error}")
        markers = _trusted_markers(run.stderr, nonce, frozenset({HARNESS_START, RUN_START}), frozenset({RUN_START}))
        if not markers or markers[0] != HARNESS_START:
            return _not_started(run)
        if markers[-1] != RUN_START:
            if run.timed_out:
                return _unavailable("timed out before the candidate started")
            return _unavailable(f"python launcher did not start (exit code {run.exit_code}): {_tail(run.stderr)}")
        if run.timed_out:
            return ValidationResult(False, VALIDATION_TIMEOUT)
        if run.exit_code != 0:
            return ValidationResult(False, BEHAVIOUR_MISMATCH)
        if normalize_stdout(run.stdout) != normalize_stdout(self._spec["expected_stdout"]):
            return ValidationResult(False, BEHAVIOUR_MISMATCH)
        return ValidationResult(True)

    def _cpp_stdout(self, candidate: Path) -> ValidationResult:
        nonce = secrets.token_hex(16)
        run = self._run(candidate, ["/bin/sh", "-c", _CPP_HARNESS, "sh", nonce, f"{_CONTAINER_DIR}/{candidate.name}"])
        early = self._cpp_until_run(run, nonce)
        if early is not None:
            return early
        if normalize_stdout(run.stdout) != normalize_stdout(self._spec["expected_stdout"]):
            return ValidationResult(False, BEHAVIOUR_MISMATCH)
        return ValidationResult(True)

    def _cpp_cases(self, candidate: Path) -> ValidationResult:
        cases = self._spec["cases"]
        nonce, token = secrets.token_hex(16), secrets.token_hex(16)
        harness = cpp_cases_harness([case["call"] for case in cases], token)
        run = self._run(candidate, ["/bin/sh", "-c", _CPP_HARNESS, "sh", nonce,
                                    f"{_CONTAINER_DIR}/{candidate.name}", harness])
        early = self._cpp_until_run(run, nonce)
        if early is not None:
            return early
        results = _cpp_case_results(run.stdout, token, len(cases))
        if results is None:
            return ValidationResult(False, BEHAVIOUR_MISMATCH)
        for case, actual in zip(cases, results):
            expected, tol = case["expected"], case.get("abs_tol")
            if tol is not None:
                ok = (isinstance(actual, (int, float)) and not isinstance(actual, bool)
                      and abs(actual - expected) < tol)
            else:
                ok = _json_same(actual, expected)
            if not ok:
                return ValidationResult(False, BEHAVIOUR_MISMATCH)
        return ValidationResult(True)

    def _cpp_until_run(self, run: SandboxRun, nonce: str) -> Optional[ValidationResult]:
        """Verdict for a C++ run that did not complete normally, else None.

        Shared by cpp_stdout and cpp_cases: everything up to and including
        the candidate's exit status; the caller then checks its output.
        """
        if run.error is not None:
            return _unavailable(f"sandbox error: {run.error}")
        markers = _trusted_markers(run.stderr, nonce, _CPP_MARKERS, _CPP_FINAL)
        if not markers or markers[0] != HARNESS_START:
            return _not_started(run)
        phase = markers[-1]

        if phase in _PREFLIGHT_FAILURES:
            return _unavailable(f"{_PREFLIGHT_FAILURES[phase]}: {_tail(run.stderr)}")
        if phase in (CANDIDATE_BUILD_FAILED, CANDIDATE_SANITIZER_BUILD_FAILED):
            # The probe proved the toolchain works, so a failing build is the
            # candidate's: compile/link errors, or code that refuses sanitizers.
            return ValidationResult(False, BEHAVIOUR_MISMATCH)
        if phase == CANDIDATE_BUILD_START:
            if run.timed_out:
                return ValidationResult(False, VALIDATION_TIMEOUT)    # candidate build too slow
            return _unavailable(f"harness stopped during the candidate build: {_tail(run.stderr)}")
        if phase == HARNESS_START:
            if run.timed_out:
                return _unavailable("timed out during the sanitizer preflight")
            return _unavailable(f"harness stopped during the sanitizer preflight: {_tail(run.stderr)}")

        # phase == RUN_START: the candidate ran; only now is the exit code its own.
        if run.timed_out:
            return ValidationResult(False, VALIDATION_TIMEOUT)
        after_start = _text_after_marker(run.stderr, nonce, RUN_START)
        if "Sanitizer" in after_start or "runtime error:" in after_start:
            return ValidationResult(False, MEMORY_ERROR)
        if run.exit_code != 0:
            return ValidationResult(False, BEHAVIOUR_MISMATCH)
        return None
