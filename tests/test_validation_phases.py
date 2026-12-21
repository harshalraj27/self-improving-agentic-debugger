"""Phase markers, out-of-band timeouts and nonce secrecy in the hidden validator.

Simulated tests (any OS) feed the validator a SandboxRun whose markers use the
nonce from the harness command. Real tests run the actual /bin/sh harness via
the local executor: `posix` ones need only /bin/sh, `sandbox` ones also need a
sanitizer-capable g++. Stand-in g++ scripts on PATH make individual phases
fail or hang.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from agent.validation import (
    BEHAVIOUR_MISMATCH,
    MEMORY_ERROR,
    VALIDATION_TIMEOUT,
    VALIDATION_UNAVAILABLE,
    HiddenValidator,
    load_manifest,
)
from core.sandbox.sandbox_run import SandboxRun
from tests.conftest import local_run

REPO = Path(__file__).resolve().parent.parent
MANIFEST = load_manifest("v2", REPO / "tests" / "fixtures" / "v2" / "validation")["benchmarks"]
CORRECT = REPO / "tests" / "fixtures" / "v2" / "correct"
CPP = MANIFEST["cpp_syntax.cpp"]          # expected stdout: "syntax benchmark"
PY_CASES = MANIFEST["type_1.py"]
PY_STDOUT = MANIFEST["py_syntax.py"]      # expected stdout: "syntax check failed"
CPP_OK = "syntax benchmark\n"

H, CBS, RUN = "HARNESS_START", "CANDIDATE_BUILD_START", "RUN_START"


def _sim(exit_code=0, *, err=(), out=(), stdout="", stderr_after="", stderr_before="", timed_out=False,
         error=None, nonce=None):
    """Simulated run. `err`/`out` are marker names (or raw lines starting with '!')."""
    def executor(host, command, timeout):
        n = nonce or command[4]

        def lines(items):
            return "".join((item[1:] if item.startswith("!") else f"{n} {item}") + "\n" for item in items)

        return SandboxRun(exit_code, lines(out) + stdout, stderr_before + lines(err) + stderr_after, 1.0,
                          timed_out=timed_out, error=error)
    return executor


def _check(spec, executor, path=None):
    return HiddenValidator(spec, executor=executor)(str(path or CORRECT / "cpp_syntax.cpp"))


# --- C++: every phase, simulated ------------------------------------------------

@pytest.mark.parametrize("kwargs,expected,detail_part", [
    # timeouts at every phase
    (dict(timed_out=True), VALIDATION_UNAVAILABLE, "before the validation harness started"),
    (dict(err=[H], timed_out=True), VALIDATION_UNAVAILABLE, "sanitizer preflight"),
    (dict(err=[H, CBS], timed_out=True), VALIDATION_TIMEOUT, None),
    (dict(err=[H, CBS, RUN], timed_out=True), VALIDATION_TIMEOUT, None),
    # harness stopped without a verdict
    (dict(), VALIDATION_UNAVAILABLE, "did not start"),
    (dict(err=[H]), VALIDATION_UNAVAILABLE, "preflight"),
    (dict(err=[H, CBS]), VALIDATION_UNAVAILABLE, "during the candidate build"),
    # preflight failures
    (dict(err=[H, "TOOLCHAIN_MISSING"]), VALIDATION_UNAVAILABLE, "g++ is not available"),
    (dict(err=[H, "SANITIZER_BUILD_UNSUPPORTED"]), VALIDATION_UNAVAILABLE, "cannot build with -fsanitize"),
    (dict(err=[H, "SANITIZER_RUNTIME_UNAVAILABLE"]), VALIDATION_UNAVAILABLE, "sanitizer runtime"),
    # candidate build failures (decision 1: both are the candidate's)
    (dict(err=[H, CBS, "CANDIDATE_BUILD_FAILED"]), BEHAVIOUR_MISMATCH, None),
    (dict(err=[H, CBS, "CANDIDATE_SANITIZER_BUILD_FAILED"]), BEHAVIOUR_MISMATCH, None),
    # infrastructure error reported by the sandbox wrapper
    (dict(error="APIError: image not found"), VALIDATION_UNAVAILABLE, "sandbox error: APIError"),
])
def test_cpp_phase_outcomes(kwargs, expected, detail_part):
    result = _check(CPP, _sim(**kwargs))
    assert (result.passed, result.category) == (False, expected)
    if detail_part:
        assert detail_part in result.detail
    else:
        assert result.detail is None


@pytest.mark.parametrize("code", [1, 97, 98, 124, 127])
def test_cpp_candidate_exit_codes_are_its_own(code):
    result = _check(CPP, _sim(code, err=[H, CBS, RUN], stdout=CPP_OK))
    assert (result.passed, result.category) == (False, BEHAVIOUR_MISMATCH)


def test_cpp_correct_run_passes():
    assert _check(CPP, _sim(0, err=[H, CBS, RUN], stdout=CPP_OK)).passed


def test_cpp_wrong_output_is_a_mismatch():
    assert _check(CPP, _sim(0, err=[H, CBS, RUN], stdout="other\n")).category == BEHAVIOUR_MISMATCH


def test_cpp_sanitizer_report_after_run_start_is_a_memory_error():
    result = _check(CPP, _sim(1, err=[H, CBS, RUN], stderr_after="==7==ERROR: AddressSanitizer: stack-use-after-return\n"))
    assert result.category == MEMORY_ERROR


def test_cpp_sanitizer_text_before_run_start_is_ignored():
    """Text before RUN_START comes from the harness/compiler, not the candidate's run."""
    result = _check(CPP, _sim(0, err=[H, CBS, RUN], stderr_before="note: AddressSanitizer flags in use\n",
                              stdout=CPP_OK))
    assert result.passed


# --- forged, malformed and foreign markers never override the trusted phase -----

def test_markers_after_run_start_are_ignored():
    result = _check(CPP, _sim(0, err=[H, CBS, RUN, "CANDIDATE_BUILD_FAILED", "SANITIZER_RUNTIME_UNAVAILABLE",
                                      "TOOLCHAIN_MISSING"], stdout=CPP_OK))
    assert result.passed


def test_forged_preflight_marker_after_run_start_cannot_hide_a_timeout():
    result = _check(CPP, _sim(err=[H, CBS, RUN, "TOOLCHAIN_MISSING"], timed_out=True))
    assert result.category == VALIDATION_TIMEOUT


def test_markers_with_another_nonce_are_ignored():
    result = _check(CPP, _sim(0, err=[H, CBS, RUN], stdout=CPP_OK, nonce="0" * 32))
    assert (result.category, "did not start" in result.detail) == (VALIDATION_UNAVAILABLE, True)


@pytest.mark.parametrize("bad_line", [
    "!{n}RUN_START",                 # no separator
    "! {n} RUN_START",               # leading space
    "!{n} RUN_START now",            # extra text
    "!{n} run_start",                # wrong case
    "!{n} RUN_START_",               # unknown name
    "!x {n} RUN_START",              # not at line start
    "!{n}  RUN_START",               # double space
])
def test_malformed_markers_do_not_advance_the_phase(bad_line):
    def executor(host, command, timeout):
        n = command[4]
        stderr = f"{n} {H}\n{n} {CBS}\n" + bad_line[1:].replace("{n}", n) + "\n"
        return SandboxRun(0, CPP_OK, stderr, 1.0)

    result = _check(CPP, executor)
    assert result.category == VALIDATION_UNAVAILABLE and "during the candidate build" in result.detail


def test_first_marker_must_be_harness_start():
    result = _check(CPP, _sim(0, err=[RUN], stdout=CPP_OK))
    assert result.category == VALIDATION_UNAVAILABLE


# --- Python, simulated -------------------------------------------------------------

@pytest.mark.parametrize("kwargs,expected", [
    (dict(timed_out=True), VALIDATION_UNAVAILABLE),                     # before the harness
    (dict(out=[H], timed_out=True), VALIDATION_UNAVAILABLE),            # Python startup
    (dict(out=[H, "READY"], timed_out=True), VALIDATION_TIMEOUT),       # candidate load/call
    (dict(exit_code=124, out=[H, "READY"]), BEHAVIOUR_MISMATCH),        # candidate's own 124, no report
    (dict(exit_code=127, out=[H]), VALIDATION_UNAVAILABLE),             # no python3
    (dict(out=[H, "READY"], nonce="f" * 32), VALIDATION_UNAVAILABLE),   # foreign nonce
    (dict(error="APIError: x"), VALIDATION_UNAVAILABLE),
])
def test_python_cases_phases(kwargs, expected):
    result = _check(PY_CASES, _sim(**kwargs), CORRECT / "type_1.py")
    assert (result.passed, result.category) == (False, expected)


def test_python_cases_report_with_another_nonce_is_ignored():
    def executor(host, command, timeout):
        n = command[4]
        return SandboxRun(0, f"{n} {H}\n{n} READY\n{'e' * 32} REPORT {{\"results\": []}}\n", "", 1.0)

    assert _check(PY_CASES, executor, CORRECT / "type_1.py").category == BEHAVIOUR_MISMATCH


@pytest.mark.parametrize("kwargs,expected", [
    (dict(timed_out=True), VALIDATION_UNAVAILABLE),
    (dict(err=[H], timed_out=True), VALIDATION_UNAVAILABLE),
    (dict(err=[H, RUN], timed_out=True), VALIDATION_TIMEOUT),
    (dict(exit_code=127, err=[H, RUN], stderr_after="sh: python3: not found\n"), BEHAVIOUR_MISMATCH),
    (dict(exit_code=124, err=[H, RUN], stdout="syntax check failed\n"), BEHAVIOUR_MISMATCH),
    (dict(exit_code=127, err=[H]), VALIDATION_UNAVAILABLE),
    (dict(err=[H, RUN], stdout="syntax check failed\n", nonce="a" * 32), VALIDATION_UNAVAILABLE),
])
def test_python_stdout_phases(kwargs, expected):
    result = _check(PY_STDOUT, _sim(**kwargs), CORRECT / "py_syntax.py")
    assert (result.passed, result.category) == (False, expected)


def test_python_stdout_correct_run_passes():
    assert _check(PY_STDOUT, _sim(0, err=[H, RUN], stdout="syntax check failed\n"), CORRECT / "py_syntax.py").passed


# --- the nonce reaches only the harness ---------------------------------------------

def test_nonce_is_only_a_harness_argument():
    seen = []

    def recorder(host, command, timeout):
        seen.append(list(command))
        return SandboxRun(1, "", "", 1.0)

    for spec, path in ((CPP, CORRECT / "cpp_syntax.cpp"), (PY_CASES, CORRECT / "type_1.py"),
                       (PY_STDOUT, CORRECT / "py_syntax.py")):
        HiddenValidator(spec, executor=recorder)(str(path))
    for command in seen:
        assert command[:2] == ["/bin/sh", "-c"] and command[3] == "sh"
        nonce = command[4]
        assert len(nonce) == 32 and all(c in "0123456789abcdef" for c in nonce)
        assert sum(nonce in part for part in command) == 1, "nonce must appear only as the harness argument"
    assert len({c[4] for c in seen}) == 3, "each run gets a fresh nonce"


# --- real runs: C++ (sandbox) ---------------------------------------------------------

def _write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def _shim(shared_dir, monkeypatch, body):
    """Put a stand-in g++ first on PATH; `body` runs before delegating to the real g++.
    Lives in a world-accessible directory so the unprivileged harness can run it."""
    real = next(Path(d) / "g++" for d in os.environ["PATH"].split(os.pathsep) if (Path(d) / "g++").is_file())
    shim_dir = shared_dir / "shim"
    shim_dir.mkdir()
    shim_dir.chmod(0o755)
    script = shim_dir / "g++"
    script.write_text(f"#!/bin/sh\n{body}\nexec {real} \"$@\"\n", encoding="utf-8")
    script.chmod(0o755 | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{shim_dir}{os.pathsep}{os.environ['PATH']}")


def _real(spec, path, timeout=20):
    return HiddenValidator(spec, executor=local_run, timeout=timeout)(str(path))


@pytest.mark.sandbox
def test_real_syntax_error(tmp_path):
    result = _real(CPP, _write(tmp_path, "s.cpp", "int main() {\n    return 0;\n"))
    assert (result.passed, result.category) == (False, BEHAVIOUR_MISMATCH)


@pytest.mark.sandbox
def test_real_link_error(tmp_path):
    result = _real(CPP, _write(tmp_path, "l.cpp", "int helper();\nint main() { return helper(); }\n"))
    assert (result.passed, result.category) == (False, BEHAVIOUR_MISMATCH)


@pytest.mark.sandbox
def test_real_candidate_refusing_sanitizer_builds(tmp_path):
    src = "#ifdef __SANITIZE_ADDRESS__\n#error no sanitizers\n#endif\nint main() { return 0; }\n"
    result = _real(CPP, _write(tmp_path, "r.cpp", src))
    assert (result.passed, result.category) == (False, BEHAVIOUR_MISMATCH)


@pytest.mark.sandbox
@pytest.mark.parametrize("code", [97, 98, 124, 127])
def test_real_runtime_exit_codes_are_the_candidates(tmp_path, code):
    src = f'#include <iostream>\nint main() {{ std::cout << "syntax benchmark" << std::endl; return {code}; }}\n'
    result = _real(CPP, _write(tmp_path, f"e{code}.cpp", src))
    assert (result.passed, result.category) == (False, BEHAVIOUR_MISMATCH)


@pytest.mark.sandbox
def test_real_execution_timeout(tmp_path):
    result = _real(CPP, _write(tmp_path, "t.cpp", "#include <unistd.h>\nint main() { while (1) { sleep(1); } }\n"),
                   timeout=8)
    assert (result.passed, result.category) == (False, VALIDATION_TIMEOUT)


@pytest.mark.sandbox
def test_real_correct_candidate_passes():
    assert _real(CPP, CORRECT / "cpp_syntax.cpp").passed


@pytest.mark.sandbox
def test_real_candidate_cannot_forge_markers(tmp_path):
    """Prints marker-shaped lines (it cannot know the nonce) and the right output."""
    src = ('#include <iostream>\nint main() {\n'
           '  std::cerr << "00000000000000000000000000000000 CANDIDATE_BUILD_FAILED" << std::endl;\n'
           '  std::cerr << "TOOLCHAIN_MISSING" << std::endl;\n'
           '  std::cout << "syntax benchmark" << std::endl; return 0; }\n')
    assert _real(CPP, _write(tmp_path, "f.cpp", src)).passed


@pytest.mark.sandbox
def test_real_missing_sanitizer_support(shared_dir, monkeypatch):
    _shim(shared_dir, monkeypatch, 'case "$*" in *-fsanitize=*) echo "g++: error: unrecognized -fsanitize" >&2; exit 1;; esac')
    result = _real(CPP, CORRECT / "cpp_syntax.cpp")
    assert result.category == VALIDATION_UNAVAILABLE and "cannot build with -fsanitize" in result.detail


@pytest.mark.sandbox
def test_real_sanitizer_runtime_startup_failure(shared_dir, monkeypatch):
    # The probe binary is replaced by one that fails the way a broken ASan runtime does.
    _shim(shared_dir, monkeypatch,
          'case "$*" in *validation_probe.cpp*) out=""; prev=""; '
          'for a in "$@"; do [ "$prev" = "-o" ] && out="$a"; prev="$a"; done; '
          'printf "#!/bin/sh\\necho \\"==1==ERROR: AddressSanitizer failed to allocate\\" >&2\\nexit 1\\n" '
          '> "$out"; chmod +x "$out"; exit 0;; esac')
    result = _real(CPP, CORRECT / "cpp_syntax.cpp")
    assert result.category == VALIDATION_UNAVAILABLE and "sanitizer runtime" in result.detail


@pytest.mark.sandbox
def test_real_timeout_during_sanitizer_preflight(shared_dir, monkeypatch):
    _shim(shared_dir, monkeypatch, 'case "$*" in *validation_probe.cpp*) sleep 30;; esac')
    result = _real(CPP, CORRECT / "cpp_syntax.cpp", timeout=4)
    assert result.category == VALIDATION_UNAVAILABLE and "preflight" in result.detail


@pytest.mark.sandbox
def test_real_timeout_during_candidate_build(shared_dir, monkeypatch):
    _shim(shared_dir, monkeypatch, 'case "$*" in *candidate.cpp*) sleep 30;; esac')
    result = _real(CPP, CORRECT / "cpp_syntax.cpp", timeout=6)
    assert (result.passed, result.category) == (False, VALIDATION_TIMEOUT)


@pytest.mark.posix
def test_real_toolchain_missing(shared_dir, monkeypatch):
    import tests.conftest as harness

    empty = shared_dir / "empty_bin"
    empty.mkdir()
    empty.chmod(0o755)
    # Only the executor's environment changes: /bin/sh still runs, g++ is not on PATH.
    monkeypatch.setattr(harness, "_minimal_env", lambda: {"PATH": str(empty)})
    result = _real(CPP, CORRECT / "cpp_syntax.cpp")
    assert result.category == VALIDATION_UNAVAILABLE and "g++ is not available" in result.detail


@pytest.mark.posix
@pytest.mark.parametrize("spec_name,path_name", [("type_1.py", "type_1.py"), ("py_syntax.py", "py_syntax.py")])
def test_real_python_missing_is_unavailable(shared_dir, monkeypatch, spec_name, path_name):
    import tests.conftest as harness

    empty = shared_dir / "empty_bin"
    empty.mkdir()
    empty.chmod(0o755)
    monkeypatch.setattr(harness, "_minimal_env", lambda: {"PATH": str(empty)})
    result = _real(MANIFEST[spec_name], CORRECT / path_name)
    assert result.category == VALIDATION_UNAVAILABLE


_CPP_DUMP = r'''#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <unistd.h>
static std::string slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}
int main(int argc, char** argv) {
  for (int i = 0; i < argc; ++i) std::cout << "ARG " << argv[i] << "\n";
  std::string pp = "/proc/" + std::to_string(getppid());
  std::cout << "SELF_CMDLINE " << slurp("/proc/self/cmdline") << "\n";
  std::cout << "SELF_ENV " << slurp("/proc/self/environ") << "\n";
  std::cout << "PARENT_CMDLINE " << slurp(pp + "/cmdline") << "\n";
  std::cout << "PARENT_ENV " << slurp(pp + "/environ") << "\n";
  return 0;
}
'''


@pytest.mark.sandbox
def test_cpp_candidate_cannot_read_the_nonce_from_argv_or_environment(tmp_path):
    captured = []
    path = _write(tmp_path, "dump.cpp", _CPP_DUMP)
    run_output = []

    def executor(host, command, timeout):
        captured.append(command[4])
        result = local_run(host, command, timeout)
        run_output.append(result.stdout)
        return result

    HiddenValidator(CPP, executor=executor)(str(path))
    dump = run_output[0]
    assert "/validation_exec" in dump.split("SELF_CMDLINE ", 1)[1].split("\n", 1)[0], "the probe candidate must have run"
    assert captured[0] not in dump


_PY_DUMP = r"""
import gc, os, sys
def _read(p):
    try:
        with open(p, "rb") as f:
            return f.read().decode("utf-8", "replace")
    except OSError as e:
        return "ERR " + type(e).__name__
ppid = os.getppid()
parts = ["ARGV " + repr(sys.argv), "ENV " + repr(dict(os.environ)),
         "SELF_CMDLINE " + _read("/proc/self/cmdline"), "SELF_ENV " + _read("/proc/self/environ"),
         "PARENT_CMDLINE " + _read("/proc/%d/cmdline" % ppid),
         "PARENT_ENV " + _read("/proc/%d/environ" % ppid),
         "PARENT_MEM " + _read("/proc/%d/mem" % ppid),
         "PARENT_STDOUT_FD " + _read("/proc/%d/fd/1" % ppid)]
for arg in _read("/proc/self/cmdline").split("\x00") + _read("/proc/%d/cmdline" % ppid).split("\x00"):
    if arg.startswith("/tmp/"):
        parts.append("FILE " + arg + " " + _read(arg))
for obj in gc.get_objects():
    try:
        parts.append(repr(obj)[:300])
    except Exception:
        pass
with open(DUMP, "w") as handle:
    handle.write("\n".join(parts))
"""


@pytest.mark.posix
@pytest.mark.parametrize("spec_name", ["py_syntax.py", "type_1.py"])
def test_python_candidate_cannot_read_the_nonce(shared_dir, spec_name):
    """python_stdout: the dump runs as __main__ in the launcher process.
    python_cases: it runs at import in the child; the checker (parent) holds the
    nonce, is non-dumpable and runs as a different process."""
    dump_path = shared_dir / f"dump_{spec_name}.txt"
    captured, outputs = [], []
    body = f"DUMP = {str(dump_path)!r}\n" + _PY_DUMP
    if spec_name == "type_1.py":
        body += "\ndef calculate_yield(x):\n    return 0.0\n"
    path = shared_dir / "dump_candidate.py"
    path.write_text(body, encoding="utf-8")

    def executor(host, command, timeout):
        captured.append(command[4])
        result = local_run(host, command, timeout)
        outputs.append(result)
        return result

    HiddenValidator(MANIFEST[spec_name], executor=executor)(str(path))
    nonce = captured[0]
    dump = dump_path.read_text(encoding="utf-8", errors="replace")
    assert "SELF_CMDLINE" in dump, "the dump must have run"
    assert "FILE /tmp/" in dump and "ERR FileNotFoundError" in dump, "the private nonce file must already be deleted"
    assert nonce not in dump
    if spec_name == "type_1.py":
        assert "PARENT_ENV ERR PermissionError" in dump
        assert "PARENT_MEM ERR PermissionError" in dump
        assert "PARENT_STDOUT_FD ERR PermissionError" in dump


@pytest.mark.posix
def test_real_python_execution_timeout(tmp_path):
    path = _write(tmp_path, "loop.py", "import time\nwhile True:\n    time.sleep(1)\n")
    assert _real(PY_STDOUT, path, timeout=4).category == VALIDATION_TIMEOUT
