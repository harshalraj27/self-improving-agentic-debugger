"""Retired benchmark suite v2: files, manifest, original failures, hidden-check verdicts.

Suite v3 (HumanEvalFix) replaced these 18 benchmarks in data/benchmarks. Their files
and manifest are kept under tests/fixtures/v2 because they exercise every
validator mode and failure category (python_stdout, cpp_stdout, MEMORY_ERROR, ...).

Validation runs through the local executor (tests/conftest.py), which has the
same contract as the Docker wrapper but is not a sandbox. C++ cases compile
with the real g++ AddressSanitizer/UBSan and carry the `sandbox` marker: they
run on Linux/WSL and are reported as skipped on hosts without /bin/sh or a
sanitizer-capable g++ (required with AGENTDBG_REQUIRE_SANDBOX_TESTS=1).
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

from agent.evaluate import check_manifest_coverage, read_suite_version, run_runner_regression
from agent.validation import (
    BEHAVIOUR_MISMATCH,
    MEMORY_ERROR,
    MISSING_ENTRY_POINT,
    VALIDATION_TIMEOUT,
    VALIDATION_UNAVAILABLE,
    HiddenValidator,
    load_manifest,
)
from tests.conftest import local_run

REPO = Path(__file__).resolve().parent.parent
BENCH = REPO / "tests" / "fixtures" / "v2" / "benchmarks"
FIX = REPO / "tests" / "fixtures" / "v2"
MANIFEST = load_manifest("v2", REPO / "tests" / "fixtures" / "v2" / "validation")["benchmarks"]

VALIDATED = sorted(n for n, s in MANIFEST.items() if s["category"] == "validated")
REGRESSION = sorted(n for n, s in MANIFEST.items() if s["category"] == "regression")


def _validate(name: str, path: Path, timeout: int = 10):
    return HiddenValidator(MANIFEST[name], executor=local_run, timeout=timeout)(str(path))


def _params(names, python_mark=pytest.mark.posix):
    """C++ cases need /bin/sh and a sanitizer-capable g++ (sandbox). Python
    validator cases go through the Linux validation harness (posix); Python
    runner-only cases (python_mark=None) run everywhere."""
    params = []
    for n in names:
        if n.endswith(".cpp"):
            params.append(pytest.param(n, marks=pytest.mark.sandbox))
        elif python_mark is not None:
            params.append(pytest.param(n, marks=python_mark))
        else:
            params.append(n)
    return params


# --- suite structure -------------------------------------------------------

def test_suite_version_is_v2():
    assert read_suite_version(BENCH) == "v2"


def test_manifest_covers_exactly_the_benchmark_files():
    files = sorted(list(BENCH.glob("*.py")) + list(BENCH.glob("*.cpp")))
    assert len(files) == 18
    check_manifest_coverage(load_manifest("v2", REPO / "tests" / "fixtures" / "v2" / "validation"), files)


def test_category_split_is_11_validated_and_7_regression():
    assert VALIDATED == sorted([
        "bound_1.py", "bound_3.cpp", "bound_4.cpp", "cpp_syntax.cpp", "py_syntax.py", "py_type_error.py",
        "timeout_01.py", "timeout_03.cpp", "type_03.cpp", "type_1.py", "type_2.py",
    ])
    assert REGRESSION == sorted([
        "bound_2.py", "cpp_runtime.cpp", "cpp_type_mismatch.cpp", "py_runtime_logic.py",
        "timeout_02.py", "timeout_04.cpp", "type_04.cpp",
    ])


def test_py_syntax_is_restored_byte_for_byte_from_bcc7cb3():
    digest = hashlib.sha256((BENCH / "py_syntax.py").read_bytes()).hexdigest()
    assert digest == "673cb711005618a2f1b8d1967312f3c753dd28e1697e019a92154f2167a23b75"


def test_hidden_specs_live_outside_the_benchmark_folder():
    assert not list(BENCH.rglob("*.json"))
    assert (REPO / "tests" / "fixtures" / "v2" / "validation" / "v2" / "manifest.json").is_file()


# --- visible programs still fail the way the originals did -----------------

@pytest.mark.parametrize("name,error", [
    ("bound_1.py", "KeyError"), ("type_1.py", "TypeError"), ("type_2.py", "TypeError"),
    ("py_syntax.py", "SyntaxError"),
])
def test_revised_python_benchmarks_reproduce_original_error(name, error):
    proc = subprocess.run([sys.executable, str(BENCH / name)], capture_output=True, text=True, timeout=10)
    assert proc.returncode != 0 and error in proc.stderr


def test_revised_timeout_01_still_hangs():
    with pytest.raises(subprocess.TimeoutExpired):
        subprocess.run([sys.executable, str(BENCH / "timeout_01.py")], capture_output=True, timeout=2)


# --- hidden-check verdicts ---------------------------------------------------

@pytest.mark.parametrize("name", _params(VALIDATED))
def test_reference_fix_passes(name):
    result = _validate(name, FIX / "correct" / name)
    assert result.passed, result.category


@pytest.mark.parametrize("name", _params(VALIDATED))
def test_unfixed_benchmark_fails_validation(name):
    result = _validate(name, BENCH / name, timeout=5)
    assert not result.passed
    # It must fail for a real reason: an unavailable validator is not evidence
    # that the unfixed program is wrong (this passed vacuously on Windows).
    assert result.category != VALIDATION_UNAVAILABLE, result.detail


WRONG = {
    "bound_1__or_none.py": BEHAVIOUR_MISMATCH,            # loses admin_level 0
    "bound_1__always_none.py": BEHAVIOUR_MISMATCH,
    "bound_1__inserts_default.py": BEHAVIOUR_MISMATCH,    # modifies the input
    "bound_1__v1_signature.py": MISSING_ENTRY_POINT,
    "type_1__hardcoded.py": BEHAVIOUR_MISMATCH,
    "type_1__sum_valid.py": BEHAVIOUR_MISMATCH,
    "type_1__swallow_invalid.py": BEHAVIOUR_MISMATCH,     # must raise ValueError
    "type_2__frozenset.py": BEHAVIOUR_MISMATCH,
    "type_2__str_key.py": BEHAVIOUR_MISMATCH,
    "type_2__per_token.py": BEHAVIOUR_MISMATCH,
    "type_2__sorted.py": BEHAVIOUR_MISMATCH,              # order must be kept
    "type_2__dedup.py": BEHAVIOUR_MISMATCH,               # duplicates must be kept
    "type_2__mutates_input.py": BEHAVIOUR_MISMATCH,
    "timeout_01__count_only.py": BEHAVIOUR_MISMATCH,
    "timeout_01__no_loop.py": BEHAVIOUR_MISMATCH,
    "py_type_error__hardcoded.py": BEHAVIOUR_MISMATCH,
    "py_syntax__changed_message.py": BEHAVIOUR_MISMATCH,
    "bound_3__stored_agent_fix.cpp": BEHAVIOUR_MISMATCH,  # the agent's v1 "fix" never prints the metric
    "bound_3__ub_index.cpp": MEMORY_ERROR,
    "bound_4__fill_all.cpp": BEHAVIOUR_MISMATCH,          # contract B: 999 20 30
    "bound_4__loop_deleted.cpp": BEHAVIOUR_MISMATCH,
    "cpp_syntax__wrong_text.cpp": BEHAVIOUR_MISMATCH,
    "timeout_03__no_loop.cpp": BEHAVIOUR_MISMATCH,
    "type_03__original.cpp": MEMORY_ERROR,
}


@pytest.mark.parametrize("filename,category", [
    pytest.param(f, c, marks=pytest.mark.sandbox if f.endswith(".cpp") else pytest.mark.posix)
    for f, c in sorted(WRONG.items())
])
def test_wrong_fix_fails_with_expected_category(filename, category):
    name = filename.split("__")[0] + Path(filename).suffix
    result = _validate(name, FIX / "wrong" / filename)
    assert (result.passed, result.category) == (False, category)


@pytest.mark.posix
def test_unfixed_timeout_01_is_a_validation_timeout():
    result = _validate("timeout_01.py", BENCH / "timeout_01.py", timeout=3)
    assert (result.passed, result.category) == (False, VALIDATION_TIMEOUT)


@pytest.mark.sandbox
def test_unfixed_bound_4_is_a_memory_error_even_if_it_exits_zero():
    result = _validate("bound_4.cpp", BENCH / "bound_4.cpp")
    assert (result.passed, result.category) == (False, MEMORY_ERROR)


# --- runner regression set ---------------------------------------------------

@pytest.mark.parametrize("name", _params(REGRESSION, python_mark=None))
def test_original_regression_benchmark_is_classified_as_expected(name, local_sandbox, tmp_path):
    result = run_runner_regression(BENCH / name, MANIFEST[name]["expected_original"], tmp_path)
    assert result["passed"], result
