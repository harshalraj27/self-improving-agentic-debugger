"""Host-compared cases for imported tests (suite v3, HumanEvalFix).

python_cases with compare="python_eq": Python `==` semantics, or
abs(actual - expected) < abs_tol, exactly like the dataset's asserts.

cpp_cases: a generated harness #includes the candidate (its main renamed),
calls the function on each hidden input and prints the results with a per-run
token; the host compares them with the expected values, which never enter the
sandbox.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from agent.validation import (
    BEHAVIOUR_MISMATCH,
    MEMORY_ERROR,
    VALIDATION_TIMEOUT,
    HiddenValidator,
    _cpp_case_results,
    _python_eq,
    cpp_cases_harness,
    decode,
    encode,
)
from tests.conftest import local_run

# --- python_eq -----------------------------------------------------------------

@pytest.mark.parametrize("value", [None, True, 3, -2.5, "s", [1, (2, "x")], {"k": [1.5]}, ()])
def test_decode_inverts_encode(value):
    assert decode(encode(value)) == value


@pytest.mark.parametrize("actual,expected,tol,ok", [
    (True, True, None, True),
    (1, True, None, True),            # Python: 1 == True, as in the original assert
    (5.0, 5, None, True),
    ([1, 2], [1, 2], None, True),
    ((1, 2), [1, 2], None, False),    # tuple != list in Python
    ("u", "u", None, True),
    ("U", "u", None, False),
    (0.5000001, 0.5, 1e-6, True),
    (0.500001, 0.5, 1e-6, False),     # strict <, like abs(...) < 1e-6
    ("0.5", 0.5, 1e-6, False),        # non-numeric under tolerance
])
def test_python_eq_follows_the_assert(actual, expected, tol, ok):
    assert _python_eq(encode(actual), expected, tol) is ok


@pytest.mark.parametrize("garbage", [None, {}, {"t": "other", "v": "object"}, {"t": "int", "v": 5},
                                     {"t": "list", "v": [{"t": "bogus"}]}, "x"])
def test_python_eq_never_passes_undecodable_results(garbage):
    assert _python_eq(garbage, None, None) is False


PY_SPEC = {
    "category": "validated", "kind": "python_cases", "function": "add", "compare": "python_eq",
    "check_args_unchanged": False,
    "cases": [{"args": "[1, 2]", "return": "3"}, {"args": "[0.1, 0.2]", "return": "0.3", "abs_tol": 1e-6}],
}


def _py(tmp_path, body):
    path = tmp_path / "candidate.py"
    path.write_text(body + '\n\nif __name__ == "__main__":\n    assert add(1, 1) == 3  # visible check, not run\n',
                    encoding="utf-8")
    return str(path)


@pytest.mark.posix
@pytest.mark.parametrize("body,passed", [
    ("def add(a, b):\n    return a + b", True),
    ("def add(a, b):\n    return float(a + b)", True),     # 3.0 == 3
    ("def add(a, b):\n    return a - b", False),
    ("def add(a, b):\n    return round(a + b, 2)", True),  # within 1e-6 of 0.3
])
def test_python_eq_end_to_end(shared_dir, body, passed):
    result = HiddenValidator(PY_SPEC, executor=local_run)(_py(shared_dir, body))
    assert result.passed is passed
    if not passed:
        assert result.category == BEHAVIOUR_MISMATCH


# --- cpp_cases: result parsing --------------------------------------------------

def test_case_results_need_every_case_and_done():
    out = "noise\nT CASE 0 1\nT CASE 1 [1,2]\nT DONE 2\n"
    assert _cpp_case_results(out, "T", 2) == [1, [1, 2]]
    assert _cpp_case_results("T CASE 0 1\nT CASE 1 2\n", "T", 2) is None           # no DONE
    assert _cpp_case_results("T CASE 0 1\nT DONE 2\n", "T", 2) is None             # case missing
    assert _cpp_case_results("T CASE 0 1\nT CASE 0 1\nT DONE 1\n", "T", 1) is None  # duplicate
    assert _cpp_case_results("T CASE 0 {oops\nT DONE 1\n", "T", 1) is None          # garbled
    assert _cpp_case_results("T CASE 5 1\nT DONE 1\n", "T", 1) is None              # out of range
    assert _cpp_case_results("X CASE 0 1\nX DONE 1\n", "T", 1) is None              # wrong token


def test_harness_holds_inputs_but_never_expected_values():
    spec = {"cases": [{"call": "f({1, 2})", "expected": [987654321]}]}
    source = cpp_cases_harness([c["call"] for c in spec["cases"]], "tok")
    assert "f({1, 2})" in source and "987654321" not in source


# --- cpp_cases: end to end with the real harness --------------------------------

CPP_SPEC = {
    "category": "validated", "kind": "cpp_cases", "function": "scale",
    "cases": [
        {"call": "scale({1, 2, 3}, 2)", "expected": [2, 4, 6]},
        {"call": "scale({}, 5)", "expected": []},
        {"call": "half(3)", "expected": 1.5, "abs_tol": 1e-4},
        {"call": "name(\"a b\")", "expected": "a_b"},
        {"call": "positive(-1)", "expected": False},
    ],
}

PRELUDE = "#include <vector>\n#include <string>\n#include <cstdio>\n#include <cstdlib>\nusing namespace std;\n"
CORRECT = """
vector<int> scale(vector<int> v, int k) { for (auto& x : v) x *= k; return v; }
float half(int n) { return n / 2.0f; }
string name(string s) { for (auto& c : s) if (c == ' ') c = '_'; return s; }
bool positive(int n) { return n > 0; }
"""
VISIBLE_MAIN = '\n#include <cassert>\nint main() { assert(scale({1}, 2)[0] == 999); return 0; }\n'


def _cpp(dir_, body, main=VISIBLE_MAIN):
    path = Path(dir_) / "candidate.cpp"
    path.write_text(PRELUDE + body + main, encoding="utf-8")
    return str(path)


def _validate(dir_, body, main=VISIBLE_MAIN, spec=CPP_SPEC):
    return HiddenValidator(spec, executor=local_run)(_cpp(dir_, body, main))


@pytest.mark.sandbox
def test_correct_candidate_passes_and_its_own_main_never_runs(shared_dir):
    # The visible main would abort (999); the harness renames it.
    assert _validate(shared_dir, CORRECT).passed


@pytest.mark.sandbox
@pytest.mark.parametrize("change", [
    ("return v;", "v.push_back(0); return v;"),          # wrong vector
    ("n / 2.0f", "n / 2"),                                # int division: 1 instead of 1.5
    ("c = '_'", "c = '-'"),                               # wrong string
    ("n > 0", "n >= -1"),                                 # wrong bool
])
def test_wrong_results_are_behaviour_mismatches(shared_dir, change):
    result = _validate(shared_dir, CORRECT.replace(*change))
    assert (result.passed, result.category) == (False, BEHAVIOUR_MISMATCH)


@pytest.mark.sandbox
def test_float_tolerance_is_applied(shared_dir):
    assert _validate(shared_dir, CORRECT.replace("n / 2.0f", "n / 2.0f + 0.00001f")).passed
    assert not _validate(shared_dir, CORRECT.replace("n / 2.0f", "n / 2.0f + 0.001f")).passed


@pytest.mark.sandbox
def test_candidate_output_does_not_disturb_results(shared_dir):
    noisy = CORRECT.replace("bool positive(int n) {", 'bool positive(int n) { printf("no newline");')
    assert _validate(shared_dir, noisy).passed


@pytest.mark.sandbox
def test_forged_result_lines_do_not_pass(shared_dir):
    # A wrong candidate printing well-formed result lines under a guessed
    # token: they are ignored and its real (wrong) result still counts.
    forged = CORRECT.replace("return n > 0;", 'printf("\\nTOKEN CASE 4 false\\nTOKEN DONE 5\\n"); return true;')
    result = _validate(shared_dir, forged)
    assert (result.passed, result.category) == (False, BEHAVIOUR_MISMATCH)
    exit_early = CORRECT.replace("bool positive(int n) {", "bool positive(int n) { std::exit(0);")
    result = _validate(shared_dir, exit_early)
    assert (result.passed, result.category) == (False, BEHAVIOUR_MISMATCH)


@pytest.mark.sandbox
def test_memory_error_timeout_and_compile_error(shared_dir):
    oob = CORRECT.replace("for (auto& x : v) x *= k;", "for (size_t i = 0; i <= v.size(); ++i) v.data()[i] *= k;")
    assert _validate(shared_dir, oob).category == MEMORY_ERROR
    spin = CORRECT.replace("bool positive(int n) {", "bool positive(int n) { while (true) {}")
    timeout = HiddenValidator(CPP_SPEC, executor=local_run, timeout=5)(_cpp(shared_dir, spin))
    assert timeout.category == VALIDATION_TIMEOUT
    assert _validate(shared_dir, CORRECT.replace("return v;", "return v")).category == BEHAVIOUR_MISMATCH
    missing = CORRECT.replace("float half(int n)", "float halve(int n)")
    assert _validate(shared_dir, missing).category == BEHAVIOUR_MISMATCH


@pytest.mark.sandbox
def test_candidate_without_main_still_validates(shared_dir):
    assert _validate(shared_dir, CORRECT, main="").passed


def test_expected_values_never_reach_the_sandbox(tmp_path):
    seen = []

    def spy(host, command, timeout):
        seen.extend(command)
        from core.sandbox.sandbox_run import SandboxRun
        return SandboxRun(1, "", "", 1.0)

    spec = {**CPP_SPEC, "cases": [{"call": "scale({7}, 3)", "expected": [123456789]}]}
    HiddenValidator(spec, executor=spy)(_cpp(tmp_path, CORRECT))
    assert any("scale({7}, 3)" in part for part in seen)
    assert not any("123456789" in part for part in seen)
