"""Build benchmark suite v3 from HumanEvalFix (bigcode/humanevalpack).

Reproduces data/benchmarks, data/validation/v3/manifest.json and the
reference-fix fixtures from the two pinned dataset files:

    python tools/import_humanevalfix.py PYTHON_PARQUET CPP_PARQUET

Download them from the pinned dataset revision (see DATASET_REVISION):
    https://huggingface.co/datasets/bigcode/humanevalpack/resolve/<rev>/python/test-00000-of-00001.parquet
    https://huggingface.co/datasets/bigcode/humanevalpack/resolve/<rev>/cpp/test-00000-of-00001.parquet

Selection: 20 Python and 20 C++ tasks drawn independently with
random.Random(f"{SEED}-{language}").sample() from the eligible tasks, sorted
by task id. Eligible: the task has a visible example test and (C++) does not
need Boost, which the sandbox image does not provide. The Boost rule was added
after a first draw picked CPP/22 and CPP/137, whose reference solutions do not
compile without Boost; adding it changed the C++ draw (Python was unchanged).

Each benchmark file holds the task's docstring, the BUGGY body and the
dataset's visible example test (the failure the agent observes). The full test
set becomes host-side cases in the manifest: inputs are evaluated here, and
expected values are taken from the assert (Python) or computed by running the
dataset's reference solution through the same harness the validator uses
(C++; the reference passes the dataset's own tests, so for `==` and issame()
assertions the values are identical). Tolerance assertions keep the dataset's
literal and tolerance.

Dataset licence: MIT (HumanEvalPack, Muennighoff et al., "OctoPack", 2023).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import re
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path

import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from agent.validation import _cpp_case_results, cpp_cases_harness  # noqa: E402

DATASET = "bigcode/humanevalpack"
DATASET_REVISION = "9a41762f73a8cb23bb5811b73d5aab164efcf378"
FILE_SHA256 = {
    "python": "ed5f15d789156e21222bfcd556c425a39042355c84ae1e8b058abd6a3d7f8075",
    "cpp": "fd2eed15063bf883952fb3b0a23a372eeaa9b9e58932a496667a0c2595145779",
}
SEED = 20261205
PER_LANGUAGE = 20
SUITE = "v3"
BENCHMARKS = REPO / "data" / "benchmarks"
MANIFEST = REPO / "data" / "validation" / SUITE / "manifest.json"
REFERENCE = REPO / "tests" / "fixtures" / SUITE / "reference"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def eligible(language: str, row: dict) -> bool:
    if not row["example_test"].strip():
        return False
    return not (language == "cpp" and "boost" in row["declaration"] + row["test"])


def draw(language: str, rows: list) -> list:
    ids = sorted(r["task_id"] for r in rows if eligible(language, r))
    picked = random.Random(f"{SEED}-{language}").sample(ids, PER_LANGUAGE)
    return sorted(picked, key=lambda t: int(t.split("/")[1]))


def file_name(language: str, row: dict) -> str:
    number = int(row["task_id"].split("/")[1])
    ext = "py" if language == "python" else "cpp"
    return f"hef_{'py' if language == 'python' else 'cpp'}_{number:03d}_{row['entry_point']}.{ext}"


# --- Python ---------------------------------------------------------------------

def python_example(row: dict) -> str:
    """The dataset's visible example test. In one task (Python/119) the field
    starts with a stray, indented copy of the reference body before the
    top-level `def check(`; that prefix is dropped (it is not part of the test)."""
    text = row["example_test"]
    match = re.search(r"^def check\(", text, re.MULTILINE)
    start = match.start() if match else -1
    if start < 0 or text[:start].strip() and not all(
            line.startswith((" ", "\t")) or not line.strip() for line in text[:start].splitlines()):
        raise ValueError(f"{row['task_id']}: unexpected example test layout")
    return text[start:]


def python_source(row: dict, body: str) -> str:
    visible = "".join(f"    {line}" if line.strip() else line
                      for line in python_example(row).splitlines(keepends=True))
    return f'{row["prompt"]}{body}\n\nif __name__ == "__main__":\n{visible.rstrip()}\n'


def _literal(value) -> str:
    text = repr(value)
    if ast.literal_eval(text) != value:
        raise ValueError(f"not representable as a literal: {text}")
    return text


def python_cases(row: dict) -> list:
    module = ast.parse(row["test"])
    namespace: dict = {}
    check = None
    for node in module.body:
        if isinstance(node, ast.FunctionDef) and node.name == "check":
            check = node
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            exec(compile(ast.Module([node], []), "<test>", "exec"), namespace)
    if check is None:
        raise ValueError("no check() function")
    candidate = check.args.args[0].arg
    cases = []

    def is_call(node):
        return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == candidate

    def evaluate(node):
        return eval(compile(ast.Expression(node), "<test>", "eval"), namespace)

    for stmt in check.body:
        if not isinstance(stmt, ast.Assert):
            exec(compile(ast.Module([stmt], []), "<test>", "exec"), namespace)   # e.g. lst = ...
            continue
        test = stmt.test
        if isinstance(test, ast.Constant) and test.value is True:
            continue
        tol = None
        if (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)
                and is_call(test.left)):
            call, expected = test.left, test.comparators[0]
        elif (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Lt)
              and isinstance(test.left, ast.Call) and getattr(test.left.func, "id", None) == "abs"
              and isinstance(test.left.args[0], ast.BinOp) and isinstance(test.left.args[0].op, ast.Sub)
              and is_call(test.left.args[0].left)):
            call, expected = test.left.args[0].left, test.left.args[0].right
            tol = float(evaluate(test.comparators[0]))
        else:
            raise ValueError(f"unsupported assertion: {ast.unparse(test)}")
        if call.keywords:
            raise ValueError(f"keyword arguments are not supported: {ast.unparse(call)}")
        case = {"args": _literal([evaluate(arg) for arg in call.args]), "return": _literal(evaluate(expected))}
        if tol is not None:
            case["abs_tol"] = tol
        cases.append(case)
    return cases


# --- C++ ------------------------------------------------------------------------

def cpp_source(row: dict, body: str) -> str:
    comment = row["prompt"][: row["prompt"].index("*/") + 2]
    return f'{comment}\n{row["declaration"]}{body}\n{row["example_test"]}'


def _balanced(text: str, start: int) -> int:
    """Index just past the parenthesis group opening at text[start]."""
    depth, quote, i = 0, None, start
    while i < len(text):
        c = text[i]
        if quote:
            if c == "\\":
                i += 1
            elif c == quote:
                quote = None
        elif c in "\"'":
            quote = c
        elif c in "({[":
            depth += 1
        elif c in ")}]":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    raise ValueError("unbalanced brackets")


def _split_top(text: str, sep: str) -> list:
    parts, depth, quote, last, i = [], 0, None, 0, 0
    while i < len(text):
        c = text[i]
        if quote:
            if c == "\\":
                i += 1
            elif c == quote:
                quote = None
        elif c in "\"'":
            quote = c
        elif c in "({[":
            depth += 1
        elif c in ")}]":
            depth -= 1
        elif depth == 0 and text.startswith(sep, i):
            parts.append(text[last:i])
            last = i + len(sep)
            i += len(sep)
            continue
        i += 1
    return parts + [text[last:]]


def _strip_parens(text: str) -> str:
    text = text.strip()
    while text.startswith("(") and _balanced(text, 0) == len(text):
        text = text[1:-1].strip()
    return text


def cpp_assertions(row: dict) -> list:
    """(call, expected text or None, tolerance or None) per assert in the test."""
    test, entry = row["test"], row["entry_point"]
    found = []
    main_at = test.index("int main(")
    main_body = test[main_at:]
    remainder = main_body
    for match in re.finditer(r"\bassert\s*\(", main_body):
        open_at = match.end() - 1
        close_at = _balanced(main_body, open_at)
        statement = re.match(r"\s*;", main_body[close_at:])
        if statement is None:
            raise ValueError(f"{row['task_id']}: assert not followed by ';'")
        remainder = remainder.replace(main_body[match.start():close_at + statement.end()], "", 1)
        inner = _strip_parens(main_body[open_at:close_at])
        if inner.startswith("issame("):
            args = _split_top(inner[len("issame("):-1], ",")
            if len(args) != 2:
                raise ValueError(f"unsupported issame(): {inner}")
            call, expected, tol = _strip_parens(args[0]), args[1].strip(), None
        elif inner.startswith("abs("):
            end = _balanced(inner, 3)
            rest = inner[end:].strip()
            if not rest.startswith("<"):
                raise ValueError(f"unsupported abs() assertion: {inner}")
            tol = float(rest[1:])
            body = _strip_parens(inner[3:end])
            call_end = _balanced(body, len(entry))
            call, tail = body[:call_end], body[call_end:].strip()
            sign, number = tail[0], float(tail[1:])
            expected = -number if sign == "+" else number
        else:
            sides = _split_top(inner, "==")
            if len(sides) != 2:
                raise ValueError(f"unsupported assertion: {inner}")
            call, expected, tol = _strip_parens(sides[0]), sides[1].strip(), None
        if not call.startswith(entry + "(") or _balanced(call, len(entry)) != len(call):
            raise ValueError(f"assertion is not a single call to {entry}: {inner}")
        found.append((call, expected, tol))
    # main() may contain nothing but the asserts (no setup that cases would miss).
    if not re.fullmatch(r"int main\(\s*\)\s*\{[\s;]*\}\s*", remainder):
        raise ValueError(f"{row['task_id']}: main() has statements other than asserts: {remainder!r}")
    return found


def run_reference_cpp(source: str, calls: list) -> list:
    token = secrets.token_hex(8)
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        (work / "candidate.cpp").write_text(source, encoding="utf-8")
        harness = ('#define main agentdbg_candidate_main\n#include "candidate.cpp"\n#undef main\n'
                   + cpp_cases_harness(calls, token))
        (work / "harness.cpp").write_text(harness, encoding="utf-8")
        subprocess.run(["g++", "-w", "-o", str(work / "harness"), str(work / "harness.cpp")],
                       check=True, capture_output=True)
        run = subprocess.run([str(work / "harness")], capture_output=True, text=True, timeout=30, check=True)
    results = _cpp_case_results(run.stdout, token, len(calls))
    if results is None:
        raise RuntimeError("reference harness produced incomplete results")
    return results


def cpp_cases(row: dict) -> list:
    assertions = cpp_assertions(row)
    reference = cpp_source(row, row["canonical_solution"])
    values = run_reference_cpp(reference, [call for call, _, _ in assertions])
    cases = []
    for (call, expected, tol), value in zip(assertions, values):
        if tol is not None:
            if not abs(value - expected) < tol:
                raise RuntimeError(f"reference fails its own tolerance check: {call}")
            cases.append({"call": call, "expected": expected, "abs_tol": tol})
        else:
            cases.append({"call": call, "expected": value})
    return cases


# --- main ----------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("python_parquet", type=Path)
    parser.add_argument("cpp_parquet", type=Path)
    args = parser.parse_args()

    files = {"python": args.python_parquet, "cpp": args.cpp_parquet}
    for language, path in files.items():
        if _sha256(path) != FILE_SHA256[language]:
            sys.exit(f"{path}: sha256 does not match the pinned {language} file of {DATASET}@{DATASET_REVISION}")

    benchmarks, selection = {}, {}
    for stale in [*BENCHMARKS.glob("*.py"), *BENCHMARKS.glob("*.cpp"), *REFERENCE.glob("hef_*")]:
        stale.unlink()
    REFERENCE.mkdir(parents=True, exist_ok=True)
    for language, path in files.items():
        rows = pq.read_table(path).to_pylist()
        by_id = {r["task_id"]: r for r in rows}
        picked = draw(language, rows)
        selection[language] = {"eligible": sum(eligible(language, r) for r in rows), "task_ids": picked}
        for task_id in picked:
            row = by_id[task_id]
            name = file_name(language, row)
            make = python_source if language == "python" else cpp_source
            (BENCHMARKS / name).write_text(make(row, row["buggy_solution"]), encoding="utf-8", newline="\n")
            (REFERENCE / name).write_text(make(row, row["canonical_solution"]), encoding="utf-8", newline="\n")
            entry = {
                "category": "validated",
                "source": {"task_id": task_id, "bug_type": row["bug_type"],
                           "failure_symptoms": row["failure_symptoms"]},
                "function": row["entry_point"],
            }
            if language == "python":
                entry.update(kind="python_cases", compare="python_eq", check_args_unchanged=False,
                             cases=python_cases(row))
            else:
                entry.update(kind="cpp_cases", cases=cpp_cases(row))
            benchmarks[name] = entry

    (BENCHMARKS / "SUITE_VERSION").write_text(SUITE + "\n", encoding="utf-8", newline="\n")
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "suite": SUITE,
        "description": (
            "Hidden correctness specifications for benchmark suite v3: 20 Python and 20 C++ tasks from "
            "HumanEvalFix. Read only by the host-side validator; never mounted into a sandbox or shown to the "
            "agent. Python values are Python literals (ast.literal_eval); C++ expected values are JSON."
        ),
        "dataset": {"name": DATASET, "revision": DATASET_REVISION, "license": "MIT",
                    "files_sha256": FILE_SHA256},
        "selection": {"seed": SEED, "per_language": PER_LANGUAGE,
                      "rule": "visible example test present; C++ without Boost", **selection},
        "benchmarks": dict(sorted(benchmarks.items())),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {len(benchmarks)} benchmarks, {MANIFEST.relative_to(REPO)}, {REFERENCE.relative_to(REPO)}")


if __name__ == "__main__":
    main()
