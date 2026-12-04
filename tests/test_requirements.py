"""Step 1: every third-party package the code imports is declared in requirements.txt."""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
FIRST_PARTY = {"agent", "core", "train", "app", "main", "tests"}

# Import name -> distribution name where they differ.
IMPORT_TO_PACKAGE = {
    "sentence_transformers": "sentence-transformers",
}


def _requirement_names(path: Path) -> set[str]:
    names = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        name = re.split(r"[<>=!~\[;\s]", line, maxsplit=1)[0]
        names.add(name.lower().replace("_", "-"))
    return names


def _third_party_imports() -> set[str]:
    modules = set()
    for py_file in REPO_ROOT.rglob("*.py"):
        if any(part in {"tests", ".venv", "venv", "data"} for part in py_file.relative_to(REPO_ROOT).parts):
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules.add(node.module.split(".")[0])
    return {
        m for m in modules
        if m not in FIRST_PARTY and m not in sys.stdlib_module_names and m != "__future__"
    }


def test_every_imported_package_is_declared():
    declared = _requirement_names(REPO_ROOT / "requirements.txt")
    missing = sorted(
        IMPORT_TO_PACKAGE.get(m, m).lower().replace("_", "-")
        for m in _third_party_imports()
        if IMPORT_TO_PACKAGE.get(m, m).lower().replace("_", "-") not in declared
    )
    assert missing == [], f"Imported but not in requirements.txt: {missing}"


def test_ollama_is_declared_with_typed_response_floor():
    text = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert re.search(r"^ollama>=0\.4\.0\s*$", text, flags=re.MULTILINE)


def test_accelerate_declared_because_fine_tune_uses_device_map():
    fine_tune = (REPO_ROOT / "train" / "fine_tune.py").read_text(encoding="utf-8")
    assert 'device_map="auto"' in fine_tune
    assert "accelerate" in _requirement_names(REPO_ROOT / "requirements.txt")


def test_dev_requirements_include_test_tools():
    dev = _requirement_names(REPO_ROOT / "requirements-dev.txt")
    assert {"pytest", "httpx"} <= dev
