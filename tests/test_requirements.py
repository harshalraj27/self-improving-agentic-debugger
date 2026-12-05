"""Step 1: every third-party package the code imports is declared in requirements.txt.

Maintenance tools (tools/, e.g. the HumanEvalFix importer) are not part of the
running application; their extra packages are declared in requirements-dev.txt.
"""

from __future__ import annotations

import ast
import re
import subprocess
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


FIRST_PARTY_DIRS = ("agent", "core", "train", "tools")
DEV_ONLY_DIRS = ("tools",)
FIRST_PARTY_FILES = ("app.py", "main.py")


def _first_party_sources() -> list[Path]:
    """The project's own Python sources: tracked files outside tests/ and data/.

    Untracked folders on a developer's machine (extra virtualenvs, build
    output) are not the project's code and must not be scanned. Falls back to
    the known source folders when git is unavailable (e.g. a source archive).
    """
    try:
        listed = subprocess.run(["git", "ls-files", "-z", "--", "*.py"], cwd=REPO_ROOT,
                                capture_output=True, check=True).stdout.decode("utf-8").split("\0")
        files = [REPO_ROOT / name for name in listed if name]
    except (OSError, subprocess.CalledProcessError):
        files = [p for d in FIRST_PARTY_DIRS for p in (REPO_ROOT / d).rglob("*.py")]
        files += [REPO_ROOT / f for f in FIRST_PARTY_FILES if (REPO_ROOT / f).exists()]
    return sorted(f for f in files if f.relative_to(REPO_ROOT).parts[0] not in {"tests", "data"})


def _parse_source(path: Path) -> ast.AST:
    # Parse bytes so Python's own rules apply (PEP 263 coding declarations, BOM).
    return ast.parse(path.read_bytes(), filename=str(path))


def _third_party_imports(dev_tools: bool = False) -> set[str]:
    modules = set()
    for py_file in _first_party_sources():
        if (py_file.relative_to(REPO_ROOT).parts[0] in DEV_ONLY_DIRS) is not dev_tools:
            continue
        tree = _parse_source(py_file)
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


def test_tool_imports_are_declared_in_dev_requirements():
    declared = _requirement_names(REPO_ROOT / "requirements.txt") | _requirement_names(REPO_ROOT / "requirements-dev.txt")
    missing = sorted(
        IMPORT_TO_PACKAGE.get(m, m).lower().replace("_", "-")
        for m in _third_party_imports(dev_tools=True)
        if IMPORT_TO_PACKAGE.get(m, m).lower().replace("_", "-") not in declared
    )
    assert missing == [], f"Imported by tools/ but not in requirements(-dev).txt: {missing}"
    assert "pyarrow" in _third_party_imports(dev_tools=True)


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


def test_scanner_covers_the_project_sources():
    names = {p.relative_to(REPO_ROOT).as_posix() for p in _first_party_sources()}
    assert {"app.py", "main.py", "agent/agent.py", "agent/validation.py", "agent/evaluate.py",
            "core/sandbox/docker_engine.py", "train/fine_tune.py", "tools/import_humanevalfix.py"} <= names
    assert not any(n.startswith(("tests/", "data/")) for n in names)


def test_scanner_fallback_without_git_finds_the_same_sources(monkeypatch):
    with_git = _first_party_sources()

    def no_git(*args, **kwargs):
        raise OSError("git not available")

    monkeypatch.setattr(subprocess, "run", no_git)
    assert _first_party_sources() == with_git


def test_source_encoding_declarations_are_honoured(tmp_path):
    big5 = tmp_path / "big5_module.py"
    big5.write_bytes("# -*- coding: big5 -*-\n# \u4e00\u4e9b\u4e2d\u6587\nimport requests\n".encode("big5"))
    tree = _parse_source(big5)
    assert [n.names[0].name for n in ast.walk(tree) if isinstance(n, ast.Import)] == ["requests"]
