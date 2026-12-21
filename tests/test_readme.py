"""Step 8: the README points at files and modules that exist and names the right format."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
README = (REPO_ROOT / "README.md").read_text(encoding="utf-8")


def test_python_modules_in_commands_exist():
    for module in re.findall(r"python -m ([\w.]+)", README):
        if module in {"venv", "pytest"}:
            continue
        path = REPO_ROOT.joinpath(*module.split("."))
        assert path.with_suffix(".py").exists() or (path / "__init__.py").exists(), module


def test_backticked_repo_files_exist():
    referenced = set(re.findall(r"`((?:agent|core|train|data)/[\w./-]+\.py)`", README))
    referenced |= {f for f in re.findall(r"`(\w+\.py)`", README)}
    for name in referenced:
        candidates = [REPO_ROOT / name] if "/" in name else list(REPO_ROOT.rglob(name))
        assert any(c.exists() for c in candidates), name


def test_no_reference_to_missing_scripts():
    assert "generate_benchmarks.py" not in README
    assert "finetune.py" not in README
    assert "train.finetune" not in README


def test_dataset_format_is_not_called_sharegpt():
    assert "ShareGPT" not in README
    build = (REPO_ROOT / "train" / "build_dataset.py").read_text(encoding="utf-8")
    assert '"messages"' in build and '"role"' in build


def test_reported_results_match_the_latest_evaluation():
    """Results come from the evaluation of commit 935affb (2026-12-05), 30/40
    tasks validated; the earlier exit-code-based numbers are no longer reported
    as results (only mentioned as what the previous version claimed)."""
    assert "**30/40 (75.0%)**" in README
    assert "17/20 (85%)" in README and "13/20 (65%)" in README
    for old_claim in ("16.5x", "| 0.66 ", "62187.46 ms"):
        assert old_claim not in README, old_claim
