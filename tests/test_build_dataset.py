"""Only validated fixes enter the training dataset, and only their final LLM call."""

from __future__ import annotations

import json
from pathlib import Path

from train.build_dataset import compile_trajectory_dataset


def _trace(path: Path, job: str, success, validated, outputs):
    trajectory = [{"state": "ACTION_SELECTED", "metadata": {"prompt": f"prompt-{o}", "output": f"output-{o}"}}
                  for o in outputs]
    metrics = {"success": success}
    if validated != "absent":
        metrics["validated"] = validated
    (path / f"trace_{job}.json").write_text(json.dumps({"overall_metrics": metrics, "trajectory": trajectory}))


def _records(tmp_path):
    out = tmp_path / "ds.jsonl"
    compile_trajectory_dataset(str(tmp_path / "tele"), str(out))
    if not out.exists():
        return []
    return [json.loads(line) for line in out.read_text().splitlines()]


def test_only_final_call_of_validated_traces_is_used(tmp_path):
    tele = tmp_path / "tele"
    tele.mkdir()
    _trace(tele, "a", True, True, ["first-wrong", "second-wrong", "final-fix"])
    _trace(tele, "b", True, False, ["x"])         # exit 0 but failed validation
    _trace(tele, "c", True, None, ["y"])          # CLI/API run, no validator
    _trace(tele, "d", True, "absent", ["z"])      # trace from an older version
    _trace(tele, "e", False, False, ["w"])

    records = _records(tmp_path)
    assert len(records) == 1
    roles = [m["role"] for m in records[0]["messages"]]
    assert roles == ["system", "user", "assistant"]
    assert records[0]["messages"][1]["content"] == "prompt-final-fix"
    assert records[0]["messages"][2]["content"] == "output-final-fix"


def test_no_dataset_written_without_validated_traces(tmp_path):
    tele = tmp_path / "tele"
    tele.mkdir()
    _trace(tele, "c", True, None, ["y"])
    assert _records(tmp_path) == []
