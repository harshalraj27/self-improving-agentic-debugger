"""Step 5: token accounting and metrics in the telemetry tracer."""

from __future__ import annotations

import json

import pytest

from agent.telemetry import TelemetryTracer

INITIAL = "a = 1\nprint(a\n"
FINAL = "a = 1\nprint(a)\n"


def _record(tracer, state, metadata, cycle=0):
    tracer.start_state_capture(state, cycle)
    tracer.stop_state_capture(metadata)


def _finalize(tracer, monkeypatch, tmp_path, success=True):
    monkeypatch.chdir(tmp_path)
    path = tracer.finalize_trace(success, INITIAL, FINAL)
    return json.loads(path.read_text(encoding="utf-8"))["overall_metrics"]


def test_reported_counts_are_used(monkeypatch, tmp_path):
    tracer = TelemetryTracer("t1")
    _record(tracer, "READY", {})
    _record(tracer, "ACTION_SELECTED", {"prompt": "p" * 400, "output": "o" * 40,
                                        "prompt_tokens": 90, "completion_tokens": 12})
    _record(tracer, "ACTION_SELECTED", {"prompt": "p" * 400, "output": "o" * 40,
                                        "prompt_tokens": 95, "completion_tokens": 10}, cycle=1)
    m = _finalize(tracer, monkeypatch, tmp_path)

    assert m["llm_calls"] == 2
    assert m["prompt_tokens"] == 185
    assert m["completion_tokens"] == 22
    assert m["total_tokens"] == 207
    assert m["token_count_source"] == "ollama"
    assert m["total_retry_cycles"] == 1


def test_falls_back_to_estimate_when_counts_missing(monkeypatch, tmp_path):
    tracer = TelemetryTracer("t2")
    _record(tracer, "ACTION_SELECTED", {"prompt": "p" * 400, "output": "o" * 40})
    m = _finalize(tracer, monkeypatch, tmp_path)

    assert m["prompt_tokens"] == 100.0
    assert m["completion_tokens"] == 10.0
    assert m["token_count_source"] == "estimated"


def test_mixed_source_when_only_some_counts_reported(monkeypatch, tmp_path):
    tracer = TelemetryTracer("t3")
    _record(tracer, "ACTION_SELECTED", {"prompt": "p" * 400, "output": "o" * 40,
                                        "prompt_tokens": 90, "completion_tokens": None})
    m = _finalize(tracer, monkeypatch, tmp_path)

    assert m["prompt_tokens"] == 90
    assert m["completion_tokens"] == 10.0
    assert m["token_count_source"] == "mixed"


def test_legacy_efficiency_score_formula_is_unchanged(monkeypatch, tmp_path):
    from difflib import SequenceMatcher

    tracer = TelemetryTracer("t4")
    _record(tracer, "ACTION_SELECTED", {"prompt": "p" * 400, "output": "o" * 40,
                                        "prompt_tokens": 90, "completion_tokens": 12})
    m = _finalize(tracer, monkeypatch, tmp_path)

    delta = 1.0 - SequenceMatcher(None, INITIAL, FINAL).ratio()
    estimated = (400 + 40) / 4.0
    assert m["estimated_tokens"] == pytest.approx(estimated)
    assert m["code_change_ratio"] == pytest.approx(delta)
    assert m["efficiency_score"] == pytest.approx(delta / estimated * 1000.0)
    assert m["code_change_per_1k_tokens"] == pytest.approx(delta / 102 * 1000.0)


def test_no_llm_calls(monkeypatch, tmp_path):
    tracer = TelemetryTracer("t5")
    _record(tracer, "READY", {})
    m = _finalize(tracer, monkeypatch, tmp_path)

    assert m["llm_calls"] == 0
    assert m["total_tokens"] == 0.0
    assert m["token_count_source"] == "none"
    assert m["efficiency_score"] == 0.0
    assert m["code_change_per_1k_tokens"] == 0.0
