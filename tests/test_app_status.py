"""Step 2: the status endpoint returns the fixed code and retry count."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app as app_module


class _FakeAgent:
    """Stands in for agent.agent.Agent; no Docker, Ollama or memory."""

    outcome = "success"
    fixed_source = "print('fixed')\n"
    retries = 2

    def __init__(self, file_path: str, max_retries: int = 5, **kwargs):
        self.file_path = file_path
        self.max_retries = max_retries
        self.current_retry = 0

    def run(self) -> bool:
        self.current_retry = self.retries
        if self.outcome == "crash":
            raise RuntimeError("sandbox unavailable")
        if self.outcome == "success":
            Path(self.file_path).write_text(self.fixed_source, encoding="utf-8")
            return True
        return False


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "Agent", _FakeAgent)
    monkeypatch.setattr(app_module, "SCRATCH_DIR", tmp_path)
    monkeypatch.setattr(app_module, "_JOB_DB", {})
    monkeypatch.setattr(_FakeAgent, "outcome", "success")
    return TestClient(app_module.app)


def _submit(client, code="print('broken'\n", language="python"):
    response = client.post(
        "/api/v1/debug/submit",
        json={"code": code, "language": language, "max_retries": 3},
    )
    assert response.status_code == 202
    return response.json()["job_id"]


def test_successful_job_returns_fixed_code_and_retry_cycles(client):
    job_id = _submit(client)
    # TestClient runs background tasks before returning the submit response.
    body = client.get(f"/api/v1/debug/status/{job_id}").json()

    assert body["state"] == "SUCCESS"
    assert body["fixed_code"] == _FakeAgent.fixed_source
    assert body["retry_cycles"] == _FakeAgent.retries
    assert body["initial_code"] == "print('broken'\n"
    assert body["language"] == "python"


def test_failed_job_reports_retries_and_no_fixed_code(client, monkeypatch):
    monkeypatch.setattr(_FakeAgent, "outcome", "fail")
    job_id = _submit(client)
    body = client.get(f"/api/v1/debug/status/{job_id}").json()

    assert body["state"] == "FAILED"
    assert body["fixed_code"] is None
    assert body["retry_cycles"] == _FakeAgent.retries


def test_crashed_job_is_reported_as_failed(client, monkeypatch):
    monkeypatch.setattr(_FakeAgent, "outcome", "crash")
    job_id = _submit(client)
    body = client.get(f"/api/v1/debug/status/{job_id}").json()

    assert body["state"] == "FAILED"
    assert "sandbox unavailable" in body["message"]
    assert body["fixed_code"] is None


def test_job_record_and_response_model_use_the_same_field_names(client):
    job_id = _submit(client)
    record_keys = set(app_module._JOB_DB[job_id])
    model_fields = set(app_module.StatusResponse.model_fields) - {"job_id"}
    assert model_fields <= record_keys


def test_unknown_job_returns_404(client):
    assert client.get("/api/v1/debug/status/does-not-exist").status_code == 404


def test_unsupported_language_returns_400(client):
    response = client.post(
        "/api/v1/debug/submit",
        json={"code": "x", "language": "rust"},
    )
    assert response.status_code == 400
