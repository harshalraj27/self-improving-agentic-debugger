"""Step 5: token counts are read from the Ollama response."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import agent.llm_agent as llm_agent


class _FakeClient:
    def __init__(self, response):
        self.response = response
        self.kwargs = None

    def chat(self, **kwargs):
        self.kwargs = kwargs
        return self.response


def _response(content="```python\nprint(1)\n```", prompt=None, completion=None, include_counts=True):
    fields = {"message": SimpleNamespace(content=content)}
    if include_counts:
        fields["prompt_eval_count"] = prompt
        fields["eval_count"] = completion
    return SimpleNamespace(**fields)


def test_counts_are_returned_when_ollama_reports_them(monkeypatch):
    fake = _FakeClient(_response(prompt=210, completion=48))
    monkeypatch.setattr(llm_agent, "_client", fake)

    result = llm_agent.query_debugger_with_usage("sys", "user")

    assert result.content == "```python\nprint(1)\n```"
    assert result.prompt_tokens == 210
    assert result.completion_tokens == 48
    assert fake.kwargs["model"] == "qwen2.5-coder:7b"
    assert fake.kwargs["options"] == {"temperature": 0.0}


@pytest.mark.parametrize(
    "response",
    [
        _response(prompt=None, completion=None),
        _response(include_counts=False),
        _response(prompt=-1, completion="12"),
    ],
)
def test_missing_or_invalid_counts_become_none(monkeypatch, response):
    monkeypatch.setattr(llm_agent, "_client", _FakeClient(response))
    result = llm_agent.query_debugger_with_usage("sys", "user")
    assert result.prompt_tokens is None
    assert result.completion_tokens is None


def test_query_debugger_still_returns_plain_text(monkeypatch):
    monkeypatch.setattr(llm_agent, "_client", _FakeClient(_response(content=None, prompt=5, completion=5)))
    assert llm_agent.query_debugger("sys", "user") == ""


def test_works_with_real_ollama_response_type(monkeypatch):
    """Uses the installed ollama package's own ChatResponse model."""
    from ollama import ChatResponse

    response = ChatResponse(
        model="qwen2.5-coder:7b",
        message={"role": "assistant", "content": "ok"},
        prompt_eval_count=17,
        eval_count=3,
    )
    monkeypatch.setattr(llm_agent, "_client", _FakeClient(response))
    result = llm_agent.query_debugger_with_usage("sys", "user")
    assert (result.content, result.prompt_tokens, result.completion_tokens) == ("ok", 17, 3)
