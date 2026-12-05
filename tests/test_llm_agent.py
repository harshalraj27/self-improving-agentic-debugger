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
    assert fake.kwargs["options"] == {"temperature": 0.0, "num_ctx": 8192}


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


# --- context size and prompt budget (first v2 evaluation regression) ----------

def test_every_call_requests_num_ctx_8192(monkeypatch):
    fake = _FakeClient(_response(prompt=10, completion=5))
    monkeypatch.setattr(llm_agent, "_client", fake)
    for user in ("a", "b" * 1000):
        llm_agent.query_debugger_with_usage("sys", user)
        assert fake.kwargs["options"]["num_ctx"] == llm_agent.NUM_CTX == 8192
        assert fake.kwargs["options"]["temperature"] == 0.0


@pytest.mark.parametrize("system_chars,user_chars", [
    (10, llm_agent.MAX_PROMPT_CHARS),               # user alone over budget once system is added
    (llm_agent.MAX_PROMPT_CHARS // 2 + 1, llm_agent.MAX_PROMPT_CHARS // 2),  # neither alone is
    (5, 121_274_970),                               # the prompt from the failed run
])
def test_oversized_prompt_is_rejected_before_calling_ollama(monkeypatch, system_chars, user_chars):
    fake = _FakeClient(_response())
    monkeypatch.setattr(llm_agent, "_client", fake)
    with pytest.raises(llm_agent.PromptTooLargeError) as info:
        llm_agent.query_debugger_with_usage("s" * system_chars, "u" * user_chars)
    assert fake.kwargs is None, "Ollama must not be called"
    err = info.value
    assert (err.system_chars, err.user_chars, err.max_chars) == (system_chars, user_chars,
                                                                llm_agent.MAX_PROMPT_CHARS)
    assert f"{system_chars + user_chars:,}" in str(err) and f"{llm_agent.MAX_PROMPT_CHARS:,}" in str(err)


def test_prompt_exactly_at_budget_is_sent(monkeypatch):
    fake = _FakeClient(_response(prompt=10, completion=5))
    monkeypatch.setattr(llm_agent, "_client", fake)
    llm_agent.query_debugger_with_usage("s" * 100, "u" * (llm_agent.MAX_PROMPT_CHARS - 100))
    assert fake.kwargs is not None


def test_budget_leaves_room_for_the_reply():
    assert llm_agent.PROMPT_TOKEN_BUDGET < llm_agent.NUM_CTX
    assert llm_agent.MAX_PROMPT_CHARS == llm_agent.PROMPT_TOKEN_BUDGET * llm_agent.ASSUMED_MIN_CHARS_PER_TOKEN


@pytest.mark.parametrize("prompt_tokens,saturated", [
    (None, False),
    (2050, False),
    (llm_agent.CONTEXT_SATURATION_TOKENS - 1, False),
    (llm_agent.CONTEXT_SATURATION_TOKENS, True),
    (llm_agent.NUM_CTX, True),
])
def test_context_saturation_warning(monkeypatch, prompt_tokens, saturated):
    monkeypatch.setattr(llm_agent, "_client", _FakeClient(_response(prompt=prompt_tokens, completion=5)))
    result = llm_agent.query_debugger_with_usage("sys", "user")
    assert result.context_saturated is saturated
    assert result.prompt_tokens == prompt_tokens


def test_llm_response_defaults_to_not_saturated():
    assert llm_agent.LLMResponse("x", 1, 1).context_saturated is False
