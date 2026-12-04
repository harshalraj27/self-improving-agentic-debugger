from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final, Optional

from ollama import Client

_TEMPERATURE: Final[float] = 0.0
_client: Final[Client] = Client()


@dataclass(frozen=True)
class LLMResponse:
    """Model output plus the token counts Ollama reported for the call.

    prompt_tokens / completion_tokens come from Ollama's prompt_eval_count and
    eval_count. They are None when Ollama does not report them. Note that
    prompt_eval_count counts the prompt tokens Ollama actually evaluated, so
    prompt-prefix caching can make it lower than the full prompt length.
    """

    content: str
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]


def _token_count(value: Any) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def query_debugger_with_usage(
    system_prompt: str,
    user_prompt: str,
    model_name: str = "qwen2.5-coder:7b",
) -> LLMResponse:
    response = _client.chat(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        options={"temperature": _TEMPERATURE},
    )
    content = response.message.content
    return LLMResponse(
        content=content if content is not None else "",
        prompt_tokens=_token_count(getattr(response, "prompt_eval_count", None)),
        completion_tokens=_token_count(getattr(response, "eval_count", None)),
    )


def query_debugger(
    system_prompt: str,
    user_prompt: str,
    model_name: str = "qwen2.5-coder:7b",
) -> str:
    return query_debugger_with_usage(system_prompt, user_prompt, model_name).content
