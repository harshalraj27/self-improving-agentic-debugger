from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final, Optional

from ollama import Client

_TEMPERATURE: Final[float] = 0.0
_client: Final[Client] = Client()

# Context window requested on every call, so the server's default (which
# depends on its version and VRAM; 2k-4k on the machines tested) never decides
# how much of a prompt the model sees.
NUM_CTX: Final[int] = 8192
# Share of NUM_CTX the prompt may use; the rest is left for the reply, which
# is a complete source file.
PROMPT_TOKEN_BUDGET: Final[int] = 5120
# The tokenizer is not available locally, so the budget is enforced in
# characters before the call, assuming at least this many characters per token.
# That holds for code, English and repetitive program output with Qwen2.5-Coder,
# but it is a heuristic, not a guarantee (dense non-Latin text can use fewer).
ASSUMED_MIN_CHARS_PER_TOKEN: Final[int] = 3
MAX_PROMPT_CHARS: Final[int] = PROMPT_TOKEN_BUDGET * ASSUMED_MIN_CHARS_PER_TOKEN
# Warning threshold for the token count Ollama reports after a call. Reaching
# the prompt budget means the character heuristic under-estimated the prompt:
# the reply has less room than intended and, near NUM_CTX, Ollama may have
# truncated the input. It is a warning, not proof of truncation; prompt caching
# can lower the reported count, so a missing warning proves nothing either.
CONTEXT_SATURATION_TOKENS: Final[int] = PROMPT_TOKEN_BUDGET


class PromptTooLargeError(RuntimeError):
    """The prompt exceeds the configured budget and was not sent."""

    def __init__(self, system_chars: int, user_chars: int, max_chars: int = MAX_PROMPT_CHARS) -> None:
        self.system_chars = system_chars
        self.user_chars = user_chars
        self.total_chars = system_chars + user_chars
        self.max_chars = max_chars
        super().__init__(
            f"Prompt not sent: {self.total_chars:,} characters (system {system_chars:,} + user "
            f"{user_chars:,}) exceeds the budget of {max_chars:,} characters "
            f"(~{PROMPT_TOKEN_BUDGET:,} tokens at >= {ASSUMED_MIN_CHARS_PER_TOKEN} characters per token, "
            f"num_ctx={NUM_CTX:,})."
        )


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
    # True when prompt_tokens reached CONTEXT_SATURATION_TOKENS (a warning).
    context_saturated: bool = False


def _token_count(value: Any) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def query_debugger_with_usage(
    system_prompt: str,
    user_prompt: str,
    model_name: str = "qwen2.5-coder:7b",
) -> LLMResponse:
    if len(system_prompt) + len(user_prompt) > MAX_PROMPT_CHARS:
        raise PromptTooLargeError(len(system_prompt), len(user_prompt))
    response = _client.chat(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        options={"temperature": _TEMPERATURE, "num_ctx": NUM_CTX},
    )
    content = response.message.content
    prompt_tokens = _token_count(getattr(response, "prompt_eval_count", None))
    return LLMResponse(
        content=content if content is not None else "",
        prompt_tokens=prompt_tokens,
        completion_tokens=_token_count(getattr(response, "eval_count", None)),
        context_saturated=prompt_tokens is not None and prompt_tokens >= CONTEXT_SATURATION_TOKENS,
    )


def query_debugger(
    system_prompt: str,
    user_prompt: str,
    model_name: str = "qwen2.5-coder:7b",
) -> str:
    return query_debugger_with_usage(system_prompt, user_prompt, model_name).content
