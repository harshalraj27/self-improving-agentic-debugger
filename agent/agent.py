from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Callable, Optional

from agent import states
from agent.llm_agent import query_debugger_with_usage
from agent.memory import DEFAULT_MEMORY_PATH, DebuggingMemory
from agent.prompts import SYSTEM_PROMPT, generate_user_prompt_with_stats
from agent.states import State, TransitionEvent
from agent.telemetry import TelemetryTracer
from agent.validation import (
    AGENT_VISIBLE_CATEGORIES,
    GENERIC_FAILURE_MESSAGE,
    ValidationResult,
)
from core.factory import RunnerFactory
from core.patcher import apply_patch
from core.runners.base import ExecutionResult


VALIDATION_STAGE = "Validation"


class Agent:
    def __init__(
        self,
        file_path: str,
        max_retries: int = 5,
        job_id: str | None = None,
        memory_path: str = DEFAULT_MEMORY_PATH,
        validator: Optional[Callable[[str], ValidationResult]] = None,
        trace_metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        self.file_path = file_path
        self.max_retries = max_retries
        self.job_id = job_id or str(uuid.uuid4())
        self.memory_path = memory_path
        # Hidden correctness check (evaluation only). Without it, a run can
        # still succeed on exit code 0, but its fix is never stored in memory.
        self.validator = validator
        self.trace_metadata = dict(trace_metadata or {})

        self.state = State.READY
        self.current_retry = 0
        self.last_run_result: ExecutionResult | None = None

        self.memory = DebuggingMemory(storage_path=memory_path)
        self.telemetry = TelemetryTracer(self.job_id)
        self.initial_code_snapshot = Path(file_path).read_text(encoding="utf-8")

        self._user_prompt = ""
        self._raw_llm_output = ""
        self._terminated_successfully = False
        self._initial_error_trace: str | None = None
        self._initial_failure_is_validation = False
        self._reached_exit_zero = False
        self._validated: bool | None = None
        self._validation_category: str | None = None
        # Host-only reason when validation could not run; never put in a prompt.
        self._validation_detail: str | None = None

    def _transition(self, event: TransitionEvent) -> None:
        self.state = states.validate_and_get_next(self.state, event)

    @staticmethod
    def _extract_error_type(result: ExecutionResult) -> str | None:
        if result.error:
            return result.error.split(":", 1)[0].strip() if ":" in result.error else result.error
        if result.stderr:
            lines = result.stderr.strip().splitlines()
            if lines and ":" in lines[-1]:
                return lines[-1].split(":", 1)[0].strip()
        return None

    @staticmethod
    def _validation_failure_result(source: ExecutionResult, category: str) -> ExecutionResult:
        # Only a generic message reaches the prompt: no hidden inputs, expected
        # values, counts or exception text.
        return ExecutionResult(
            success=False,
            stage=VALIDATION_STAGE,
            stdout="",
            stderr=GENERIC_FAILURE_MESSAGE.format(category=category),
            runtime_ms=source.runtime_ms,
            exit_code=source.exit_code,
            error=f"ValidationError: {category}",
        )

    def _may_store_fix(self) -> bool:
        # Only verified fixes enter persistent memory: a validator must have
        # passed, and the memory key must be a real failure trace (not the
        # generic validation message).
        return (
            self.validator is not None
            and self._validated is True
            and self.current_retry > 0
            and self._initial_error_trace is not None
            and not self._initial_failure_is_validation
        )

    def _query_memory(self, result: ExecutionResult | None, language: str) -> Optional[dict[str, str]]:
        # A generic validation message carries no information to retrieve on.
        if result is None or not result.stderr or result.stage == VALIDATION_STAGE:
            return None
        return self.memory.query_memory(result.stderr, language)

    @staticmethod
    def _resolve_language(file_path: str) -> str:
        suffix = Path(file_path).suffix.lower()
        if suffix == ".py":
            return "python"
        if suffix == ".cpp":
            return "cpp"
        raise ValueError(f"Unsupported language extension: {suffix}")

    def run(self) -> bool:
        while self.state is not State.TERMINATED:
            print(f"[FSM State] -> {self.state.name} (Retry: {self.current_retry}/{self.max_retries})")

            self.telemetry.start_state_capture(self.state.name, self.current_retry)
            current_metadata: dict[str, Any] = {}

            match self.state:
                case State.READY:
                    print(f"[READY] Running sandbox execution for {Path(self.file_path).name}")
                    runner = RunnerFactory.get_runner(self.file_path)
                    self.last_run_result = runner.execute()

                    if self.last_run_result:
                        current_metadata = {
                            "exit_code": self.last_run_result.exit_code,
                            "stage": self.last_run_result.stage,
                        }
                    self._transition(TransitionEvent.CONTINUE)

                case State.OBSERVED:
                    if self.last_run_result is None:
                        self._transition(TransitionEvent.HALT)
                        continue

                    result = self.last_run_result
                    validation_unavailable = False

                    if result.success:
                        self._reached_exit_zero = True
                        if self.validator is not None:
                            validation = self.validator(self.file_path)
                            self._validation_category = validation.category
                            self._validation_detail = validation.detail
                            self._validated = validation.passed
                            if not validation.passed:
                                if validation.category in AGENT_VISIBLE_CATEGORIES:
                                    result = self._validation_failure_result(result, validation.category)
                                    self.last_run_result = result
                                else:
                                    validation_unavailable = True
                                    result = self._validation_failure_result(result, str(validation.category))

                    error_type = self._extract_error_type(result)

                    if result.success:
                        print(f"[OBSERVED] success=True exit_code={result.exit_code} stage={result.stage}")
                    else:
                        print(
                            f"[OBSERVED] success=False exit_code={result.exit_code} stage={result.stage} error_type={error_type}")

                    current_metadata = {
                        "success": result.success,
                        "exit_code": result.exit_code,
                        "error_type": error_type,
                        "validation_category": self._validation_category if result.stage == VALIDATION_STAGE else None,
                    }

                    if validation_unavailable:
                        print("[OBSERVED] Hidden validation unavailable — halting without a verdict")
                        self._transition(TransitionEvent.HALT)
                    elif result.success:
                        if self._may_store_fix():
                            language = self._resolve_language(self.file_path)
                            patched_source = Path(self.file_path).read_text(encoding="utf-8")
                            self.memory.add_experience(self._initial_error_trace, language, patched_source)

                        self._terminated_successfully = True
                        self._transition(TransitionEvent.SUCCESS)
                    elif self.current_retry >= self.max_retries:
                        self._transition(TransitionEvent.HALT)
                    else:
                        if self._initial_error_trace is None:
                            self._initial_error_trace = result.stderr
                            self._initial_failure_is_validation = result.stage == VALIDATION_STAGE
                        self._transition(TransitionEvent.CONTINUE)

                case State.EVALUATED:
                    if self.last_run_result is None:
                        self._transition(TransitionEvent.HALT)
                        continue

                    source_code = Path(self.file_path).read_text(encoding="utf-8")
                    language = self._resolve_language(self.file_path)
                    past_fix = self._query_memory(self.last_run_result, language)

                    has_rag_hit = bool(past_fix)

                    # Only the prompt's copy of the execution output is bounded;
                    # last_run_result keeps the full output.
                    self._user_prompt, output_bounding = generate_user_prompt_with_stats(
                        source_code, self.last_run_result, past_fix=past_fix)
                    current_metadata = {
                        "rag_memory_hit": has_rag_hit,
                        # Per stream: full, retained and omitted character counts.
                        "output_bounding": output_bounding,
                        "output_truncated": any(s["truncated"] for s in output_bounding.values()),
                        "prompt_chars": len(self._user_prompt),
                    }

                    if has_rag_hit:
                        print("[EVALUATED] ChromaDB RAG hit — past trajectory found")
                    else:
                        print("[EVALUATED] Cold cache — querying base model")

                    self._transition(TransitionEvent.CONTINUE)

                case State.ACTION_SELECTED:
                    print("[ACTION_SELECTED] Querying local Ollama (qwen2.5-coder:7b)")
                    llm_response = query_debugger_with_usage(SYSTEM_PROMPT, self._user_prompt)
                    self._raw_llm_output = llm_response.content

                    language = self._resolve_language(self.file_path)
                    has_rag_hit = bool(self._query_memory(self.last_run_result, language))

                    current_metadata = {
                        # The prompt as sent: execution output in it is already
                        # bounded, so this never stores a multi-MB prompt.
                        "prompt": self._user_prompt,
                        "output": self._raw_llm_output,
                        "rag_memory_hit": has_rag_hit,
                        # Token counts reported by Ollama; None when not reported.
                        "prompt_tokens": llm_response.prompt_tokens,
                        "completion_tokens": llm_response.completion_tokens,
                        # Warning only (see llm_agent.CONTEXT_SATURATION_TOKENS).
                        "context_saturated": llm_response.context_saturated,
                    }
                    self._transition(TransitionEvent.CONTINUE)

                case State.ACTED:
                    patch_applied = apply_patch(self.file_path, self._raw_llm_output)
                    if not patch_applied:
                        print("[ACTED] Patcher failed — invalid markdown format")
                        current_metadata = {"patch_applied": False}
                        self._transition(TransitionEvent.HALT)
                    else:
                        print(f"[ACTED] Patch successfully written to {Path(self.file_path).name}")
                        current_metadata = {"patch_applied": True}
                        self.current_retry += 1
                        self._transition(TransitionEvent.CONTINUE)

                case State.TERMINATED:
                    break

            self.telemetry.stop_state_capture(current_metadata)

        final_code = Path(self.file_path).read_text(encoding="utf-8")
        self.telemetry.finalize_trace(
            self._terminated_successfully,
            self.initial_code_snapshot,
            final_code,
            extra_metrics={
                **self.trace_metadata,
                "reached_exit_zero": self._reached_exit_zero,
                # None: no validator (CLI/API); True/False: hidden validation verdict.
                "validated": (self._validated is True) if self.validator is not None else None,
                "validation_category": self._validation_category,
                "validation_detail": self._validation_detail,
            },
        )

        return self._terminated_successfully