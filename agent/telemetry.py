from __future__ import annotations

import json
import time
from pathlib import Path
import difflib
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Optional, Tuple

@dataclass
class StateEvent:
    state: str
    cycle_index: int
    timestamp_offset_ms: float
    duration_ms: float
    metadata: dict

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

class TelemetryTracer:
    def __init__(self, job_id: str):
        self.job_id = job_id
        self.start_wall_time: float = time.perf_counter()
        self.trajectory: List[Dict[str, Any]] = []
        self.active_state: Optional[Dict[str, Any]] = None

    def start_state_capture(self, state_name: str, cycle_index: int) -> None:
        current_time = time.perf_counter()
        offset_ms = (current_time - self.start_wall_time) * 1000.0

        self.active_state = {
            "start_time_raw": current_time,
            "state_name": state_name,
            "cycle_index": cycle_index,
            "offset_ms": offset_ms,
            "metadata": {}
        }

    def stop_state_capture(self, metadata: dict) -> None:
        if self.active_state is None:
            raise RuntimeError("A state stop hook was fired without a corresponding start hook.")

        current_time = time.perf_counter()
        duration_ms = (current_time - self.active_state["start_time_raw"]) * 1000.0

        event_obj = StateEvent(
            state=self.active_state["state_name"],
            cycle_index=self.active_state["cycle_index"],
            timestamp_offset_ms=self.active_state["offset_ms"],
            duration_ms=duration_ms,
            metadata=metadata
        )

        self.trajectory.append(event_obj.to_dict())
        self.active_state = None

    @staticmethod
    def _estimate_tokens(payload: str) -> float:
        return len(payload) / 4.0

    def _summarize_token_usage(self) -> Dict[str, Any]:
        """Token counts across all LLM calls in this job.

        Uses the counts Ollama reported (prompt_tokens / completion_tokens in
        ACTION_SELECTED metadata). Where a count is missing, falls back to the
        len/4 estimate for that field. token_count_source records which was used:
        "ollama" (all reported), "estimated" (none reported), "mixed", or "none"
        when there were no LLM calls.
        """
        prompt_tokens = 0.0
        completion_tokens = 0.0
        reported_fields = 0
        estimated_fields = 0
        llm_calls = 0

        for event in self.trajectory:
            if event.get("state") != "ACTION_SELECTED":
                continue
            llm_calls += 1
            meta = event.get("metadata", {})

            for count_key, text_key in (("prompt_tokens", "prompt"), ("completion_tokens", "output")):
                count = meta.get(count_key)
                if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
                    value = float(count)
                    reported_fields += 1
                else:
                    value = self._estimate_tokens(meta.get(text_key, ""))
                    estimated_fields += 1

                if count_key == "prompt_tokens":
                    prompt_tokens += value
                else:
                    completion_tokens += value

        if llm_calls == 0:
            source = "none"
        elif estimated_fields == 0:
            source = "ollama"
        elif reported_fields == 0:
            source = "estimated"
        else:
            source = "mixed"

        return {
            "llm_calls": llm_calls,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "token_count_source": source,
        }

    def _calculate_metrics_and_deltas(self, initial_code: str, final_code: str) -> Tuple[float, float]:
        total_tokens = 0.0
        for event in self.trajectory:
            if event.get("state") == "ACTION_SELECTED":
                meta = event.get("metadata", {})
                prompt_payload = meta.get("prompt", "")
                output_payload = meta.get("output", "")

                total_tokens += self._estimate_tokens(prompt_payload)
                total_tokens += self._estimate_tokens(output_payload)

        matcher = difflib.SequenceMatcher(None, initial_code, final_code)
        ratio = matcher.ratio()
        delta_code_similarity = 1.0 - ratio

        return total_tokens, delta_code_similarity

    def _build_payload(self, success: bool, total_tokens: float, delta_code_similarity: float) -> dict:
        if total_tokens == 0.0:
            efficiency_score = 0.0
        else:
            efficiency_score = (delta_code_similarity / total_tokens) * 1000.0

        total_execution_time_ms = (time.perf_counter() - self.start_wall_time) * 1000.0

        if self.trajectory:
            total_retry_cycles = max(event["cycle_index"] for event in self.trajectory)
        else:
            total_retry_cycles = 0

        token_usage = self._summarize_token_usage()
        if token_usage["total_tokens"] > 0.0:
            code_change_per_1k_tokens = (delta_code_similarity / token_usage["total_tokens"]) * 1000.0
        else:
            code_change_per_1k_tokens = 0.0

        payload = {
            "job_id": self.job_id,
            "overall_metrics": {
                "total_execution_time_ms": total_execution_time_ms,
                "total_retry_cycles": total_retry_cycles,
                "success": success,
                # Legacy score, unchanged formula: code change (1 - similarity)
                # per 1k *estimated* (len/4) tokens. Kept so new runs stay
                # comparable with earlier ones. It measures how much code changed
                # per token, not token savings.
                "efficiency_score": efficiency_score,
                "estimated_tokens": total_tokens,
                "code_change_ratio": delta_code_similarity,
                # Same idea as the legacy score, but using token_usage below.
                "code_change_per_1k_tokens": code_change_per_1k_tokens,
                **token_usage,
            },
            "trajectory": self.trajectory
        }
        return payload

    def finalize_trace(
        self,
        success: bool,
        initial_code: str,
        final_code: str,
        extra_metrics: Optional[Dict[str, Any]] = None,
    ) -> Path:
        total_tokens, delta_code_similarity = self._calculate_metrics_and_deltas(initial_code, final_code)
        document_payload = self._build_payload(success, total_tokens, delta_code_similarity)
        if extra_metrics:
            # e.g. suite, benchmark, category, validated, validation_category
            document_payload["overall_metrics"].update(extra_metrics)

        base_dir = Path("data/telemetry")
        base_dir.mkdir(parents=True, exist_ok=True)

        file_path = base_dir / f"trace_{self.job_id}.json"
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(document_payload, f, indent=2)

        return file_path