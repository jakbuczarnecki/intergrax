# © Artur Czarnecki. All rights reserved.
# Integrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from intergrax.llm.messages import ChatMessage, compute_model_facing_messages_hash
from intergrax.llm_adapters.contracts.llm_provider import llm_provider_slug
from intergrax.llm_adapters.contracts.llm_usage_stats import (
    LLMRunStats,
    LLMRunStatsReader,
    LLMUsageTrackable,
)

if TYPE_CHECKING:
    from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter


def require_llm_usage_trackable(candidate: object) -> LLMUsageTrackable:
    """Runtime guard for ``LLMUsageTrackable`` before usage-tracker registration."""
    if not isinstance(candidate, LLMUsageTrackable):
        raise TypeError(
            "LLMUsageTracker.register_adapter requires LLMUsageTrackable (provider, model, and usage stats reader)"
        )
    return candidate


class LLMAdapterUsageLog(LLMRunStatsReader):
    def __init__(self) -> None:
        self._run_stats: dict[str, LLMRunStats] = {}
        # Per-run, per-model token tally: the canonical per-call usage an owner re-prices (AHS-XP-02).
        self._run_model_usage: dict[str, dict[str, tuple[int, int]]] = {}
        # The same tally keyed by (provider, model): a route is priced on its own provider.
        self._run_route_usage: dict[str, dict[tuple[str, str], tuple[int, int]]] = {}

    def begin_call(
        self,
        run_id: str | None = None,
        *,
        adapter: LLMAdapter | None = None,
        messages: Sequence[ChatMessage] | None = None,
    ) -> LLMCallStats:
        """
        Begin one LLM call (not the whole runtime.run()).

        Returns a per-call context object, safe for nested/parallel use
        because it is local to the caller.

        When ``adapter`` is passed, provider/model are attached for observability metrics.
        """
        from intergrax.runtime.execution.budget.consumption import consume_llm_call

        consume_llm_call()
        rid = run_id or "general"
        if rid not in self._run_stats:
            self._run_stats[rid] = LLMRunStats()
        call = LLMCallStats(run_id=rid)
        if adapter is not None:
            call.provider = llm_provider_slug(adapter.provider)
            call.model = str(adapter.model or "")
        if messages is not None:
            call.model_input_messages_hash = compute_model_facing_messages_hash(messages)
        else:
            from intergrax.runtime.llm.model_call_attribution import (
                peek_pending_model_input_messages_hash,
            )

            pending = peek_pending_model_input_messages_hash()
            if pending:
                call.model_input_messages_hash = pending
        return call

    def end_call(
        self,
        call: LLMCallStats,
        *,
        input_tokens: int,
        output_tokens: int,
        success: bool = True,
        error_type: str | None = None,
        finish_reason: str | None = None,
    ) -> None:
        """
        Finish one LLM call and aggregate into per-run stats.
        """
        from intergrax.runtime.execution.budget.consumption import consume_llm_token_usage

        dt_ms = int((time.perf_counter() - call.t0) * 1000)

        call.input_tokens = int(input_tokens or 0)
        call.output_tokens = int(output_tokens or 0)
        call.total_tokens = call.input_tokens + call.output_tokens
        call.duration_ms = dt_ms

        call.success = bool(success)
        call.error_type = error_type
        call.finish_reason = finish_reason

        consume_llm_token_usage(
            input_tokens=call.input_tokens,
            output_tokens=call.output_tokens,
            total_tokens=call.total_tokens,
            provider=call.provider,
            model_id=call.model,
        )

        st = self._run_stats.get(call.run_id)
        if st is None:
            st = LLMRunStats()
            self._run_stats[call.run_id] = st

        by_model = self._run_model_usage.setdefault(call.run_id, {})
        prior_in, prior_out = by_model.get(call.model, (0, 0))
        by_model[call.model] = (prior_in + call.input_tokens, prior_out + call.output_tokens)
        by_route = self._run_route_usage.setdefault(call.run_id, {})
        route = (call.provider or "", call.model)
        route_in, route_out = by_route.get(route, (0, 0))
        by_route[route] = (route_in + call.input_tokens, route_out + call.output_tokens)

        st.calls += 1
        st.input_tokens += call.input_tokens
        st.output_tokens += call.output_tokens
        st.total_tokens += call.total_tokens
        st.duration_ms += call.duration_ms

        if not call.success:
            st.errors += 1

        if call.provider:
            from intergrax.llm_adapters.tracking.metrics import record_llm_call

            record_llm_call(
                provider=call.provider,
                model=call.model or "",
                run_id=call.run_id,
                input_tokens=call.input_tokens,
                output_tokens=call.output_tokens,
                duration_ms=call.duration_ms,
                success=call.success,
                error_type=call.error_type,
            )

        from intergrax.runtime.events.llm_call_recording import maybe_record_llm_call_from_usage_end

        maybe_record_llm_call_from_usage_end(
            run_id=call.run_id,
            provider=call.provider,
            model=call.model or "",
            input_tokens=call.input_tokens,
            output_tokens=call.output_tokens,
            success=call.success,
            finish_reason=call.finish_reason,
            model_input_messages_hash=call.model_input_messages_hash,
        )

    def get_run_stats(self, run_id: str | None = None) -> LLMRunStats | None:
        """
        Get aggregated stats for a given run_id.
        Returns None if no stats exist for that run_id.
        """
        rid = run_id or "general"
        st = self._run_stats.get(rid)

        if st is None:
            return LLMRunStats(
                calls=0,
                input_tokens=0,
                output_tokens=0,
                total_tokens=0,
                duration_ms=0,
                errors=0,
            )

        return LLMRunStats(
            calls=st.calls,
            input_tokens=st.input_tokens,
            output_tokens=st.output_tokens,
            total_tokens=st.total_tokens,
            duration_ms=st.duration_ms,
            errors=st.errors,
        )

    def get_run_model_usage(self, run_id: str) -> dict[str, tuple[int, int]] | None:
        """Input and output tokens per model of one run; ``None`` when the run recorded no call.

        A call made without an attributed model is keyed by the empty string: the consumer must
        treat such usage as not priceable.
        """
        usage = self._run_model_usage.get(run_id)
        return None if usage is None else dict(usage)

    def get_run_route_usage(self, run_id: str) -> dict[tuple[str, str], tuple[int, int]] | None:
        """Input and output tokens per (provider, model) of one run; ``None`` when no call was recorded.

        A provider or model that was not attributed is the empty string; such usage is not priceable.
        """
        usage = self._run_route_usage.get(run_id)
        return None if usage is None else dict(usage)

    def known_run_ids(self) -> tuple[str, ...]:
        return tuple(self._run_model_usage)

    def get_all_run_stats(self) -> dict[str, LLMRunStats]:
        """
        Get a shallow copy of all aggregated run stats.
        """
        return dict(self._run_stats)

    def reset_run_stats(self, run_id: str | None = None) -> None:
        """
        Reset stats for a specific run_id (or 'general' if None).
        """
        if run_id is None:
            self._run_stats.clear()
            self._run_model_usage.clear()
            self._run_route_usage.clear()
            return

        rid = run_id or "general"
        self._run_stats.pop(rid, None)
        self._run_model_usage.pop(rid, None)
        self._run_route_usage.pop(rid, None)

    def export_run_stats_dict(self, run_id: str | None = None) -> dict[str, Any]:
        """
        Export aggregated stats to a JSON-serializable dict.
        Helpful for trace / logging.
        """
        rid = run_id or "general"
        st = self._run_stats.get(rid)
        if st is None:
            return {
                "run_id": rid,
                "calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "duration_ms": 0,
                "errors": 0,
            }

        return {
            "run_id": rid,
            "calls": int(st.calls),
            "input_tokens": int(st.input_tokens),
            "output_tokens": int(st.output_tokens),
            "total_tokens": int(st.total_tokens),
            "duration_ms": int(st.duration_ms),
            "errors": int(st.errors),
        }


@dataclass
class LLMCallStats:
    run_id: str
    t0: float = field(default_factory=time.perf_counter)

    # filled on end
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    duration_ms: int = 0

    success: bool = True
    error_type: str | None = None

    # observability (set when begin_call(..., adapter=self))
    provider: str = ""
    model: str = ""
    model_input_messages_hash: str = ""
    finish_reason: str | None = None


__all__ = [
    "LLMAdapterUsageLog",
    "LLMCallStats",
    "LLMRunStats",
    "LLMRunStatsReader",
    "LLMUsageTrackable",
    "require_llm_usage_trackable",
]
