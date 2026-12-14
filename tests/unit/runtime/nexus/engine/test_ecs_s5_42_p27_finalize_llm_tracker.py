# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42-P27 - the LLM usage tracker is finalized at run end and never overwrites unknown with zero."""

from __future__ import annotations

import asyncio
import inspect
from types import SimpleNamespace

import pytest
from intergrax.llm_adapters.contracts.llm_usage_report import LLMUsageReport
from intergrax.llm_adapters.contracts.llm_usage_stats import LLMRunStats
from intergrax.runtime.execution.agent_runtime_io import RuntimeAnswer
from intergrax.runtime.nexus.engine.runtime_state import RuntimeState
from intergrax.runtime.nexus.uaep.uaep_executor import UAEPExecutor

pytestmark = pytest.mark.unit


def _state(total: LLMRunStats) -> SimpleNamespace:
    report = LLMUsageReport(run_id="r", total=total, entries=[], by_provider_model={}, adapter_instance_ids={})
    return SimpleNamespace(
        llm_usage_tracker=SimpleNamespace(build_report=lambda: report),
        trace_event=lambda **_k: None,
        run_id="r",
        context=SimpleNamespace(config=SimpleNamespace(enable_llm_usage_collection=False)),
    )


def _finalize(state: SimpleNamespace, answer: RuntimeAnswer) -> None:
    request = SimpleNamespace(session_id="s", user_id="u")
    asyncio.run(RuntimeState.finalize_llm_tracker(state, request, answer))  # type: ignore[arg-type]


def test_run_end_calls_finalize_llm_tracker() -> None:
    assert "finalize_llm_tracker" in inspect.getsource(UAEPExecutor.execute)


def test_finalize_attaches_report_and_run_totals_when_adapters_made_calls() -> None:
    answer = RuntimeAnswer(run_id="r", answer="a")
    _finalize(_state(LLMRunStats(calls=2, input_tokens=7, output_tokens=3, total_tokens=10, duration_ms=40)), answer)
    assert answer.llm_usage_report is not None
    assert (answer.stats.total_tokens, answer.stats.duration_ms) == (10, 40)


def test_finalize_without_any_call_keeps_unknown_stats_instead_of_writing_zero() -> None:
    answer = RuntimeAnswer(run_id="r", answer="a")
    _finalize(_state(LLMRunStats()), answer)
    assert answer.llm_usage_report is not None
    assert answer.stats.total_tokens is None
    assert "cost" not in answer.stats.extra
