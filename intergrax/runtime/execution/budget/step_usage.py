# © Artur Czarnecki. All rights reserved.

"""Per-step usage of one ACP cognitive step (ECS-S5-42-P12, P27).

The ledger stays the only budget counter. This module additionally records, per step, the calls and
token usage that the governed consumption helpers charged while the step ran. The recorder is bound
to the step's own context, so concurrent steps of one execution do not share it, and every call is
counted: a call whose token usage was not reported makes the step's usage unknown instead of
under-counted. It never accumulates across steps, caches or constant-fills usage.
"""

from __future__ import annotations

import time
from contextvars import ContextVar
from dataclasses import dataclass

from intergrax.contracts.execution_budget_ledger_port import ExecutionBudgetConsumptionReaderPort
from intergrax.contracts.execution_identity import peek_active_execution_id
from intergrax.contracts.runtime_cost import tokens_to_cost_units
from intergrax.runtime.execution.active_execution_budget import peek_active_execution_budget
from intergrax.runtime.execution.agent_runtime_io import RuntimeAnswer


class _StepUsageRecorder:
    """Calls and token usage charged while one step ran."""

    __slots__ = ("calls", "usage_reports", "input_tokens", "output_tokens", "total_tokens")

    def __init__(self) -> None:
        self.calls = 0
        self.usage_reports = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0


_ACTIVE_RECORDER: ContextVar[_StepUsageRecorder | None] = ContextVar("igx_step_usage_recorder", default=None)


def record_llm_call_for_step() -> None:
    """Called by the governed consumption after one model call was charged to the ledger."""
    recorder = _ACTIVE_RECORDER.get()
    if recorder is not None:
        recorder.calls += 1


def record_llm_token_usage_for_step(*, input_tokens: int, output_tokens: int, total_tokens: int) -> None:
    """Called by the governed consumption after one call's token usage was charged to the ledger."""
    recorder = _ACTIVE_RECORDER.get()
    if recorder is not None:
        recorder.usage_reports += 1
        recorder.input_tokens += input_tokens
        recorder.output_tokens += output_tokens
        recorder.total_tokens += total_tokens


@dataclass(frozen=True, slots=True)
class StepUsageMark:
    """Recorder and start time of one step."""

    recorder: _StepUsageRecorder
    previous: _StepUsageRecorder | None
    started: float


@dataclass(frozen=True, slots=True)
class StepUsage:
    """Measured usage of one step."""

    input_tokens: int
    output_tokens: int
    total_tokens: int
    cost: float
    duration_ms: int


def mark_step_usage() -> StepUsageMark | None:
    """Start measuring the active execution's step; None when it cannot be measured."""
    execution_id = peek_active_execution_id()
    state = peek_active_execution_budget()
    if execution_id is None or state is None or state.execution_id != execution_id:
        return None
    ledger = state.ledger
    if not isinstance(ledger, ExecutionBudgetConsumptionReaderPort):
        return None
    if ledger.read_execution_consumed(execution_id) is None:
        return None
    recorder = _StepUsageRecorder()
    previous = _ACTIVE_RECORDER.get()
    _ACTIVE_RECORDER.set(recorder)
    return StepUsageMark(recorder=recorder, previous=previous, started=time.perf_counter())


def measure_step_usage(mark: StepUsageMark | None) -> StepUsage | None:
    """Usage of the step that began at ``mark``; None when unknown (never a fabricated zero)."""
    if mark is None:
        return None
    duration_ms = int((time.perf_counter() - mark.started) * 1000)
    if _ACTIVE_RECORDER.get() is mark.recorder:
        _ACTIVE_RECORDER.set(mark.previous)
    recorder = mark.recorder
    if recorder.usage_reports != recorder.calls:
        # A call without reported token usage (or usage without its call): the step's cost is
        # unknown, not the sum of the calls that happened to report.
        return None
    if recorder.calls > 0 and recorder.total_tokens == 0:
        # Calls were counted but no token usage was charged for them (provider reported none).
        return None
    return StepUsage(
        input_tokens=recorder.input_tokens,
        output_tokens=recorder.output_tokens,
        total_tokens=recorder.total_tokens,
        cost=tokens_to_cost_units(recorder.total_tokens),
        duration_ms=duration_ms,
    )


def build_step_runtime_answer(
    *,
    run_id: str | None,
    answer: str,
    mark: StepUsageMark | None,
) -> RuntimeAnswer:
    """Typed answer carrying this step's measured usage, or unknown usage (None).

    The per-model report has no per-step source (the ledger holds no model attribution); it is
    attached at run end from the LLM usage tracker (``RuntimeState.finalize_llm_tracker``).
    """
    runtime_answer = RuntimeAnswer(run_id=run_id, answer=answer)
    usage = measure_step_usage(mark)
    if usage is not None:
        runtime_answer.stats.input_tokens = usage.input_tokens
        runtime_answer.stats.output_tokens = usage.output_tokens
        runtime_answer.stats.total_tokens = usage.total_tokens
        runtime_answer.stats.duration_ms = usage.duration_ms
        runtime_answer.stats.extra["cost"] = usage.cost
    return runtime_answer
