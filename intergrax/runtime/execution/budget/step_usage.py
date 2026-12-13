# © Artur Czarnecki. All rights reserved.

"""Per-step usage read back from the active execution budget ledger (ECS-S5-42-P12).

The ledger is the only counter; this module only reads it twice (before and after a step)
and reports the difference. It never accumulates, caches or constant-fills usage.
"""

from __future__ import annotations

from dataclasses import dataclass

from intergrax.contracts.budget_usage_totals import BudgetUsageTotals
from intergrax.contracts.execution_budget_ledger_port import ExecutionBudgetConsumptionReaderPort
from intergrax.contracts.execution_identity import ExecutionId, peek_active_execution_id
from intergrax.contracts.runtime_cost import tokens_to_cost_units
from intergrax.runtime.execution.active_execution_budget import peek_active_execution_budget
from intergrax.runtime.execution.agent_runtime_io import RuntimeAnswer


@dataclass(frozen=True, slots=True)
class StepUsageMark:
    """Consumption of the active execution at the start of a step."""

    reader: ExecutionBudgetConsumptionReaderPort
    execution_id: ExecutionId
    before: BudgetUsageTotals


@dataclass(frozen=True, slots=True)
class StepUsage:
    """Measured usage of one step: the ledger difference between two reads."""

    input_tokens: int
    output_tokens: int
    total_tokens: int
    cost: float


def mark_step_usage() -> StepUsageMark | None:
    """Read the active execution's consumption; None when it cannot be measured."""
    execution_id = peek_active_execution_id()
    state = peek_active_execution_budget()
    if execution_id is None or state is None or state.execution_id != execution_id:
        return None
    ledger = state.ledger
    if not isinstance(ledger, ExecutionBudgetConsumptionReaderPort):
        return None
    before = ledger.read_execution_consumed(execution_id)
    if before is None:
        return None
    return StepUsageMark(reader=ledger, execution_id=execution_id, before=before)


def measure_step_usage(mark: StepUsageMark | None) -> StepUsage | None:
    """Usage since ``mark``; None when unknown (never a fabricated zero)."""
    if mark is None:
        return None
    after = mark.reader.read_execution_consumed(mark.execution_id)
    if after is None:
        return None
    delta = after.subtract(mark.before)
    if delta.input_tokens < 0 or delta.output_tokens < 0 or delta.total_tokens < 0 or delta.llm_calls < 0:
        return None
    if delta.llm_calls > 0 and delta.total_tokens == 0:
        # Calls were counted but no token usage was charged for them (provider reported none,
        # or the call failed): the cost of those calls is unknown, not zero.
        return None
    return StepUsage(
        input_tokens=delta.input_tokens,
        output_tokens=delta.output_tokens,
        total_tokens=delta.total_tokens,
        cost=tokens_to_cost_units(delta.total_tokens),
    )


def build_step_runtime_answer(
    *,
    run_id: str | None,
    answer: str,
    mark: StepUsageMark | None,
) -> RuntimeAnswer:
    """Typed answer carrying this step's measured usage, or unknown usage (None)."""
    runtime_answer = RuntimeAnswer(run_id=run_id, answer=answer)
    usage = measure_step_usage(mark)
    if usage is not None:
        runtime_answer.stats.input_tokens = usage.input_tokens
        runtime_answer.stats.output_tokens = usage.output_tokens
        runtime_answer.stats.total_tokens = usage.total_tokens
        runtime_answer.stats.extra["cost"] = usage.cost
    return runtime_answer
