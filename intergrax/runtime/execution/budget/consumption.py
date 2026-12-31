# © Artur Czarnecki. All rights reserved.

"""Canonical runtime budget consumption helpers (UE-8B2)."""

from __future__ import annotations

import time

from intergrax.contracts.execution_identity import peek_active_execution_id, require_active_execution_id
from intergrax.runtime.execution.active_execution_budget import require_active_execution_budget
from intergrax.runtime.execution.budget.call_charge_context import (
    active_call_route,
    note_call_charged,
    note_call_cost_charged,
)
from intergrax.runtime.execution.budget.ledger import ROOT_BUDGET_POOL_PARENT, ledger_tracks_cost
from intergrax.runtime.execution.budget.models import BudgetUsageTotals, ExecutionBudgetError
from intergrax.runtime.execution.budget.step_usage import record_llm_call_for_step, record_llm_token_usage_for_step
from intergrax.runtime.execution.budget.wall_time_checkpoint import wall_time_delta_since_checkpoint


def _consume_governed(amounts: BudgetUsageTotals) -> None:
    if peek_active_execution_id() is None:
        return
    budget_state = require_active_execution_budget()
    execution_id = require_active_execution_id()
    if budget_state.execution_id != execution_id:
        raise RuntimeError("active execution budget execution_id mismatch")
    ledger = budget_state.ledger
    ledger.ensure_shared_participant(
        execution_id,
        parent_execution_id=ROOT_BUDGET_POOL_PARENT,
    )
    ledger.consume_budget(execution_id, amounts)


def _assert_new_work_admissible() -> None:
    """Refuse to start work after the deadline of the active execution, or with no cost budget left."""
    if peek_active_execution_id() is None:
        return
    state = require_active_execution_budget()
    deadline = state.global_deadline_monotonic
    if deadline is not None and time.monotonic() >= deadline:
        raise ExecutionBudgetError("execution deadline passed: no new work is admitted")
    if ledger_tracks_cost(state.ledger):
        refusal = state.ledger.cost_admission_error(require_active_execution_id())
        if refusal is not None:
            raise ExecutionBudgetError(refusal)


def _charge_model_cost(*, provider: str, model_id: str, input_tokens: int, output_tokens: int) -> str | None:
    """Price one completed call and record it; returns why the cost limit no longer holds, else None."""
    if peek_active_execution_id() is None:
        return None
    state = require_active_execution_budget()
    ledger = state.ledger
    if not ledger_tracks_cost(ledger):
        return None
    execution_id = require_active_execution_id()
    if not (input_tokens or output_tokens) and active_call_route() is not None:
        # An admitted call that reported no usage is charged at its reserved worst case when it settles.
        return None
    if not model_id:
        provider, model_id = active_call_route() or ("", "")
    ledger.ensure_shared_participant(execution_id, parent_execution_id=ROOT_BUDGET_POOL_PARENT)
    # A call that reported no usage spent an unknown amount, not nothing.
    micros = (
        ledger.price_call(provider=provider, model_id=model_id, input_tokens=input_tokens, output_tokens=output_tokens)
        if input_tokens or output_tokens
        else None
    )
    refusal = ledger.charge_cost(execution_id, micros)
    if micros is not None:
        note_call_cost_charged(micros)
    return refusal


def consume_llm_call() -> None:
    """Charge one real provider/model invocation."""
    _assert_new_work_admissible()
    _consume_governed(BudgetUsageTotals(llm_calls=1))
    record_llm_call_for_step()


def consume_llm_token_usage(
    *,
    input_tokens: int,
    output_tokens: int,
    total_tokens: int,
    provider: str = "",
    model_id: str = "",
) -> None:
    """Charge normalized token usage and its price for one completed provider call.

    ``provider`` and ``model_id`` default to the route of the admitted call in progress. The price is
    recorded first: money already spent is kept even when a token grant refuses the usage.
    """
    refusal = _charge_model_cost(
        provider=provider, model_id=model_id, input_tokens=input_tokens, output_tokens=output_tokens
    )
    _consume_governed(
        BudgetUsageTotals(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
        )
    )
    record_llm_token_usage_for_step(input_tokens=input_tokens, output_tokens=output_tokens, total_tokens=total_tokens)
    note_call_charged(total_tokens)
    if refusal is not None:
        raise ExecutionBudgetError(refusal)


def consume_tool_call() -> None:
    """Charge one real tool invocation."""
    _assert_new_work_admissible()
    _consume_governed(BudgetUsageTotals(tool_calls=1))


def consume_rag_invocation() -> None:
    """Charge one real RAG retrieval invocation."""
    _assert_new_work_admissible()
    _consume_governed(BudgetUsageTotals(rag_invocations=1))


def consume_websearch_invocation() -> None:
    """Charge one real websearch invocation."""
    _assert_new_work_admissible()
    _consume_governed(BudgetUsageTotals(websearch_invocations=1))


def consume_planner_iteration() -> None:
    """Charge one bounded planner iteration."""
    _assert_new_work_admissible()
    _consume_governed(BudgetUsageTotals(planner_iterations=1))


def consume_replan() -> None:
    """Charge one real replan request."""
    _assert_new_work_admissible()
    _consume_governed(BudgetUsageTotals(replans=1))


def consume_wall_time_delta(elapsed_seconds: float) -> None:
    """Charge only positive wall-time delta since the last canonical accounting point."""
    delta = wall_time_delta_since_checkpoint(elapsed_seconds)
    if delta <= 0.0:
        return
    _consume_governed(BudgetUsageTotals(wall_time_seconds=delta))
