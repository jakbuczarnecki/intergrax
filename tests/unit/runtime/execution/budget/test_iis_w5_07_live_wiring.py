# © Artur Czarnecki. All rights reserved.

"""IIS-W5-07 live wiring — cost limit composition, cost-only admission and closure by the root runtime."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from dataclasses import dataclass

import pytest
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.contracts.execution_identity import (
    ExecutionId,
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
    reset_active_execution_identity,
)
from intergrax.runtime.execution.active_execution_budget import (
    ActiveExecutionBudgetState,
    bind_active_execution_budget,
    require_active_execution_budget,
    reset_active_execution_budget,
)
from intergrax.runtime.execution.budget.aggregate_accounting import ModelPrice, StaticPriceSource
from intergrax.runtime.execution.budget.call_bound import (
    COST_ONLY_DEFAULT_OUTPUT_TOKENS,
    activate_admission,
    admit_cost_only_call,
    deactivate_admission,
)
from intergrax.runtime.execution.budget.consumption import consume_llm_token_usage
from intergrax.runtime.execution.budget.ledger import (
    ROOT_BUDGET_POOL_PARENT,
    InMemoryExecutionBudgetLedger,
    RunBudgetExecutionBudgetLedgerFactory,
    fixed_execution_budget_ledger_factory,
)
from intergrax.runtime.execution.budget.models import (
    BudgetUsageTotals,
    ChildBudgetAllocationDecision,
    ExecutionBudgetAllocationMode,
    ExecutionBudgetError,
)
from intergrax.runtime.execution.budget.persistence import decode_run_budget_snapshot, encode_run_budget_snapshot
from intergrax.runtime.execution.deadline_scope import peek_active_execution_deadline_projection
from intergrax.runtime.execution.runtime import ExecutionRuntime, RootExecutionContext
from intergrax.runtime.governance.active_execution_authority import (
    bind_active_execution_authority,
    reset_active_execution_authority,
)
from intergrax.runtime.nexus.budget.budget_enforcer import BudgetExceededError
from intergrax.runtime.nexus.budget.budget_models import RunBudget

pytestmark = pytest.mark.unit

# 1000 millionths per input token, 2000 per output token.
_PRICES = StaticPriceSource({"m": ModelPrice(price_ref="t", input_per_1k=1.0, output_per_1k=2.0)})


def test_run_budget_cost_limit_reaches_the_ledger_and_survives_persistence() -> None:
    ledger = RunBudgetExecutionBudgetLedgerFactory(prices=_PRICES).create_ledger(RunBudget(max_cost_micros=500))

    assert ledger.cost_available_micros(mint_execution_id()) == 500
    snapshot = ledger.export_snapshot(mint_attempt_id())
    assert decode_run_budget_snapshot(encode_run_budget_snapshot(snapshot)) == snapshot


def test_budget_without_cost_limit_keeps_its_payload_and_loads_no_price_source() -> None:
    ledger = RunBudgetExecutionBudgetLedgerFactory().create_ledger(RunBudget(max_total_tokens=1))

    raw = encode_run_budget_snapshot(ledger.export_snapshot(mint_attempt_id()))

    assert b"max_cost_micros" not in raw
    assert not ledger.cost_tracked()


def test_child_reservation_request_reserves_cost() -> None:
    ledger = InMemoryExecutionBudgetLedger(root_limits=RunBudget(max_cost_micros=100), prices=_PRICES)
    child = mint_execution_id()
    ledger.grant_child_budget(
        execution_id=child,
        parent_execution_id=mint_execution_id(),
        decision=ChildBudgetAllocationDecision(
            mode=ExecutionBudgetAllocationMode.RESERVED,
            reservation_request=RunBudget(max_cost_micros=60),
        ),
    )

    assert ledger.cost_available_micros(mint_execution_id()) == 40


@pytest.fixture
def limited_root() -> Iterator[tuple[InMemoryExecutionBudgetLedger, ExecutionId]]:
    ledger = InMemoryExecutionBudgetLedger(root_limits=RunBudget(max_cost_micros=10_000_000), prices=_PRICES)
    execution = mint_execution_id()
    identity = bind_active_execution_identity(
        run_id=mint_run_id(), attempt_id=mint_attempt_id(), execution_id=execution
    )
    authority = bind_active_execution_authority(ParentExecutionAuthority.unrestricted_root())
    budget = bind_active_execution_budget(
        ActiveExecutionBudgetState(execution_id=execution, mode=ExecutionBudgetAllocationMode.SHARED, ledger=ledger)
    )
    yield ledger, execution
    reset_active_execution_budget(budget)
    reset_active_execution_authority(authority)
    reset_active_execution_identity(identity)


def test_call_without_token_bound_is_capped_and_reserved(
    limited_root: tuple[InMemoryExecutionBudgetLedger, ExecutionId],
) -> None:
    ledger, _ = limited_root

    admission = admit_cost_only_call(None, args=(), kwargs={}, route=("p", "m"))

    assert admission is not None
    assert admission.max_tokens == COST_ONLY_DEFAULT_OUTPUT_TOKENS
    assert ledger.call_cost_book.reserved_micros > 0
    admission.settle(completed=False)
    assert ledger.call_cost_book.reserved_micros == 0
    assert ledger.cost_consumed_micros()


def test_call_on_an_unpriced_route_is_refused(
    limited_root: tuple[InMemoryExecutionBudgetLedger, ExecutionId],
) -> None:
    with pytest.raises(BudgetExceededError):
        admit_cost_only_call(10, args=(), kwargs={}, route=("p", "unknown"))


def test_admitted_call_without_reported_usage_is_charged_at_worst_case_not_as_unknown(
    limited_root: tuple[InMemoryExecutionBudgetLedger, ExecutionId],
) -> None:
    ledger, _ = limited_root
    admission = admit_cost_only_call(10, args=(), kwargs={}, route=("p", "m"))
    assert admission is not None
    active = activate_admission(admission)
    try:
        consume_llm_token_usage(input_tokens=0, output_tokens=0, total_tokens=0, provider="p", model_id="m")
    finally:
        deactivate_admission(active)

    admission.settle(completed=True)

    assert ledger.cost_consumed_micros() == admission.reserved_cost_micros


@dataclass(frozen=True, slots=True)
class _Request:
    label: str = "r"


def _root_context() -> RootExecutionContext:
    return RootExecutionContext(
        run_id=mint_run_id(),
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
        authority=ParentExecutionAuthority.unrestricted_root(),
        tenant_id="t",
        task_id=mint_task_id(),
    )


class _CancelledDelegate:
    """Dispatches one unit of work, then is cancelled."""

    async def execute(self, request: _Request) -> None:
        state = require_active_execution_budget()
        state.ledger.ensure_shared_participant(state.execution_id, parent_execution_id=ROOT_BUDGET_POOL_PARENT)
        raise asyncio.CancelledError


def test_cancelled_root_is_closed_and_still_records_dispatched_usage() -> None:
    ledger = InMemoryExecutionBudgetLedger(root_limits=RunBudget(), cost_limit_micros=10_000_000, prices=_PRICES)
    runtime = ExecutionRuntime(_CancelledDelegate(), ledger_factory=fixed_execution_budget_ledger_factory(ledger))
    context = _root_context()

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(runtime.execute(_Request(), context))

    execution = context.execution_id
    with pytest.raises(ExecutionBudgetError):
        ledger.consume_budget(execution, BudgetUsageTotals(llm_calls=1))
    assert ledger.charge_cost(execution, 5) is None
    ledger.consume_budget(execution, BudgetUsageTotals(total_tokens=5))
    assert ledger.cost_consumed_micros() == 5


class _ProjectionDelegate:
    async def execute(self, request: _Request) -> float | None:
        projection = peek_active_execution_deadline_projection()
        assert require_active_execution_budget().global_deadline_monotonic is not None
        return None if projection is None else projection.global_deadline_monotonic


def test_wall_only_limit_binds_a_deadline_projection() -> None:
    runtime = ExecutionRuntime(_ProjectionDelegate(), run_budget=RunBudget(max_wall_time_seconds=30.0))

    assert asyncio.run(runtime.execute(_Request(), _root_context())) is not None


@pytest.mark.parametrize(
    ("limit", "requested", "expected"),
    [(None, None, None), (100, 60, 60), (100, None, 0), (100, 100, 100)],
)
def test_child_allowance_carries_the_cost_reservation(limit, requested, expected) -> None:
    ledger = InMemoryExecutionBudgetLedger(root_limits=RunBudget(max_cost_micros=limit), prices=_PRICES)

    grant = ledger.grant_child_budget(
        execution_id=mint_execution_id(),
        parent_execution_id=mint_execution_id(),
        decision=ChildBudgetAllocationDecision(
            mode=ExecutionBudgetAllocationMode.RESERVED,
            reservation_request=RunBudget(max_llm_calls=1, max_cost_micros=requested),
        ),
    )

    assert grant.reservation_allowance is not None
    assert grant.reservation_allowance.max_cost_micros == expected
