# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42-P24 (F1) - reservation holds are exclusive, complete and booked on the right record."""

from __future__ import annotations

import random

import pytest
from intergrax.contracts.execution_identity import (
    ExecutionId,
    mint_attempt_id,
    mint_execution_id,
)
from intergrax.runtime.execution.budget.ledger import (
    ROOT_BUDGET_POOL_PARENT,
    InMemoryExecutionBudgetLedger,
    create_execution_budget_ledger,
)
from intergrax.runtime.execution.budget.models import (
    BudgetReservationScope,
    BudgetUsageTotals,
    ChildBudgetAllocationDecision,
    ExecutionBudgetAllocationMode,
    ExecutionBudgetError,
    ExecutionBudgetReservationError,
)
from intergrax.runtime.execution.budget.snapshot import (
    PersistedBudgetRecord,
    RunBudgetLedgerSnapshot,
)
from intergrax.runtime.nexus.budget.budget_models import RunBudget

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def _reserve(
    ledger: InMemoryExecutionBudgetLedger,
    parent: ExecutionId,
    request: RunBudget,
) -> ExecutionId:
    execution_id = mint_execution_id()
    ledger.grant_child_budget(
        execution_id=execution_id,
        parent_execution_id=parent,
        decision=ChildBudgetAllocationDecision(
            mode=ExecutionBudgetAllocationMode.RESERVED,
            reservation_request=request,
        ),
    )
    return execution_id


def _share(ledger: InMemoryExecutionBudgetLedger, parent: ExecutionId) -> ExecutionId:
    execution_id = mint_execution_id()
    ledger.grant_child_budget(
        execution_id=execution_id,
        parent_execution_id=parent,
        decision=ChildBudgetAllocationDecision(mode=ExecutionBudgetAllocationMode.SHARED),
    )
    return execution_id


def test_unreleased_reservation_holds_full_allowance_after_consumption() -> None:
    ledger = create_execution_budget_ledger(RunBudget(max_tool_calls=100))
    child = _reserve(ledger, ROOT_BUDGET_POOL_PARENT, RunBudget(max_tool_calls=30))
    ledger.consume_budget(child, BudgetUsageTotals(tool_calls=8))
    assert ledger.snapshot_root_available().max_tool_calls == 70
    ledger.release_child_budget(child)
    assert ledger.snapshot_root_available().max_tool_calls == 92


def test_second_sibling_cannot_reserve_units_the_first_already_spent() -> None:
    ledger = create_execution_budget_ledger(RunBudget(max_tool_calls=10))
    first = _reserve(ledger, ROOT_BUDGET_POOL_PARENT, RunBudget(max_tool_calls=10))
    ledger.consume_budget(first, BudgetUsageTotals(tool_calls=10))
    with pytest.raises(ExecutionBudgetReservationError):
        _reserve(ledger, ROOT_BUDGET_POOL_PARENT, RunBudget(max_tool_calls=10))
    ledger.release_child_budget(first)
    assert ledger.snapshot_root_available().max_tool_calls == 0


def test_shared_participant_cannot_consume_what_a_reserved_sibling_spent() -> None:
    ledger = create_execution_budget_ledger(RunBudget(max_tool_calls=10))
    first = _reserve(ledger, ROOT_BUDGET_POOL_PARENT, RunBudget(max_tool_calls=10))
    ledger.consume_budget(first, BudgetUsageTotals(tool_calls=10))
    shared = _share(ledger, ROOT_BUDGET_POOL_PARENT)
    with pytest.raises(ExecutionBudgetError):
        ledger.consume_budget(shared, BudgetUsageTotals(tool_calls=1))


def test_reservation_under_shared_parent_is_booked_on_the_reserved_ancestor() -> None:
    ledger = create_execution_budget_ledger(RunBudget(max_tool_calls=100))
    reserved = _reserve(ledger, ROOT_BUDGET_POOL_PARENT, RunBudget(max_tool_calls=10))
    shared = _share(ledger, reserved)
    first = _reserve(ledger, shared, RunBudget(max_tool_calls=10))
    ledger.consume_budget(first, BudgetUsageTotals(tool_calls=10))
    with pytest.raises(ExecutionBudgetReservationError):
        _reserve(ledger, shared, RunBudget(max_tool_calls=10))
    snapshot = {r.execution_id: r for r in ledger.export_snapshot(mint_attempt_id()).records}
    assert snapshot[reserved].child_reserved.tool_calls == 10
    assert snapshot[shared].child_reserved.tool_calls == 0
    ledger.release_child_budget(first)
    snapshot = {r.execution_id: r for r in ledger.export_snapshot(mint_attempt_id()).records}
    assert snapshot[reserved].child_reserved.tool_calls == 0
    assert snapshot[reserved].consumed.tool_calls == 10
    assert ledger.snapshot_reservation_remaining(reserved).max_tool_calls == 0
    # The first child's spend is committed to the reserved ancestor, so a new one has nothing left.
    with pytest.raises(ExecutionBudgetReservationError):
        _reserve(ledger, shared, RunBudget(max_tool_calls=1))


def test_nested_reservation_in_another_dimension_does_not_block_the_parent() -> None:
    ledger = create_execution_budget_ledger(RunBudget(max_llm_calls=10, max_tool_calls=10))
    parent = _reserve(ledger, ROOT_BUDGET_POOL_PARENT, RunBudget(max_llm_calls=5))
    child = _reserve(ledger, parent, RunBudget(max_tool_calls=3))
    ledger.consume_budget(parent, BudgetUsageTotals(llm_calls=1))
    assert ledger.snapshot_reservation_remaining(parent).max_llm_calls == 4
    assert ledger.snapshot_root_available().max_tool_calls == 7
    ledger.consume_budget(child, BudgetUsageTotals(tool_calls=3))
    ledger.release_child_budget(child)
    ledger.consume_budget(parent, BudgetUsageTotals(llm_calls=1))
    ledger.release_child_budget(parent)
    available = ledger.snapshot_root_available()
    assert available.max_tool_calls == 7
    assert available.max_llm_calls == 8


def test_nested_dimension_is_booked_on_next_ancestor_that_reserves_it() -> None:
    ledger = create_execution_budget_ledger(RunBudget(max_llm_calls=10, max_tool_calls=10))
    top = _reserve(ledger, ROOT_BUDGET_POOL_PARENT, RunBudget(max_tool_calls=6))
    middle = _reserve(ledger, top, RunBudget(max_llm_calls=4))
    leaf = _reserve(ledger, middle, RunBudget(max_tool_calls=2, max_llm_calls=1))
    records = {r.execution_id: r for r in ledger.export_snapshot(mint_attempt_id()).records}
    assert records[top].child_reserved.tool_calls == 2
    assert records[top].child_reserved.llm_calls == 0
    assert records[middle].child_reserved.llm_calls == 1
    assert records[middle].child_reserved.tool_calls == 0
    available = ledger.snapshot_root_available()
    assert available.max_tool_calls == 4
    assert available.max_llm_calls == 6
    ledger.consume_budget(leaf, BudgetUsageTotals(tool_calls=2, llm_calls=1))
    ledger.release_child_budget(leaf)
    records = {r.execution_id: r for r in ledger.export_snapshot(mint_attempt_id()).records}
    assert records[top].consumed.tool_calls == 2
    assert records[middle].consumed.llm_calls == 1
    assert records[top].child_reserved.tool_calls == 0
    assert records[middle].child_reserved.llm_calls == 0


def _legacy_snapshot(root_limits: RunBudget, *records: PersistedBudgetRecord) -> RunBudgetLedgerSnapshot:
    return RunBudgetLedgerSnapshot(
        schema_version=1,
        attempt_id=mint_attempt_id(),
        root_limits=root_limits,
        root_shared_consumed=BudgetUsageTotals(),
        root_permanent_consumed=BudgetUsageTotals(),
        records=records,
    )


def test_restore_of_previous_version_snapshot_is_not_more_permissive() -> None:
    reserved, shared, nested = mint_execution_id(), mint_execution_id(), mint_execution_id()
    scope = BudgetReservationScope(tool_calls=True)
    snapshot = _legacy_snapshot(
        RunBudget(max_tool_calls=100),
        PersistedBudgetRecord(
            execution_id=reserved,
            parent_execution_id=ROOT_BUDGET_POOL_PARENT,
            mode=ExecutionBudgetAllocationMode.RESERVED,
            allowance=BudgetUsageTotals(tool_calls=10),
            reserved_scope=scope,
            consumed=BudgetUsageTotals(tool_calls=4),
            # previous version: the nested hold was never booked here
            child_reserved=BudgetUsageTotals(),
            released=False,
        ),
        PersistedBudgetRecord(
            execution_id=shared,
            parent_execution_id=reserved,
            mode=ExecutionBudgetAllocationMode.SHARED,
            allowance=BudgetUsageTotals(),
            reserved_scope=BudgetReservationScope(),
            consumed=BudgetUsageTotals(),
            # previous version: booked on the direct (shared) parent
            child_reserved=BudgetUsageTotals(tool_calls=6),
            released=False,
        ),
        PersistedBudgetRecord(
            execution_id=nested,
            parent_execution_id=shared,
            mode=ExecutionBudgetAllocationMode.RESERVED,
            allowance=BudgetUsageTotals(tool_calls=6),
            reserved_scope=scope,
            consumed=BudgetUsageTotals(tool_calls=5),
            child_reserved=BudgetUsageTotals(),
            released=False,
        ),
    )
    ledger = create_execution_budget_ledger(snapshot.root_limits)
    ledger.restore_snapshot(snapshot)
    records = {r.execution_id: r for r in ledger.export_snapshot(snapshot.attempt_id).records}
    assert records[reserved].child_reserved.tool_calls == 6
    assert records[shared].child_reserved.tool_calls == 0
    # Root holds the full allowance of the top-level reservation, not allowance minus consumed.
    assert ledger.snapshot_root_available().max_tool_calls == 90
    # 10 allowance - 4 consumed - 6 held = nothing left for a new reservation.
    with pytest.raises(ExecutionBudgetReservationError):
        _reserve(ledger, shared, RunBudget(max_tool_calls=1))
    # Exact release: the nested record returns 6 and commits its 5.
    ledger.release_child_budget(nested)
    assert ledger.snapshot_reservation_remaining(reserved).max_tool_calls == 1


def test_restore_of_previous_version_snapshot_repairs_negative_cross_dimension_hold() -> None:
    parent, child = mint_execution_id(), mint_execution_id()
    snapshot = _legacy_snapshot(
        RunBudget(max_llm_calls=10, max_tool_calls=10),
        PersistedBudgetRecord(
            execution_id=parent,
            parent_execution_id=ROOT_BUDGET_POOL_PARENT,
            mode=ExecutionBudgetAllocationMode.RESERVED,
            allowance=BudgetUsageTotals(llm_calls=5),
            reserved_scope=BudgetReservationScope(llm_calls=True),
            consumed=BudgetUsageTotals(),
            child_reserved=BudgetUsageTotals(tool_calls=3),
            released=False,
        ),
        PersistedBudgetRecord(
            execution_id=child,
            parent_execution_id=parent,
            mode=ExecutionBudgetAllocationMode.RESERVED,
            allowance=BudgetUsageTotals(tool_calls=3),
            reserved_scope=BudgetReservationScope(tool_calls=True),
            consumed=BudgetUsageTotals(),
            child_reserved=BudgetUsageTotals(),
            released=False,
        ),
    )
    ledger = create_execution_budget_ledger(snapshot.root_limits)
    ledger.restore_snapshot(snapshot)
    available = ledger.snapshot_root_available()
    assert available.max_tool_calls == 7
    assert available.max_llm_calls == 5
    ledger.consume_budget(parent, BudgetUsageTotals(llm_calls=1))


def test_export_restore_round_trip_keeps_holds() -> None:
    ledger = create_execution_budget_ledger(RunBudget(max_llm_calls=10, max_tool_calls=10))
    top = _reserve(ledger, ROOT_BUDGET_POOL_PARENT, RunBudget(max_tool_calls=6))
    shared = _share(ledger, top)
    _reserve(ledger, shared, RunBudget(max_tool_calls=2, max_llm_calls=1))
    attempt = mint_attempt_id()
    exported = ledger.export_snapshot(attempt)
    other = create_execution_budget_ledger(exported.root_limits)
    other.restore_snapshot(exported)
    assert other.export_snapshot(attempt) == exported


_DIMENSIONS = ("tool_calls", "llm_calls", "total_tokens")
_LIMITS = {"tool_calls": 20, "llm_calls": 20, "total_tokens": 200}


def _max_of(budget: RunBudget, dim: str) -> int | None:
    """Typed read of the ``max_<dim>`` field of a budget."""
    match dim:
        case "tool_calls":
            return budget.max_tool_calls
        case "llm_calls":
            return budget.max_llm_calls
        case "total_tokens":
            return budget.max_total_tokens
    raise AssertionError(dim)


def _random_run(seed: int, steps: int) -> None:
    rng = random.Random(seed)
    ledger = create_execution_budget_ledger(RunBudget(**{f"max_{k}": v for k, v in _LIMITS.items()}))
    active: list[ExecutionId] = []
    parent_of: dict[ExecutionId, ExecutionId] = {}
    accepted = dict.fromkeys(_DIMENSIONS, 0)

    def check() -> None:
        available = ledger.snapshot_root_available()
        for dim in _DIMENSIONS:
            assert accepted[dim] <= _LIMITS[dim], (seed, dim)
            assert _max_of(available, dim) >= 0, (seed, dim)

    def leaves() -> list[ExecutionId]:
        parents = {parent_of[e] for e in active}
        return [e for e in active if e not in parents]

    for _ in range(steps):
        action = rng.choice(("reserve", "reserve", "share", "consume", "consume", "consume", "release"))
        if action in ("reserve", "share"):
            parent = rng.choice([ROOT_BUDGET_POOL_PARENT, *active])
            if action == "share":
                execution_id = _share(ledger, parent)
            else:
                dims = rng.sample(_DIMENSIONS, rng.randint(1, len(_DIMENSIONS)))
                request = RunBudget(**{f"max_{d}": rng.randint(1, _LIMITS[d] // 2) for d in dims})
                try:
                    execution_id = _reserve(ledger, parent, request)
                except ExecutionBudgetReservationError:
                    check()
                    continue
            active.append(execution_id)
            parent_of[execution_id] = parent
        elif action == "consume" and active:
            target = rng.choice(active)
            amounts = {d: rng.randint(0, 6) for d in rng.sample(_DIMENSIONS, rng.randint(1, 3))}
            try:
                ledger.consume_budget(target, BudgetUsageTotals(**amounts))
            except ExecutionBudgetError:
                check()
                continue
            for dim, value in amounts.items():
                accepted[dim] += value
        elif action == "release" and active:
            target = rng.choice(leaves())
            ledger.release_child_budget(target)
            active.remove(target)
        check()
        attempt = mint_attempt_id()
        exported = ledger.export_snapshot(attempt)
        mirror = create_execution_budget_ledger(exported.root_limits)
        mirror.restore_snapshot(exported)
        assert mirror.export_snapshot(attempt) == exported, seed

    while active:
        target = leaves()[-1]
        ledger.release_child_budget(target)
        active.remove(target)
        check()

    final = ledger.export_snapshot(mint_attempt_id())
    for record in final.records:
        assert record.child_reserved == BudgetUsageTotals(), seed
    available = ledger.snapshot_root_available()
    for dim in _DIMENSIONS:
        assert _max_of(available, dim) == _LIMITS[dim] - accepted[dim], (seed, dim)


@pytest.mark.parametrize("seed", [20240601, 7, 31337])
def test_randomized_sequences_keep_ledger_invariants(seed: int) -> None:
    _random_run(seed, steps=400)
