# © Artur Czarnecki. All rights reserved.

"""IIS-W5-07 — cost dimension, closure and restart of the canonical budget ledger."""

from __future__ import annotations

import threading
from collections.abc import Iterator

import pytest
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.contracts.execution_identity import (
    ExecutionId,
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    reset_active_execution_identity,
)
from intergrax.distributed.contracts.kv_store import DistributedKVStore
from intergrax.runtime.execution.active_execution_budget import (
    ActiveExecutionBudgetState,
    bind_active_execution_budget,
    reset_active_execution_budget,
)
from intergrax.runtime.execution.budget.aggregate_accounting import ModelPrice, StaticPriceSource
from intergrax.runtime.execution.budget.consumption import consume_llm_call, consume_llm_token_usage
from intergrax.runtime.execution.budget.ledger import (
    ROOT_BUDGET_POOL_PARENT,
    InMemoryExecutionBudgetLedger,
)
from intergrax.runtime.execution.budget.models import (
    BudgetUsageTotals,
    ChildBudgetAllocationDecision,
    ExecutionBudgetAllocationMode,
    ExecutionBudgetError,
    ExecutionBudgetReservationError,
)
from intergrax.runtime.execution.budget.persistence import (
    KvRunBudgetPersistence,
    create_durable_run_budget_ledger_factory,
    decode_run_budget_snapshot,
    encode_run_budget_snapshot,
)
from intergrax.runtime.governance.active_execution_authority import (
    bind_active_execution_authority,
    reset_active_execution_authority,
)
from intergrax.runtime.nexus.budget.budget_models import RunBudget

pytestmark = pytest.mark.unit

# 1.0 per 1000 input tokens, 2.0 per 1000 output tokens: 1000 and 2000 millionths per token.
_PRICES = StaticPriceSource({"m": ModelPrice(price_ref="t", input_per_1k=1.0, output_per_1k=2.0)})


class _KV(DistributedKVStore):
    def __init__(self) -> None:
        self._data: dict[tuple[str, str], bytes] = {}

    def get(self, tenant_id: str, key: str) -> bytes | None:
        return self._data.get((tenant_id, key))

    def set(self, tenant_id: str, key: str, value: bytes, *, ttl_seconds: int | None = None) -> None:
        self._data[(tenant_id, key)] = value

    def delete(self, tenant_id: str, key: str) -> None:
        self._data.pop((tenant_id, key), None)

    def compare_and_set(
        self,
        tenant_id: str,
        key: str,
        expected: bytes | None,
        new_value: bytes,
        *,
        ttl_seconds: int | None = None,
    ) -> bool:
        if self._data.get((tenant_id, key)) != expected:
            return False
        self._data[(tenant_id, key)] = new_value
        return True


def _ledger(limit: int | None = 100_000) -> InMemoryExecutionBudgetLedger:
    return InMemoryExecutionBudgetLedger(root_limits=RunBudget(), cost_limit_micros=limit, prices=_PRICES)


def _cost_child(micros: int) -> ChildBudgetAllocationDecision:
    return ChildBudgetAllocationDecision(mode=ExecutionBudgetAllocationMode.RESERVED, cost_reservation_micros=micros)


def _grant(ledger: InMemoryExecutionBudgetLedger, micros: int, parent: ExecutionId) -> ExecutionId:
    child = mint_execution_id()
    ledger.grant_child_budget(execution_id=child, parent_execution_id=parent, decision=_cost_child(micros))
    return child


def test_price_is_computed_from_the_price_source_and_unknown_is_none() -> None:
    ledger = _ledger()
    assert ledger.price_call(provider="p", model_id="m", input_tokens=10, output_tokens=5) == 20_000
    assert ledger.price_call(provider="p", model_id="other", input_tokens=10, output_tokens=5) is None


def test_concurrent_children_cannot_reserve_more_than_the_parent_holds() -> None:
    ledger = _ledger(100)
    root = mint_execution_id()
    granted: list[ExecutionId] = []

    def reserve() -> None:
        try:
            granted.append(_grant(ledger, 30, root))
        except ExecutionBudgetReservationError:
            pass

    threads = [threading.Thread(target=reserve) for _ in range(10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(granted) == 3
    assert ledger.cost_available_micros(mint_execution_id()) == 10


def test_unused_cost_reservation_is_released_exactly_once() -> None:
    ledger = _ledger(100)
    child = _grant(ledger, 60, mint_execution_id())
    assert ledger.charge_cost(child, 25) is None

    ledger.release_child_budget(child)

    assert ledger.cost_available_micros(mint_execution_id()) == 75
    assert ledger.cost_consumed_micros() == 25
    with pytest.raises(ExecutionBudgetReservationError):
        ledger.release_child_budget(child)
    with pytest.raises(ExecutionBudgetError):
        ledger.charge_cost(child, 1)
    assert ledger.cost_available_micros(mint_execution_id()) == 75


def test_overrun_is_recorded_and_visible_to_siblings_before_release() -> None:
    ledger = _ledger(100)
    child = _grant(ledger, 40, mint_execution_id())

    assert ledger.charge_cost(child, 70) == "cost budget exceeded"

    assert ledger.cost_available_micros(mint_execution_id()) == 30
    ledger.release_child_budget(child)
    assert ledger.cost_consumed_micros() == 70


def test_nested_reservation_is_backed_by_the_parent_and_blocks_its_release() -> None:
    ledger = _ledger(100)
    child = _grant(ledger, 50, mint_execution_id())
    with pytest.raises(ExecutionBudgetReservationError):
        _grant(ledger, 51, child)
    grandchild = _grant(ledger, 50, child)

    with pytest.raises(ExecutionBudgetReservationError):
        ledger.release_child_budget(child)
    ledger.release_child_budget(grandchild)
    ledger.release_child_budget(child)

    assert ledger.cost_available_micros(mint_execution_id()) == 100


def test_unknown_price_is_never_zero_under_a_limit() -> None:
    ledger = _ledger(100)
    execution = mint_execution_id()
    ledger.ensure_shared_participant(execution, parent_execution_id=ROOT_BUDGET_POOL_PARENT)

    assert ledger.charge_cost(execution, None) == "model price is unknown and a cost limit is set"

    assert ledger.cost_consumed_micros() is None
    assert ledger.cost_admission_error(execution) is not None
    with pytest.raises(ExecutionBudgetReservationError):
        _grant(ledger, 1, execution)


def test_closed_execution_admits_no_new_work_but_records_dispatched_usage() -> None:
    ledger = _ledger()
    child = _grant(ledger, 10, mint_execution_id())

    ledger.close_execution(child)

    with pytest.raises(ExecutionBudgetError):
        ledger.consume_budget(child, BudgetUsageTotals(llm_calls=1))
    with pytest.raises(ExecutionBudgetReservationError):
        _grant(ledger, 1, child)
    ledger.consume_budget(child, BudgetUsageTotals(total_tokens=5))
    ledger.release_child_budget(child)


def test_restart_restores_cost_reservations_consumption_and_closure() -> None:
    factory = create_durable_run_budget_ledger_factory(
        KvRunBudgetPersistence(_KV()), RunBudget(), cost_limit_micros=100, prices=_PRICES
    )
    run_id, attempt_id, root, child = mint_run_id(), mint_attempt_id(), mint_execution_id(), mint_execution_id()
    first = factory.create_ledger(tenant_id="t", run_id=run_id, attempt_id=attempt_id)
    first.grant_child_budget(execution_id=child, parent_execution_id=root, decision=_cost_child(60))
    first.charge_cost(child, 25)
    first.close_execution(child)

    restarted = factory.create_ledger(tenant_id="t", run_id=run_id, attempt_id=attempt_id)

    assert restarted.cost_available_micros(mint_execution_id()) == 40
    assert restarted.cost_available_micros(child) == 35
    with pytest.raises(ExecutionBudgetError):
        restarted.consume_budget(child, BudgetUsageTotals(llm_calls=1))

    redelivered = factory.create_ledger(tenant_id="t", run_id=run_id, attempt_id=mint_attempt_id())

    assert redelivered.cost_available_micros(mint_execution_id()) == 75


def test_snapshot_written_without_cost_still_decodes() -> None:
    snapshot = InMemoryExecutionBudgetLedger(root_limits=RunBudget()).export_snapshot(mint_attempt_id())
    raw = encode_run_budget_snapshot(snapshot)
    legacy = raw.replace(b'"closed":[],', b"").replace(
        b'"cost":{"consumed_micros":0,"holds":[],"limit_micros":null,"price_basis":null,"unknown_charges":0},', b""
    )

    assert legacy != raw
    assert decode_run_budget_snapshot(legacy) == snapshot


@pytest.fixture
def bound_root() -> Iterator[tuple[InMemoryExecutionBudgetLedger, ExecutionId]]:
    ledger = _ledger(100_000)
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


def test_usage_is_priced_and_an_unattributed_call_is_refused_under_a_limit(
    bound_root: tuple[InMemoryExecutionBudgetLedger, ExecutionId],
) -> None:
    ledger, _ = bound_root
    consume_llm_token_usage(input_tokens=10, output_tokens=5, total_tokens=15, provider="p", model_id="m")
    assert ledger.cost_consumed_micros() == 20_000

    with pytest.raises(ExecutionBudgetError):
        consume_llm_token_usage(input_tokens=1, output_tokens=1, total_tokens=2)
    with pytest.raises(ExecutionBudgetError):
        consume_llm_call()


def test_no_new_call_after_the_deadline() -> None:
    execution = mint_execution_id()
    identity = bind_active_execution_identity(
        run_id=mint_run_id(), attempt_id=mint_attempt_id(), execution_id=execution
    )
    budget = bind_active_execution_budget(
        ActiveExecutionBudgetState(
            execution_id=execution,
            mode=ExecutionBudgetAllocationMode.SHARED,
            ledger=_ledger(),
            global_deadline_monotonic=0.0,
        )
    )
    try:
        with pytest.raises(ExecutionBudgetError):
            consume_llm_call()
    finally:
        reset_active_execution_budget(budget)
        reset_active_execution_identity(identity)
