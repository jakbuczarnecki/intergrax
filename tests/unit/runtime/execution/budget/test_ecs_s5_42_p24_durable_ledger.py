# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42-P24 (F12, F13) - durable ledger: one locked mutate+persist step; fenced when superseded."""

from __future__ import annotations

import threading

import pytest
from intergrax.contracts.execution_identity import (
    ExecutionId,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
)
from intergrax.distributed.contracts.kv_store import DistributedKVStore
from intergrax.runtime.execution.budget.ledger import ExecutionBudgetLedger
from intergrax.runtime.execution.budget.models import BudgetUsageTotals
from intergrax.runtime.execution.budget.persistence import (
    KvRunBudgetPersistence,
    StaleRunBudgetSnapshotWriteError,
    create_durable_run_budget_ledger_factory,
    decode_run_budget_snapshot,
)
from intergrax.runtime.nexus.budget.budget_models import RunBudget

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_TENANT = "tenant-p24"
_LIMIT = RunBudget(max_total_tokens=1000)


class _KV(DistributedKVStore):
    def __init__(self) -> None:
        self.data: dict[tuple[str, str], bytes] = {}
        self._lock = threading.Lock()
        self.cas_hook = None

    def get(self, tenant_id: str, key: str) -> bytes | None:
        with self._lock:
            return self.data.get((tenant_id, key))

    def set(self, tenant_id: str, key: str, value: bytes, *, ttl_seconds: int | None = None) -> None:
        del ttl_seconds
        with self._lock:
            self.data[(tenant_id, key)] = value

    def delete(self, tenant_id: str, key: str) -> None:
        with self._lock:
            self.data.pop((tenant_id, key), None)

    def compare_and_set(
        self,
        tenant_id: str,
        key: str,
        expected: bytes | None,
        new_value: bytes,
        *,
        ttl_seconds: int | None = None,
    ) -> bool:
        del ttl_seconds
        hook = self.cas_hook
        if hook is not None:
            hook()
        with self._lock:
            current = self.data.get((tenant_id, key))
            if current != expected:
                return False
            self.data[(tenant_id, key)] = new_value
            return True


def _open(kv: _KV, run_id, attempt_id) -> ExecutionBudgetLedger:
    factory = create_durable_run_budget_ledger_factory(KvRunBudgetPersistence(kv), _LIMIT)
    return factory.create_ledger(_LIMIT, tenant_id=_TENANT, run_id=run_id, attempt_id=attempt_id)


def _participant(ledger: ExecutionBudgetLedger) -> ExecutionId:
    execution_id = mint_execution_id()
    ledger.ensure_shared_participant(execution_id, parent_execution_id=mint_execution_id())
    return execution_id


def _stored_snapshot(kv: _KV, run_id):
    (raw,) = [v for (_, key), v in kv.data.items() if str(run_id) in key]
    return decode_run_budget_snapshot(raw)


def test_concurrent_consumption_in_one_run_is_one_locked_step() -> None:
    kv = _KV()
    run_id = mint_run_id()
    ledger = _open(kv, run_id, mint_attempt_id())
    first, second = _participant(ledger), _participant(ledger)

    first_in_cas = threading.Event()
    release_first = threading.Event()
    calls: list[int] = []

    def hook() -> None:
        calls.append(1)
        if len(calls) == 1:
            first_in_cas.set()
            release_first.wait(timeout=5)

    errors: list[BaseException] = []

    def consume(execution_id: ExecutionId) -> None:
        try:
            ledger.consume_budget(execution_id, BudgetUsageTotals(total_tokens=10))
        except BaseException as exc:  # noqa: BLE001 - the test asserts on the collected errors
            errors.append(exc)

    kv.cas_hook = hook
    t1 = threading.Thread(target=consume, args=(first,))
    t1.start()
    assert first_in_cas.wait(timeout=5)
    t2 = threading.Thread(target=consume, args=(second,))
    t2.start()
    # Without one lock across mutate and persist the second thread finishes (and stores state that
    # already holds the first charge) while the first is still inside its compare-and-set.
    t2.join(timeout=0.5)
    release_first.set()
    t1.join(timeout=5)
    t2.join(timeout=5)
    assert not t1.is_alive()
    assert not t2.is_alive()

    assert errors == []
    assert ledger.snapshot_root_available().max_total_tokens == 980
    assert _stored_snapshot(kv, run_id).root_shared_consumed.total_tokens == 20


def test_superseded_ledger_refuses_every_later_write() -> None:
    kv = _KV()
    run_id = mint_run_id()
    old = _open(kv, run_id, mint_attempt_id())
    participant = _participant(old)
    live = _open(kv, run_id, mint_attempt_id())
    live_participant = _participant(live)
    stored_before = _stored_snapshot(kv, run_id)

    with pytest.raises(StaleRunBudgetSnapshotWriteError):
        old.consume_budget(participant, BudgetUsageTotals(total_tokens=1))
    with pytest.raises(StaleRunBudgetSnapshotWriteError):
        old.consume_budget(participant, BudgetUsageTotals(total_tokens=1))
    with pytest.raises(StaleRunBudgetSnapshotWriteError):
        old.ensure_shared_participant(mint_execution_id(), parent_execution_id=mint_execution_id())
    with pytest.raises(StaleRunBudgetSnapshotWriteError):
        old.release_child_budget(participant)

    # The live attempt's state is untouched and the live attempt can still write.
    assert _stored_snapshot(kv, run_id) == stored_before
    live.consume_budget(live_participant, BudgetUsageTotals(total_tokens=5))
    assert _stored_snapshot(kv, run_id).root_shared_consumed.total_tokens == 5


def test_same_attempt_recovery_reloads_and_continues() -> None:
    kv = _KV()
    run_id = mint_run_id()
    attempt_id = mint_attempt_id()
    first = _open(kv, run_id, attempt_id)
    second = _open(kv, run_id, attempt_id)
    first_participant = _participant(first)
    first.consume_budget(first_participant, BudgetUsageTotals(total_tokens=7))
    second_participant = mint_execution_id()
    with pytest.raises(StaleRunBudgetSnapshotWriteError):
        second.ensure_shared_participant(second_participant, parent_execution_id=mint_execution_id())
    # Same attempt: the ledger reloaded the stored state and keeps working from it.
    assert second.snapshot_root_available().max_total_tokens == 993
    second.ensure_shared_participant(second_participant, parent_execution_id=mint_execution_id())
    second.consume_budget(second_participant, BudgetUsageTotals(total_tokens=3))
    second.consume_budget(first_participant, BudgetUsageTotals(total_tokens=1))
    assert _stored_snapshot(kv, run_id).root_shared_consumed.total_tokens == 11
