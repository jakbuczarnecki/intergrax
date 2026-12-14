# © Artur Czarnecki. All rights reserved.

"""AFS-W3-23-P23: queue index rows survive interleaved writes of separate queue instances.

Two or three ``DocumentStoreTaskQueue`` objects over one store stand for separate processes (the
per-instance lock does not order them). A hook on the store write runs another instance at a named
point of the first one, so every interleaving is deterministic and needs no sleeps.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import pytest
from intergrax.integrations.contracts.document_store import DocumentRecord
from intergrax.queueing.contracts.task_queue import TaskHandle, TaskRequest, TaskStatus
from intergrax.queueing.providers.document_store import DocumentStoreTaskQueue
from intergrax.queueing.providers.document_store import document_store_task_queue as dstq
from intergrax.queueing.worker.retry_policy import RetryPolicy
from testing_support.uca6c_process_restart_durable_document_store import (
    ProcessRestartQualificationDocumentStore,
)

pytestmark = [pytest.mark.unit]

_PENDING = dstq._PENDING_INDEX_PARTITION
_RUNNING = dstq._RUNNING_INDEX_PARTITION
_TENANT = "t1"


class _HookStore(ProcessRestartQualificationDocumentStore):
    """Runs a callback once just before the n-th matching ``put`` / ``delete``."""

    def __init__(self) -> None:
        super().__init__()
        self._hook: tuple[str, str, Callable[[], None]] | None = None

    def before(self, op: str, partition: str, action: Callable[[], None]) -> None:
        self._hook = (op, partition, action)

    def _fire(self, op: str, partition: str) -> None:
        if self._hook is not None and self._hook[:2] == (op, partition):
            action = self._hook[2]
            self._hook = None
            action()

    def put(self, record: DocumentRecord) -> None:  # type: ignore[override]
        self._fire("put", record.partition_key)
        super().put(record)

    def delete(self, partition_key: str, row_key: str):  # type: ignore[override]
        self._fire("delete", partition_key)
        return super().delete(partition_key, row_key)

    def delete_if_match(self, *, expected: DocumentRecord) -> bool:
        self._fire("delete", expected.partition_key)
        return super().delete_if_match(expected=expected)


def _request() -> TaskRequest:
    return TaskRequest(tenant_id=_TENANT, run_id="r1", task_name="demo.task", payload=b"{}")


def _policy() -> RetryPolicy:
    return RetryPolicy(
        max_retries=3,
        initial_backoff_seconds=0.0,
        backoff_multiplier=1.0,
        max_backoff_seconds=None,
        jitter=False,
        retry_on_lock_conflict=True,
        retry_on_handler_exception=True,
    )


def _keys(store: _HookStore, partition: str) -> set[str]:
    return {str(d.row_key) for d in store.query(partition, limit=100).documents}


def _handle(task_id: str) -> TaskHandle:
    return TaskHandle(task_id=task_id, provider="document_store", tenant_id=_TENANT)


def test_poll_between_enqueue_index_and_row_write_does_not_lose_the_task() -> None:
    store = _HookStore()
    producer = DocumentStoreTaskQueue(store)
    poller = DocumentStoreTaskQueue(store)
    polled: list[object] = []
    # Process B polls after A wrote the pending index row and before A writes the task row.
    store.before("put", dstq._partition(_TENANT), lambda: polled.append(poller.claim_pending(limit=10)))

    handle = producer.enqueue(_request())

    assert polled == [[]]
    claimed = DocumentStoreTaskQueue(store).claim_pending(limit=10)
    assert [h.task_id for h, _ in claimed] == [handle.task_id]
    assert DocumentStoreTaskQueue(store).claim_pending(limit=10) == []


def test_stale_pending_index_read_does_not_delete_the_index_of_a_row_settled_for_retry() -> None:
    store = _HookStore()
    q1 = DocumentStoreTaskQueue(store)
    q2 = DocumentStoreTaskQueue(store)
    handle = q1.enqueue(_request())
    assert len(q1.claim_pending(limit=1)) == 1
    # The window of a claim between its status change and the drop of the pending index row.
    q1._put_index(_PENDING, _TENANT, handle.task_id)
    # Process B read that index row and the RUNNING row; before its delete, A settles the row for retry.
    store.before(
        "delete",
        _PENDING,
        lambda: q1.retry_or_dead_letter(handle, error_message="boom", retry_policy=_policy()),
    )
    assert q2.claim_pending(limit=10) == []

    assert q1.get_status(handle) is TaskStatus.PENDING
    claimed = DocumentStoreTaskQueue(store).claim_pending(limit=10)
    assert [h.task_id for h, _ in claimed] == [handle.task_id]


def test_settle_does_not_drop_the_running_index_row_of_a_claim_that_won_the_row_meanwhile() -> None:
    store = _HookStore()
    q1 = DocumentStoreTaskQueue(store)
    q2 = DocumentStoreTaskQueue(store)
    handle = q1.enqueue(_request())
    assert len(q1.claim_pending(limit=1)) == 1
    claimed_by_b: list[object] = []
    # A has settled the row for retry; before A finishes its index upkeep, B claims the row again.
    store.before(
        "delete",
        _RUNNING,
        lambda: claimed_by_b.append(q2.claim_pending(limit=10)),
    )
    q1.retry_or_dead_letter(handle, error_message="boom", retry_policy=_policy())

    assert len(claimed_by_b[0]) == 1  # type: ignore[arg-type]
    assert q1.get_status(handle) is TaskStatus.RUNNING
    # A crash of B now must stay recoverable: the running index row still names the row.
    assert dstq._index_row(_TENANT, handle.task_id) in _keys(store, _RUNNING)
    recovered = DocumentStoreTaskQueue(store).recover_interrupted_running(max_retries=3)
    assert [h.task_id for h, _ in recovered] == [handle.task_id]


def _orphan_index(store: _HookStore, *, indexed_at: float | None) -> str:
    data: dict[str, object] = {"tenant_id": _TENANT, "task_id": "dstq_orphan"}
    if indexed_at is not None:
        data["indexed_at_epoch"] = indexed_at
    store.put(DocumentRecord(partition_key=_PENDING, row_key=f"{_TENANT}:dstq_orphan", data=data))
    return f"{_TENANT}:dstq_orphan"


def test_old_index_row_without_a_task_row_is_cleaned_up() -> None:
    store = _HookStore()
    key = _orphan_index(store, indexed_at=time.time() - 100_000)
    assert DocumentStoreTaskQueue(store).claim_pending(limit=10) == []
    assert key not in _keys(store, _PENDING)


def test_fresh_index_row_without_a_task_row_is_kept_for_the_enqueue_in_flight() -> None:
    store = _HookStore()
    key = _orphan_index(store, indexed_at=time.time())
    assert DocumentStoreTaskQueue(store).claim_pending(limit=10) == []
    assert key in _keys(store, _PENDING)


def test_index_row_without_an_age_is_stamped_first_and_cleaned_up_later() -> None:
    store = _HookStore()
    key = _orphan_index(store, indexed_at=None)
    queue = DocumentStoreTaskQueue(store)
    assert queue.claim_pending(limit=10) == []
    stamped = store.get(_PENDING, key)
    assert stamped is not None
    assert float(stamped.data["indexed_at_epoch"]) > 0  # type: ignore[arg-type]
    # Once the recorded age is past the grace period the row is dropped.
    store.put(DocumentRecord(partition_key=_PENDING, row_key=key, data={**stamped.data, "indexed_at_epoch": 1.0}))
    assert queue.claim_pending(limit=10) == []
    assert key not in _keys(store, _PENDING)


def test_claim_pending_paused_past_its_lease_does_not_delete_the_pending_index_of_the_recovered_row() -> None:
    store = _HookStore()
    claimer = DocumentStoreTaskQueue(store)
    recoverer = DocumentStoreTaskQueue(store)
    handle = claimer.enqueue(_request())
    # The claimer won the row and is paused before it drops the pending index row; recovery
    # meanwhile settles the row back to PENDING and writes a new pending index row.
    store.before("delete", _PENDING, lambda: recoverer.recover_interrupted_running(max_retries=3))

    assert len(claimer.claim_pending(limit=1)) == 1

    assert claimer.get_status(handle) is TaskStatus.PENDING
    again = DocumentStoreTaskQueue(store).claim_pending(limit=10)
    assert [h.task_id for h, _ in again] == [handle.task_id]


def test_claim_task_for_wake_paused_past_its_lease_does_not_delete_the_pending_index_of_the_recovered_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dstq, "row_claim_is_live", lambda row: False)  # the pause outlasted the lease
    store = _HookStore()
    claimer = DocumentStoreTaskQueue(store)
    recoverer = DocumentStoreTaskQueue(store)
    handle = claimer.enqueue(_request())
    ctx = dstq.TaskRowClaimContext(owner_id="w1", lease_seconds=300)
    store.before("delete", _PENDING, lambda: recoverer.recover_interrupted_running(max_retries=3))

    assert claimer.claim_task_for_wake(handle, claim_context=ctx) is not None

    assert claimer.get_status(handle) is TaskStatus.PENDING
    again = DocumentStoreTaskQueue(store).claim_pending(limit=10)
    assert [h.task_id for h, _ in again] == [handle.task_id]
