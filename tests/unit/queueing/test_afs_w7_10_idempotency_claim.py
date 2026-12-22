# © Artur Czarnecki. All rights reserved.

"""AFS-W7-10 / EX-L-03: one idempotency key yields one task across queue instances."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.integrations.contracts.document_store import DocumentRecord
from intergrax.queueing.contracts.task_queue import TaskHandle, TaskRequest, TaskStatus
from intergrax.queueing.providers.document_store import document_store_task_queue as dstq
from intergrax.queueing.providers.document_store.document_store_task_queue import DocumentStoreTaskQueue

pytestmark = [pytest.mark.unit]


class _WindowStore(InMemoryDocumentStore):
    """Runs ``in_window`` once, after a key is reserved and before its task row is written."""

    def __init__(self) -> None:
        super().__init__()
        self.in_window: Callable[[], None] | None = None

    def put(self, document: DocumentRecord) -> None:
        if document.partition_key == dstq._PENDING_INDEX_PARTITION and self.in_window is not None:
            hook, self.in_window = self.in_window, None
            hook()
        super().put(document)


def _request(*, tenant: str = "t1", key: str = "k1") -> TaskRequest:
    return TaskRequest(tenant_id=tenant, run_id="r1", task_name="demo.task", payload=b"{}", idempotency_key=key)


def _claimed_ids(queue: DocumentStoreTaskQueue) -> list[str]:
    return [handle.task_id for handle, _ in queue.claim_pending(limit=10)]


def test_second_instance_inside_the_write_window_gets_the_same_single_task() -> None:
    store = _WindowStore()
    first, second = DocumentStoreTaskQueue(store), DocumentStoreTaskQueue(store)
    seen: list[TaskHandle] = []
    store.in_window = lambda: seen.append(second.enqueue(_request()))

    seen.append(first.enqueue(_request()))

    assert len(seen) == 2
    assert len({handle.task_id for handle in seen}) == 1
    assert [item.task_id for item in first.list_tasks("t1")] == [seen[0].task_id]
    assert _claimed_ids(first) == [seen[0].task_id]
    assert _claimed_ids(second) == []


def test_late_first_writer_does_not_reopen_a_task_already_claimed() -> None:
    store = _WindowStore()
    first, second = DocumentStoreTaskQueue(store), DocumentStoreTaskQueue(store)
    claimed: list[str] = []

    def enqueue_and_claim() -> None:
        second.enqueue(_request())
        claimed.extend(_claimed_ids(second))

    store.in_window = enqueue_and_claim

    handle = first.enqueue(_request())

    assert claimed == [handle.task_id]
    assert first.get_status(handle) is TaskStatus.RUNNING
    assert _claimed_ids(first) == []


def test_other_keys_and_other_tenants_keep_their_own_tasks() -> None:
    store = InMemoryDocumentStore()
    first, second = DocumentStoreTaskQueue(store), DocumentStoreTaskQueue(store)

    handles = [
        first.enqueue(_request()),
        second.enqueue(_request(key="k2")),
        second.enqueue(_request(tenant="t2")),
    ]

    assert len({handle.task_id for handle in handles}) == 3
    assert sorted(_claimed_ids(first)) == sorted(handle.task_id for handle in handles)
