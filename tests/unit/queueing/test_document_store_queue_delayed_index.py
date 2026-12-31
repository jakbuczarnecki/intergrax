# © Artur Czarnecki. All rights reserved.

"""A tenant-bound claim reads only its tenant's delayed rows; rows of the shared index are kept (FIXGH-H2)."""

from __future__ import annotations

import time

import pytest
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.integrations.contracts.document_store import DocumentQueryPageV1, DocumentRecord
from intergrax.queueing.contracts.task_queue import TaskHandle, TaskRequest
from intergrax.queueing.providers.document_store import DocumentStoreTaskQueue

pytestmark = [pytest.mark.unit]

# The one index all tenants shared; rows stored there before the per-tenant index must still be delivered.
_SHARED = "intergrax.task_queue.v1:__delayed_index__"
_PENDING = "intergrax.task_queue.v1:__pending_index__"


class _CountingStore(InMemoryDocumentStore):
    def __init__(self) -> None:
        super().__init__()
        self.delayed_reads: list[str] = []

    def query(self, partition_key: str, **kwargs: object) -> DocumentQueryPageV1:
        page = super().query(partition_key, **kwargs)  # type: ignore[arg-type]
        if "delayed" in partition_key:
            self.delayed_reads.extend(str(doc.data["tenant_id"]) for doc in page.documents)
        return page


def _enqueue(queue: DocumentStoreTaskQueue, tenant_id: str, number: int) -> TaskHandle:
    handle = queue.enqueue(TaskRequest(tenant_id=tenant_id, run_id=f"r{number}", task_name="demo", payload=b"{}"))
    queue.document_store.delete(_PENDING, f"{tenant_id}:{handle.task_id}")
    return handle


def _delay(queue: DocumentStoreTaskQueue, tenant_id: str, number: int) -> TaskHandle:
    handle = _enqueue(queue, tenant_id, number)
    queue._put_delayed(tenant_id, handle.task_id, time.time() - 100 + number / 1000)
    return handle


def _store_shared_row(queue: DocumentStoreTaskQueue, tenant_id: str, number: int) -> TaskHandle:
    handle = _enqueue(queue, tenant_id, number)
    available_at = time.time() - 100 + number / 1000
    queue.document_store.put(
        DocumentRecord(
            partition_key=_SHARED,
            row_key=f"{available_at:017.6f}|{tenant_id}:{handle.task_id}",
            data={"tenant_id": tenant_id, "task_id": handle.task_id},
        )
    )
    return handle


def test_bound_claim_reads_no_delayed_row_of_another_tenant() -> None:
    store = _CountingStore()
    queue = DocumentStoreTaskQueue(store)
    for number in range(200):
        _delay(queue, "tenant-b", number)
    own = _delay(queue, "tenant-a", 500)

    assert [handle for handle, _ in queue.claim_pending(tenant_id="tenant-a", limit=1)] == [own]
    assert set(store.delayed_reads) == {"tenant-a"}


@pytest.mark.parametrize("tenant_id", ["tenant-a", None])
def test_rows_of_the_shared_index_are_still_delivered(tenant_id: str | None) -> None:
    store = _CountingStore()
    queue = DocumentStoreTaskQueue(store)
    foreign = [_store_shared_row(queue, "tenant-b", number) for number in range(70)]
    own = _store_shared_row(queue, "tenant-a", 500)

    claimed: list[TaskHandle] = []
    for _ in range(100):
        claimed.extend(handle for handle, _ in queue.claim_pending(tenant_id=tenant_id, limit=8))

    assert sorted(h.task_id for h in claimed) == sorted(h.task_id for h in ([own] if tenant_id else [own, *foreign]))
    assert store.query(_SHARED, limit=200).documents == ()
    store.delayed_reads.clear()
    later = [h.task_id for h, _ in queue.claim_pending(tenant_id="tenant-b", limit=100)]
    assert sorted(later) == sorted(h.task_id for h in (foreign if tenant_id else []))
    assert set(store.delayed_reads) <= {"tenant-b"}


def test_unbound_claim_still_sees_every_tenant() -> None:
    queue = DocumentStoreTaskQueue(InMemoryDocumentStore())
    expected = [_delay(queue, tenant, number) for number, tenant in enumerate(["a", "a:b", "__delayed_index__"])]

    assert sorted(h.task_id for h, _ in queue.claim_pending()) == sorted(h.task_id for h in expected)
    assert queue.claim_pending() == []
