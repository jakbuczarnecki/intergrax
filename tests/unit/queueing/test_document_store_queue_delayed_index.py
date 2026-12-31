# © Artur Czarnecki. All rights reserved.

"""A tenant-bound claim reads only its tenant's delayed rows; rows of the shared index are kept (FIXGH-H2)."""

from __future__ import annotations

import threading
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


_ALL = "intergrax.task_queue.v1.delayed_all"


class _Crash(BaseException):
    pass


class _CrashingStore(InMemoryDocumentStore):
    """The process dies before the first ``operation`` on a partition containing ``marker``."""

    crash: tuple[str, str] | None = None

    def put(self, document: DocumentRecord) -> None:
        self._maybe_crash("put", document.partition_key)
        super().put(document)

    def delete(self, partition_key: str, row_key: str) -> None:
        self._maybe_crash("delete", partition_key)
        super().delete(partition_key, row_key)

    def _maybe_crash(self, operation: str, partition_key: str) -> None:
        if self.crash == (operation, partition_key):
            self.crash = None
            raise _Crash


@pytest.mark.parametrize("claimer", ["tenant-a", None])
def test_a_crash_between_the_two_delayed_writes_keeps_the_task(claimer: str | None) -> None:
    store = _CrashingStore()
    queue = DocumentStoreTaskQueue(store)
    handle = queue.enqueue(TaskRequest(tenant_id="tenant-a", run_id="r", task_name="demo", payload=b"{}"))
    store.crash = ("put", _ALL)

    with pytest.raises(_Crash):
        queue._relocate_to_delayed("tenant-a", handle.task_id, time.time() - 1)

    # The pending row is still there, so the task is delivered once.
    claimed = [h for _ in range(3) for h, _ in queue.claim_pending(tenant_id=claimer)]
    assert claimed == [handle]


@pytest.mark.parametrize("claimer", ["tenant-a", None])
@pytest.mark.parametrize("partition", ["intergrax.task_queue.v1.delayed:tenant-a", _ALL])
def test_a_crash_at_either_delayed_delete_delivers_the_task_once(partition: str, claimer: str | None) -> None:
    store = _CrashingStore()
    queue = DocumentStoreTaskQueue(store)
    handle = _delay(queue, "tenant-a", 1)
    store.crash = ("delete", partition)

    claimed: list[TaskHandle] = []
    for _ in range(4):
        try:
            claimed.extend(h for h, _ in queue.claim_pending(tenant_id=claimer))
        except _Crash:
            pass
    assert store.crash is None or claimer == "tenant-a"
    assert claimed == [handle]


def test_concurrent_claims_over_delayed_rows_deliver_each_task_once() -> None:
    store = InMemoryDocumentStore()
    queue = DocumentStoreTaskQueue(store)
    expected = [_delay(queue, "tenant-a", number) for number in range(40)]
    queues = [DocumentStoreTaskQueue(store) for _ in range(4)]
    claimed: list[list[TaskHandle]] = [[] for _ in queues]
    start = threading.Barrier(len(queues))

    def _claim(index: int) -> None:
        start.wait()
        for _ in range(60):
            claimed[index].extend(
                h for h, _ in queues[index].claim_pending(tenant_id="tenant-a" if index % 2 else None, limit=5)
            )

    threads = [threading.Thread(target=_claim, args=(index,)) for index in range(len(queues))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    taken = [h.task_id for batch in claimed for h in batch]
    assert sorted(taken) == sorted(h.task_id for h in expected)
