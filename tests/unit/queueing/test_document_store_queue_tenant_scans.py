# © Artur Czarnecki. All rights reserved.

"""A tenant-bound queue pass is not starved by foreign rows and does not promote them."""

from __future__ import annotations

import time

import pytest
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.integrations.contracts.document_store import DocumentQueryPageV1
from intergrax.queueing.contracts.task_queue import TaskHandle, TaskRequest, TaskStatus
from intergrax.queueing.providers.document_store import DocumentStoreTaskQueue
from intergrax.queueing.providers.document_store.colocated_worker import DocumentStoreTaskWorker

pytestmark = [pytest.mark.unit]

_DELAYED = "intergrax.task_queue.v1:__delayed_index__"
_PENDING = "intergrax.task_queue.v1:__pending_index__"


def _request(tenant_id: str, run_id: str = "r1") -> TaskRequest:
    return TaskRequest(tenant_id=tenant_id, run_id=run_id, task_name="demo", payload=b"{}")


def _delayed(queue: DocumentStoreTaskQueue, tenant_id: str, count: int) -> list[TaskHandle]:
    """Due rows waiting in the delayed index only."""
    handles = [queue.enqueue(_request(tenant_id, run_id=f"d{number}")) for number in range(count)]
    for number, handle in enumerate(handles):
        queue._put_delayed(tenant_id, handle.task_id, time.time() - 100 + number / 1000)
        queue.document_store.delete(_PENDING, f"{tenant_id}:{handle.task_id}")
    return handles


def _delayed_tenants(store: InMemoryDocumentStore) -> list[str]:
    return [str(doc.data["tenant_id"]) for doc in store.query(_DELAYED, limit=5000).documents]


def test_bound_claim_passes_the_rows_of_a_longer_tenant_id() -> None:
    queue = DocumentStoreTaskQueue(InMemoryDocumentStore())
    # As many foreign rows as one unbound claim reads (32 pages of 32), all sorting before "a:dstq_".
    for number in range(1024):
        queue.enqueue(_request("a:b", run_id=f"f{number}"))
    own = queue.enqueue(_request("a"))

    assert [handle for handle, _ in queue.claim_pending(tenant_id="a", limit=1)] == [own]


def test_bound_recovery_passes_the_rows_of_a_longer_tenant_id() -> None:
    queue = DocumentStoreTaskQueue(InMemoryDocumentStore())
    # As many foreign rows as one recovery read takes.
    for number in range(500):
        queue.enqueue(_request("a:b", run_id=f"f{number}"))
    own = queue.enqueue(_request("a"))
    assert len(queue.claim_pending(limit=501)) == 501

    assert [handle for handle, _ in queue.recover_interrupted_running(tenant_id="a")] == [own]
    assert queue.get_status(own) is TaskStatus.FAILED


class _StuckCursorStore(InMemoryDocumentStore):
    """Repeats the first page for every cursor."""

    def query(self, partition_key: str, **kwargs: object) -> DocumentQueryPageV1:
        kwargs.pop("cursor", None)
        return super().query(partition_key, **kwargs)  # type: ignore[arg-type]


def test_bound_passes_end_when_the_cursor_does_not_advance() -> None:
    queue = DocumentStoreTaskQueue(_StuckCursorStore())
    for number in range(600):
        queue.enqueue(_request("a:b", run_id=f"f{number}"))

    assert queue.claim_pending(tenant_id="a", limit=1) == []
    assert queue.recover_interrupted_running(tenant_id="a") == []


def test_bound_claim_promotes_only_its_own_delayed_rows() -> None:
    store = InMemoryDocumentStore()
    queue = DocumentStoreTaskQueue(store)
    _delayed(queue, "tenant-b", 1)

    assert queue.claim_pending(tenant_id="tenant-a") == []
    assert _delayed_tenants(store) == ["tenant-b"]


def test_bound_claim_reaches_its_delayed_row_behind_foreign_due_rows() -> None:
    store = InMemoryDocumentStore()
    queue = DocumentStoreTaskQueue(store)
    _delayed(queue, "tenant-b", 100)
    own = _delayed(queue, "tenant-a", 1)

    assert [handle for handle, _ in queue.claim_pending(tenant_id="tenant-a", limit=1)] == own
    assert _delayed_tenants(store) == ["tenant-b"] * 100


def test_unbound_claim_promotes_the_delayed_rows_of_every_tenant() -> None:
    store = InMemoryDocumentStore()
    queue = DocumentStoreTaskQueue(store)
    _delayed(queue, "tenant-b", 1)
    _delayed(queue, "tenant-a", 1)

    assert len(queue.claim_pending()) == 2
    assert _delayed_tenants(store) == []


@pytest.mark.parametrize("tenant_id", [" a", "a "])
def test_padded_worker_tenant_is_refused(tenant_id: str) -> None:
    with pytest.raises(ValueError, match="document_store_task_worker_tenant_padded"):
        DocumentStoreTaskWorker(
            DocumentStoreTaskQueue(InMemoryDocumentStore()),
            None,  # type: ignore[arg-type]
            identity_persistence=None,  # type: ignore[arg-type]
            causal_evidence_persistence=None,  # type: ignore[arg-type]
            attempt_lifecycle=None,  # type: ignore[arg-type]
            execution_terminal=None,  # type: ignore[arg-type]
            tenant_id=tenant_id,
        )


@pytest.mark.parametrize("tenant_id", [" a", "a ", "  "])
@pytest.mark.parametrize("idempotency_key", [None, "key-1"])
def test_padded_tenant_is_refused_at_enqueue(tenant_id: str, idempotency_key: str | None) -> None:
    store = InMemoryDocumentStore()
    request = TaskRequest(
        tenant_id=tenant_id, run_id="r1", task_name="demo", payload=b"{}", idempotency_key=idempotency_key
    )
    with pytest.raises(ValueError, match="document_store_task_queue_tenant_padded"):
        DocumentStoreTaskQueue(store).enqueue(request)
    for partition in (_PENDING, f"intergrax.task_queue.v1:{tenant_id}"):
        assert not store.query(partition).documents


def test_empty_tenant_is_refused_at_enqueue() -> None:
    with pytest.raises(ValueError, match="document_store_task_queue_tenant_required"):
        DocumentStoreTaskQueue(InMemoryDocumentStore()).enqueue(_request(""))
