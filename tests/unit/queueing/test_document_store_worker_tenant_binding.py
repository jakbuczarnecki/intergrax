# © Artur Czarnecki. All rights reserved.

"""A worker bound to a tenant claims and recovers only that tenant's rows on a shared store."""

from __future__ import annotations

import pytest
from intergrax.queueing.contracts.task_queue import TaskHandle, TaskRequest, TaskStatus
from intergrax.queueing.providers.document_store import DocumentStoreTaskQueue
from intergrax.queueing.providers.document_store.colocated_worker import DocumentStoreTaskWorker
from intergrax.queueing.worker.registry import (
    TaskExecutionRegistry,
    mark_background_task_without_external_side_effects,
)
from intergrax.runtime.background_execution.admission_wiring import (
    wire_background_execution_admission_dependencies,
)
from intergrax.runtime.background_execution.bootstrap import BackgroundExecutionIdentity
from intergrax.runtime.observability.document_store_causal_evidence_persistence import (
    wire_causal_evidence_persistence,
)
from intergrax.tools.execution_models import ToolExecutionResult
from pydantic import BaseModel
from testing_support.uca6c_process_restart_durable_document_store import (
    ProcessRestartQualificationDocumentStore,
)

pytestmark = [pytest.mark.unit]

_TASK = "demo.tenant"
# More than the unbound claim scan reads in one call (32 pages of 32 index rows).
_FOREIGN_ROWS = 1100


class _Out(BaseModel):
    ok: bool = True


def _request(tenant_id: str, run_id: str = "r1") -> TaskRequest:
    return TaskRequest(tenant_id=tenant_id, run_id=run_id, task_name=_TASK, payload=b"{}")


def _worker(store, ran: list[str], **kwargs: object) -> tuple[DocumentStoreTaskWorker, DocumentStoreTaskQueue]:
    queue = DocumentStoreTaskQueue(store)
    registry = TaskExecutionRegistry()

    @mark_background_task_without_external_side_effects
    def handler(
        *,
        tenant_id: str,
        run_id: str,
        payload: bytes,
        idempotency_key=None,
        execution_identity: BackgroundExecutionIdentity,
    ):
        _ = run_id, payload, idempotency_key, execution_identity
        ran.append(tenant_id)
        return ToolExecutionResult.ok(_Out())

    registry.register(_TASK, handler)
    admission = wire_background_execution_admission_dependencies(document_store=store)
    worker = DocumentStoreTaskWorker(
        queue,
        registry,
        identity_persistence=admission.identity_persistence,
        attempt_lifecycle=admission.attempt_lifecycle,
        execution_terminal=admission.execution_terminal,
        causal_evidence_persistence=wire_causal_evidence_persistence(document_store=store),
        **kwargs,  # type: ignore[arg-type]
    )
    return worker, queue


def test_bound_workers_on_one_store_run_only_their_own_job() -> None:
    store = ProcessRestartQualificationDocumentStore()
    ran_a: list[str] = []
    ran_b: list[str] = []
    worker_a, queue = _worker(store, ran_a, tenant_id="tenant-a")
    worker_b, _ = _worker(store, ran_b, tenant_id="tenant-b")
    job_a = queue.enqueue(_request("tenant-a"))
    job_b = queue.enqueue(_request("tenant-b"))

    assert worker_a.drain_once() == 1
    assert ran_a == ["tenant-a"]
    assert queue.get_status(job_a) is TaskStatus.SUCCEEDED
    assert queue.get_status(job_b) is TaskStatus.PENDING
    assert worker_a.drain_once() == 0

    assert worker_b.drain_once() == 1
    assert ran_b == ["tenant-b"]
    assert queue.get_status(job_b) is TaskStatus.SUCCEEDED


def test_unbound_worker_runs_every_tenant() -> None:
    store = ProcessRestartQualificationDocumentStore()
    ran: list[str] = []
    worker, queue = _worker(store, ran)
    queue.enqueue(_request("tenant-a"))
    queue.enqueue(_request("tenant-b"))

    assert worker.drain_once() == 2
    assert sorted(ran) == ["tenant-a", "tenant-b"]


def test_blank_worker_tenant_is_refused() -> None:
    with pytest.raises(ValueError):
        _worker(ProcessRestartQualificationDocumentStore(), [], tenant_id=" ")


def test_bound_worker_finds_its_job_behind_more_foreign_rows_than_the_scan_bound() -> None:
    store = ProcessRestartQualificationDocumentStore()
    ran: list[str] = []
    worker, queue = _worker(store, ran, tenant_id="tenant-b")
    for number in range(_FOREIGN_ROWS):
        queue.enqueue(_request("tenant-a", run_id=f"a{number}"))
    own = queue.enqueue(_request("tenant-b"))

    assert worker.drain_once() == 1
    assert queue.get_status(own) is TaskStatus.SUCCEEDED
    assert ran == ["tenant-b"]


def _running_rows(queue: DocumentStoreTaskQueue) -> tuple[TaskHandle, TaskHandle]:
    """One interrupted RUNNING row (no lease) of each tenant."""
    job_a = queue.enqueue(_request("tenant-a"))
    job_b = queue.enqueue(_request("tenant-b"))
    assert len(queue.claim_pending(limit=2)) == 2
    return job_a, job_b


def test_bound_worker_start_recovers_only_its_own_running_rows() -> None:
    store = ProcessRestartQualificationDocumentStore()
    interrupted: list[str] = []
    worker, queue = _worker(
        store,
        [],
        tenant_id="tenant-a",
        on_interrupted=lambda _handle, request: interrupted.append(request.tenant_id),
    )
    job_a, job_b = _running_rows(queue)

    worker.start()
    assert worker.stop() is True

    assert interrupted == ["tenant-a"]
    assert queue.get_status(job_a) is TaskStatus.FAILED
    assert queue.get_status(job_b) is TaskStatus.RUNNING
    # The foreign row stays recoverable by its own tenant.
    assert [request.tenant_id for _, request in queue.recover_interrupted_running(tenant_id="tenant-b")] == ["tenant-b"]
    assert queue.get_status(job_b) is TaskStatus.FAILED


def test_unbound_worker_start_recovers_every_tenant() -> None:
    store = ProcessRestartQualificationDocumentStore()
    interrupted: list[str] = []
    worker, queue = _worker(
        store,
        [],
        on_interrupted=lambda _handle, request: interrupted.append(request.tenant_id),
    )
    _running_rows(queue)

    worker.start()
    assert worker.stop() is True

    assert sorted(interrupted) == ["tenant-a", "tenant-b"]


def test_bound_recovery_reaches_its_row_behind_more_foreign_rows_than_one_read() -> None:
    store = ProcessRestartQualificationDocumentStore()
    queue = DocumentStoreTaskQueue(store)
    # One recovery read takes 500 running-index rows.
    for number in range(500):
        queue.enqueue(_request("tenant-a", run_id=f"a{number}"))
    own = queue.enqueue(_request("tenant-b"))
    assert len(queue.claim_pending(limit=501)) == 501

    assert [handle for handle, _ in queue.recover_interrupted_running(tenant_id="tenant-b")] == [own]


def test_bound_claim_refuses_a_tenant_whose_id_starts_with_its_own() -> None:
    store = ProcessRestartQualificationDocumentStore()
    queue = DocumentStoreTaskQueue(store)
    foreign = queue.enqueue(_request("tenant-a:b"))

    assert queue.claim_pending(tenant_id="tenant-a") == []
    assert queue.get_status(foreign) is TaskStatus.PENDING


def test_bound_recovery_refuses_a_tenant_whose_id_starts_with_its_own() -> None:
    store = ProcessRestartQualificationDocumentStore()
    queue = DocumentStoreTaskQueue(store)
    foreign = queue.enqueue(_request("tenant-a:b"))
    assert len(queue.claim_pending()) == 1

    assert queue.recover_interrupted_running(tenant_id="tenant-a") == []
    assert queue.get_status(foreign) is TaskStatus.RUNNING
