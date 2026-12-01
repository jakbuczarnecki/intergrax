# © Artur Czarnecki. All rights reserved.

"""Unit tests for DocumentStore-backed durable TaskQueue."""

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.queueing.contracts.task_queue import TaskRequest, TaskStatus
from intergrax.queueing.providers.document_store import DocumentStoreTaskQueue
from intergrax.queueing.providers.document_store.colocated_worker import DocumentStoreTaskWorker
from intergrax.queueing.worker.registry import TaskExecutionRegistry
from intergrax.queueing.worker.result_codec import decode_host_task_result_payload
from intergrax.runtime.background_execution.admission_wiring import (
    wire_background_execution_admission_dependencies,
)
from intergrax.runtime.background_execution.bootstrap import BackgroundExecutionIdentity
from intergrax.runtime.observability.document_store_causal_evidence_persistence import (
    wire_causal_evidence_persistence,
)
from intergrax.runtime.task.nexus_worker_execution import NexusTaskWorkerOutput
from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore
from intergrax.tools.execution_models import ToolExecutionResult
from pydantic import BaseModel
from testing_support.cross_process_spine.durable_document_store import SqliteFileDocumentStore

pytestmark = [pytest.mark.unit, pytest.mark.obs_coverage_p1]


class _Out(BaseModel):
    ok: bool = True


def test_enqueue_persists_pending_and_claim_runs() -> None:
    store = InMemoryDocumentStore()
    queue = DocumentStoreTaskQueue(store)
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="t1",
            run_id="r1",
            task_name="demo.task",
            payload=b'{"x":1}',
            idempotency_key="idem-1",
        )
    )
    assert queue.get_status(handle) is TaskStatus.PENDING
    claimed = queue.claim_pending(limit=1)
    assert len(claimed) == 1
    assert queue.get_status(handle) is TaskStatus.RUNNING
    queue.mark_succeeded(handle, output=b"{}")
    assert queue.get_status(handle) is TaskStatus.SUCCEEDED


def test_idempotent_enqueue_reuses_task_id() -> None:
    store = InMemoryDocumentStore()
    queue = DocumentStoreTaskQueue(store)
    first = queue.enqueue(
        TaskRequest(
            tenant_id="t1",
            run_id="r1",
            task_name="demo.task",
            payload=b"{}",
            idempotency_key="same",
        )
    )
    second = queue.enqueue(
        TaskRequest(
            tenant_id="t1",
            run_id="r2",
            task_name="demo.task",
            payload=b"{}",
            idempotency_key="same",
        )
    )
    assert first.task_id == second.task_id


def test_recover_interrupted_running_fail_closed() -> None:
    store = InMemoryDocumentStore()
    queue = DocumentStoreTaskQueue(store)
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="t1",
            run_id="r1",
            task_name="demo.task",
            payload=b"{}",
        )
    )
    queue.claim_pending(limit=1)
    interrupted = queue.recover_interrupted_running()
    assert len(interrupted) == 1
    assert queue.get_status(handle) is TaskStatus.FAILED


def test_worker_executes_registered_handler() -> None:
    store = InMemoryDocumentStore()
    queue = DocumentStoreTaskQueue(store)
    registry = TaskExecutionRegistry()

    def handler(
        *,
        tenant_id: str,
        run_id: str,
        payload: bytes,
        idempotency_key=None,
        execution_identity: BackgroundExecutionIdentity,
    ):
        _ = tenant_id, run_id, payload, idempotency_key, execution_identity
        return ToolExecutionResult.ok(_Out())

    registry.register("demo.task", handler)
    queue.enqueue(
        TaskRequest(
            tenant_id="t1",
            run_id="r1",
            task_name="demo.task",
            payload=b"{}",
        )
    )
    admission = wire_background_execution_admission_dependencies(document_store=store)
    worker = DocumentStoreTaskWorker(
        queue,
        registry,
        identity_persistence=admission.identity_persistence,
        attempt_lifecycle=admission.attempt_lifecycle,
        execution_terminal=admission.execution_terminal,
        causal_evidence_persistence=wire_causal_evidence_persistence(
            document_store=store,
        ),
    )
    assert worker.drain_once() == 1
    rows = queue.list_tasks("t1")
    assert rows
    assert rows[0].status is TaskStatus.SUCCEEDED


_CANONICAL_DOC_PAYLOAD = {"answer": "doc-af0005", "state": "completed"}


def test_document_worker_persists_canonical_host_result(tmp_path: Path) -> None:
    secret = b"af-0005-doc-worker-canonical-32b"
    store = SqliteFileDocumentStore(tmp_path / "tasks.db", cursor_secret=secret)
    queue = DocumentStoreTaskQueue(store, idempotency_store=InMemoryIdempotencyStore())
    registry = TaskExecutionRegistry()
    calls = {"n": 0}

    def handler(
        *,
        tenant_id: str,
        run_id: str,
        payload: bytes,
        idempotency_key=None,
        execution_identity: BackgroundExecutionIdentity,
    ):
        _ = tenant_id, run_id, payload, idempotency_key, execution_identity
        calls["n"] += 1
        return ToolExecutionResult.ok(
            NexusTaskWorkerOutput(result_payload=_CANONICAL_DOC_PAYLOAD),
        )

    registry.register("demo.task", handler)
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="t1",
            run_id="r1",
            task_name="demo.task",
            payload=b"{}",
        ),
    )
    admission = wire_background_execution_admission_dependencies(document_store=store)
    worker = DocumentStoreTaskWorker(
        queue,
        registry,
        identity_persistence=admission.identity_persistence,
        attempt_lifecycle=admission.attempt_lifecycle,
        execution_terminal=admission.execution_terminal,
        causal_evidence_persistence=wire_causal_evidence_persistence(document_store=store),
    )
    assert worker.drain_once() == 1
    durable = queue.get_result(handle)
    assert durable is not None
    assert durable.status is TaskStatus.SUCCEEDED
    assert decode_host_task_result_payload(durable.output) == _CANONICAL_DOC_PAYLOAD
    assert calls["n"] == 1

    store2 = SqliteFileDocumentStore(tmp_path / "tasks.db", cursor_secret=secret)
    queue2 = DocumentStoreTaskQueue(store2, idempotency_store=InMemoryIdempotencyStore())
    reopened = queue2.get_result(handle)
    assert reopened is not None
    assert reopened.output == durable.output
    assert decode_host_task_result_payload(reopened.output) == _CANONICAL_DOC_PAYLOAD


def test_document_worker_failed_result_remains_failed(tmp_path: Path) -> None:
    secret = b"af-0005-doc-worker-failed--32b"
    store = SqliteFileDocumentStore(tmp_path / "tasks.db", cursor_secret=secret)
    queue = DocumentStoreTaskQueue(store, idempotency_store=InMemoryIdempotencyStore())
    registry = TaskExecutionRegistry()
    calls = {"n": 0}

    def handler(
        *,
        tenant_id: str,
        run_id: str,
        payload: bytes,
        idempotency_key=None,
        execution_identity: BackgroundExecutionIdentity,
    ):
        _ = tenant_id, run_id, payload, idempotency_key, execution_identity
        calls["n"] += 1
        return ToolExecutionResult.fail("doc_fail", "document_worker_failed")

    registry.register("demo.task", handler)
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="t1",
            run_id="r1",
            task_name="demo.task",
            payload=b"{}",
        ),
    )
    admission = wire_background_execution_admission_dependencies(document_store=store)
    worker = DocumentStoreTaskWorker(
        queue,
        registry,
        identity_persistence=admission.identity_persistence,
        attempt_lifecycle=admission.attempt_lifecycle,
        execution_terminal=admission.execution_terminal,
        causal_evidence_persistence=wire_causal_evidence_persistence(document_store=store),
    )
    assert worker.drain_once() == 1
    durable = queue.get_result(handle)
    assert durable is not None
    assert durable.status is TaskStatus.FAILED
    assert durable.error_message == "document_worker_failed"
    assert durable.output is None
    assert calls["n"] == 1
