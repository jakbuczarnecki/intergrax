# © Artur Czarnecki. All rights reserved.

"""ARCH-FREEZE package B — Celery wake consumes durable document-store rows."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest
from celery import Celery
from intergrax.queueing.contracts.task_queue import TaskRequest, TaskStatus
from intergrax.queueing.providers.document_store.document_store_task_queue import (
    DocumentStoreTaskQueue,
    DocumentStoreWakeClaimNotGrantedError,
    TaskRowClaimContext,
)
from intergrax.queueing.providers.document_store.task_row_lease import read_claim_from_row
from intergrax.queueing.worker.dispatcher import register_dispatcher_task
from intergrax.queueing.worker.registry import TaskExecutionRegistry
from intergrax.runtime.background_execution.admission_wiring import (
    wire_background_execution_admission_dependencies,
)
from intergrax.runtime.background_execution.identity_persistence import (
    wire_background_execution_identity_persistence,
)
from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore
from intergrax.tools.execution_models import ToolExecutionResult
from pydantic import BaseModel
from testing_support.cross_process_spine.durable_document_store import SqliteFileDocumentStore
from tests.unit.queueing.worker.dispatcher_test_kv import (
    DispatcherTestKVStore,
    dispatcher_test_causal_persistence,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]


class _DummyOutput(BaseModel):
    value: str = "ok"


def _register_wake_dispatcher(
    registry: TaskExecutionRegistry,
    queue: DocumentStoreTaskQueue,
) -> Celery:
    app = Celery("arch-freeze-b-wake-dispatcher")
    app.conf.task_always_eager = True
    app.conf.task_eager_propagates = True
    kv_store = DispatcherTestKVStore()
    admission = wire_background_execution_admission_dependencies(kv_store=kv_store)
    register_dispatcher_task(
        app=app,
        registry=registry,
        idempotency_store=queue._idempotency_store,
        identity_persistence=wire_background_execution_identity_persistence(
            kv_store=kv_store,
        ),
        causal_evidence_persistence=dispatcher_test_causal_persistence(),
        attempt_lifecycle=admission.attempt_lifecycle,
        execution_terminal=admission.execution_terminal,
        document_store_task_queue=queue,
    )
    return app


def test_wake_kwargs_document_task_id_in_registered_signature(tmp_path: Path) -> None:
    store = SqliteFileDocumentStore(
        tmp_path / "tasks.db",
        cursor_secret=b"arch-freeze-b-wake-sign-secret-32b",
    )
    queue = DocumentStoreTaskQueue(store, idempotency_store=InMemoryIdempotencyStore())
    app = _register_wake_dispatcher(TaskExecutionRegistry(), queue)
    task = app.tasks["intergrax.execute"]
    assert "document_task_id" in inspect.signature(task.run).parameters


def test_terminal_row_wake_acknowledged_without_handler(tmp_path: Path) -> None:
    store = SqliteFileDocumentStore(
        tmp_path / "tasks.db",
        cursor_secret=b"arch-freeze-b-wake-term-secret-32b",
    )
    queue = DocumentStoreTaskQueue(store, idempotency_store=InMemoryIdempotencyStore())
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="tenant-a",
            run_id="run-1",
            task_name="demo.echo",
            payload=b"{}",
        )
    )
    claimed = queue.claim_pending(
        limit=1,
        claim_context=TaskRowClaimContext(owner_id="owner-setup", lease_seconds=30),
    )
    assert claimed
    record = store.get(f"intergrax.task_queue.v1:{handle.tenant_id}", handle.task_id)
    assert record is not None
    ownership, _ledger_key = read_claim_from_row(record.data)
    assert ownership is not None
    queue.mark_succeeded(handle, presented_claim=ownership)
    calls = {"n": 0}

    class _Registry(TaskExecutionRegistry):
        def get_handler(self, logical_task_name: str):
            def handler(**_kwargs) -> ToolExecutionResult[_DummyOutput]:
                calls["n"] += 1
                return ToolExecutionResult.ok(_DummyOutput())

            return handler

    app = _register_wake_dispatcher(_Registry(), queue)
    app.tasks["intergrax.execute"].apply(
        kwargs={
            "logical_task_name": "demo.echo",
            "tenant_id": "tenant-a",
            "run_id": "run-1",
            "payload": b"{}",
            "document_task_id": handle.task_id,
        }
    )
    assert calls["n"] == 0
    assert queue.get_status(handle) is TaskStatus.SUCCEEDED


def test_pending_row_claimed_handler_runs_once_row_terminal_before_return(tmp_path: Path) -> None:
    store = SqliteFileDocumentStore(
        tmp_path / "tasks.db",
        cursor_secret=b"arch-freeze-b-wake-pend-secret-32b",
    )
    queue = DocumentStoreTaskQueue(store, idempotency_store=InMemoryIdempotencyStore())
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="tenant-a",
            run_id="run-1",
            task_name="demo.echo",
            payload=b"{}",
            idempotency_key="wake-idem-1",
        )
    )
    calls = {"n": 0}

    class _Registry(TaskExecutionRegistry):
        def get_handler(self, logical_task_name: str):
            def handler(**_kwargs) -> ToolExecutionResult[_DummyOutput]:
                calls["n"] += 1
                assert queue.get_status(handle) is TaskStatus.RUNNING
                return ToolExecutionResult.ok(_DummyOutput())

            return handler

    app = _register_wake_dispatcher(_Registry(), queue)
    app.tasks["intergrax.execute"].apply(
        kwargs={
            "logical_task_name": "demo.echo",
            "tenant_id": "tenant-a",
            "run_id": "run-1",
            "payload": b"{}",
            "idempotency_key": "wake-idem-1",
            "document_task_id": handle.task_id,
        }
    )
    assert calls["n"] == 1
    assert queue.get_status(handle) is TaskStatus.SUCCEEDED


def _enqueue_demo_echo(queue: DocumentStoreTaskQueue) -> tuple[object, dict]:
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="tenant-a",
            run_id="run-1",
            task_name="demo.echo",
            payload=b'{"stored":true}',
            idempotency_key="wake-idem-1",
        )
    )
    calls = {"n": 0, "payload": b""}

    class _Registry(TaskExecutionRegistry):
        def get_handler(self, logical_task_name: str):
            def handler(**kwargs) -> ToolExecutionResult[_DummyOutput]:
                calls["n"] += 1
                calls["payload"] = kwargs.get("payload", b"")
                return ToolExecutionResult.ok(_DummyOutput())

            return handler

    return handle, calls, _Registry


def _valid_wake_kwargs(handle) -> dict:
    return {
        "logical_task_name": "demo.echo",
        "tenant_id": "tenant-a",
        "run_id": "run-1",
        "payload": b'{"stored":true}',
        "idempotency_key": "wake-idem-1",
        "document_task_id": handle.task_id,
    }


@pytest.mark.parametrize(
    "mutator",
    [
        lambda kw: {**kw, "logical_task_name": "demo.other"},
        lambda kw: {**kw, "payload": b'{"spoofed":true}'},
        lambda kw: {**kw, "idempotency_key": "wake-idem-other"},
        lambda kw: {**kw, "run_id": "run-other"},
    ],
    ids=["logical_name", "payload", "idempotency_key", "transport_run_id"],
)
def test_mismatched_wake_rejected_pending_unsettled(
    tmp_path: Path,
    mutator,
) -> None:
    store = SqliteFileDocumentStore(
        tmp_path / "tasks.db",
        cursor_secret=b"arch-freeze-b-wake-mismatch-secret-32",
    )
    queue = DocumentStoreTaskQueue(store, idempotency_store=InMemoryIdempotencyStore())
    handle, calls, registry_cls = _enqueue_demo_echo(queue)
    app = _register_wake_dispatcher(registry_cls(), queue)
    kw = mutator(_valid_wake_kwargs(handle))
    with pytest.raises(DocumentStoreWakeClaimNotGrantedError):
        app.tasks["intergrax.execute"].apply(kwargs=kw)
    assert calls["n"] == 0
    assert queue.get_status(handle) is TaskStatus.PENDING


def test_mismatched_wake_then_valid_wake_executes_once(tmp_path: Path) -> None:
    store = SqliteFileDocumentStore(
        tmp_path / "tasks.db",
        cursor_secret=b"arch-freeze-b-wake-recover-secret-32",
    )
    queue = DocumentStoreTaskQueue(store, idempotency_store=InMemoryIdempotencyStore())
    handle, calls, registry_cls = _enqueue_demo_echo(queue)
    app = _register_wake_dispatcher(registry_cls(), queue)
    bad = {**_valid_wake_kwargs(handle), "payload": b"{}"}
    with pytest.raises(DocumentStoreWakeClaimNotGrantedError):
        app.tasks["intergrax.execute"].apply(kwargs=bad)
    app.tasks["intergrax.execute"].apply(kwargs=_valid_wake_kwargs(handle))
    assert calls["n"] == 1
    assert calls["payload"] == b'{"stored":true}'
    assert queue.get_status(handle) is TaskStatus.SUCCEEDED


def test_mismatched_terminal_wake_not_acknowledged(tmp_path: Path) -> None:
    store = SqliteFileDocumentStore(
        tmp_path / "tasks.db",
        cursor_secret=b"arch-freeze-b-wake-term-mis-secret-32",
    )
    queue = DocumentStoreTaskQueue(store, idempotency_store=InMemoryIdempotencyStore())
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="tenant-a",
            run_id="run-1",
            task_name="demo.echo",
            payload=b"{}",
        )
    )
    claimed = queue.claim_pending(
        limit=1,
        claim_context=TaskRowClaimContext(owner_id="owner-setup", lease_seconds=30),
    )
    assert claimed
    record = store.get(f"intergrax.task_queue.v1:{handle.tenant_id}", handle.task_id)
    assert record is not None
    ownership, _ledger_key = read_claim_from_row(record.data)
    assert ownership is not None
    queue.mark_succeeded(handle, presented_claim=ownership)
    calls = {"n": 0}

    class _Registry(TaskExecutionRegistry):
        def get_handler(self, logical_task_name: str):
            def handler(**_kwargs) -> ToolExecutionResult[_DummyOutput]:
                calls["n"] += 1
                return ToolExecutionResult.ok(_DummyOutput())

            return handler

    app = _register_wake_dispatcher(_Registry(), queue)
    bad = {
        "logical_task_name": "demo.spoof",
        "tenant_id": "tenant-a",
        "run_id": "run-1",
        "payload": b"{}",
        "document_task_id": handle.task_id,
    }
    with pytest.raises(DocumentStoreWakeClaimNotGrantedError):
        app.tasks["intergrax.execute"].apply(kwargs=bad)
    assert calls["n"] == 0
    assert queue.get_status(handle) is TaskStatus.SUCCEEDED
