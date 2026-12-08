# © Artur Czarnecki. All rights reserved.

"""ARCH-FREEZE package B — Celery wake consumes durable document-store rows."""

from __future__ import annotations

import base64
import inspect
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
from celery import Celery
from celery.exceptions import Reject, Retry
from intergrax.contracts.attempt_lifecycle import AttemptTransitionReason
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
)
from intergrax.contracts.execution_terminal import ExecutionTerminalOutcome
from intergrax.contracts.idempotency_store import InvocationUncertaintyError
from intergrax.distributed.contracts.rate_limiter import (
    DistributedRateLimiter,
    RateLimitResult,
)
from intergrax.queueing.contracts.task_queue import TaskExecutionIdentity, TaskRequest, TaskStatus
from intergrax.queueing.providers.document_store.document_store_task_queue import (
    DocumentStoreTaskQueue,
    DocumentStoreWakeClaim,
    DocumentStoreWakeClaimNotGrantedError,
    TaskRowClaimContext,
)
from intergrax.queueing.providers.document_store.task_row_lease import read_claim_from_row
from intergrax.queueing.worker.dispatcher import register_dispatcher_task
from intergrax.queueing.worker.registry import (
    TaskExecutionRegistry,
    mark_background_task_declares_external_side_effects,
    mark_background_task_external_effects_via_runtime_tool_invoker,
    mark_background_task_without_external_side_effects,
)
from intergrax.queueing.worker.result_codec import (
    decode_host_task_result_payload,
)
from intergrax.queueing.worker.retry_policy import RetryPolicy
from intergrax.runtime.background_execution.admission_wiring import (
    wire_background_execution_admission_dependencies,
)
from intergrax.runtime.background_execution.identity_persistence import (
    BackgroundExecutionIdentityPersistence,
    wire_background_execution_identity_persistence,
)
from intergrax.runtime.background_execution.reentry_admission import (
    BackgroundExecutionReentry,
    BackgroundExecutionReentryDisposition,
    admit_background_execution_reentry,
)
from intergrax.runtime.background_execution.transport_ref import BackgroundTransportExecutionRef
from intergrax.runtime.execution.attempt_lifecycle.service import AttemptLifecycleService
from intergrax.runtime.execution.identity_authority import BackgroundTransportIdentity
from intergrax.runtime.task.nexus_worker_execution import NexusTaskWorkerOutput
from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore
from intergrax.tools.execution_models import ToolExecutionResult
from intergrax.utils.attribute_access import optional
from pydantic import BaseModel
from testing_support.cross_process_spine.durable_document_store import SqliteFileDocumentStore
from tests.unit.queueing.worker.dispatcher_test_kv import (
    DispatcherTestKVStore,
    dispatcher_test_causal_persistence,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]


class _DummyOutput(BaseModel):
    value: str = "ok"


_CANONICAL_NESTED_PAYLOAD = {"answer": "af0005", "state": "completed"}


class _SpyRateLimiter(DistributedRateLimiter):
    def __init__(self) -> None:
        self.acquire_calls = 0

    def acquire(
        self,
        *,
        tenant_id: str,
        key: str,
        capacity: int,
        refill_rate_per_second: float,
    ) -> RateLimitResult:
        self.acquire_calls += 1
        return RateLimitResult(allowed=True, remaining_tokens=10.0, retry_after_seconds=0.0)


def _wake_retry_policy() -> RetryPolicy:
    return RetryPolicy(
        max_retries=3,
        initial_backoff_seconds=1.0,
        backoff_multiplier=2.0,
        max_backoff_seconds=None,
        jitter=False,
        retry_on_lock_conflict=True,
        retry_on_handler_exception=True,
    )


def _task_queue_partition(tenant_id: str) -> str:
    return f"intergrax.task_queue.v1:{tenant_id}"


def _register_wake_dispatcher(
    registry: TaskExecutionRegistry,
    queue: DocumentStoreTaskQueue,
    *,
    rate_limiter: DistributedRateLimiter | None = None,
) -> Celery:
    app = Celery("arch-freeze-b-wake-dispatcher")
    app.conf.task_always_eager = True
    app.conf.task_eager_propagates = True
    kv_store = DispatcherTestKVStore()
    admission = wire_background_execution_admission_dependencies(kv_store=kv_store)

    def rate_limit_config(_: str) -> tuple[int, float]:
        return (10, 1.0)

    register_dispatcher_task(
        app=app,
        registry=registry,
        idempotency_store=queue._idempotency_store,
        rate_limiter=rate_limiter,
        retry_policy=_wake_retry_policy() if rate_limiter is not None else None,
        rate_limit_config=rate_limit_config if rate_limiter is not None else None,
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
            @mark_background_task_without_external_side_effects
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
            @mark_background_task_without_external_side_effects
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
            @mark_background_task_without_external_side_effects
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
            @mark_background_task_without_external_side_effects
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


def _exact_wake_registry(recorder: dict) -> TaskExecutionRegistry:
    registry = TaskExecutionRegistry()

    @mark_background_task_without_external_side_effects
    def _echo_handler(**kwargs) -> ToolExecutionResult[_DummyOutput]:
        recorder["handler"] = "demo.echo"
        recorder["n"] = recorder.get("n", 0) + 1
        recorder["payload"] = kwargs.get("payload", b"")
        recorder["idempotency_key"] = kwargs.get("idempotency_key")
        return ToolExecutionResult.ok(_DummyOutput())

    @mark_background_task_without_external_side_effects
    def _ws_echo_handler(**kwargs) -> ToolExecutionResult[_DummyOutput]:
        recorder["handler"] = "demo.echo "
        recorder["n"] = recorder.get("n", 0) + 1
        recorder["payload"] = kwargs.get("payload", b"")
        recorder["idempotency_key"] = kwargs.get("idempotency_key")
        return ToolExecutionResult.ok(_DummyOutput())

    registry.register("demo.echo", _echo_handler)
    registry.register("demo.echo ", _ws_echo_handler)
    return registry


@pytest.mark.parametrize(
    ("task_name", "run_id", "payload", "idem_key", "wake_idem"),
    [
        ("demo.echo", "run-1", b"{}", None, None),
        ("demo.echo", "run-1", b"{}", "", None),
        ("demo.echo ", "run-1 ", b"{} ", " key-1 ", " key-1 "),
    ],
    ids=["plain", "empty_idem", "whitespace_fields"],
)
def test_exact_durable_wake_preserves_request(
    tmp_path: Path,
    task_name: str,
    run_id: str,
    payload: bytes,
    idem_key: str | None,
    wake_idem: str | None,
) -> None:
    store = SqliteFileDocumentStore(
        tmp_path / "tasks.db",
        cursor_secret=b"arch-freeze-b-wake-exact-secret-32b",
    )
    queue = DocumentStoreTaskQueue(store, idempotency_store=InMemoryIdempotencyStore())
    request = TaskRequest(
        tenant_id="tenant-a",
        run_id=run_id,
        task_name=task_name,
        payload=payload,
        idempotency_key=idem_key,
    )
    handle = queue.enqueue(request)
    recorder: dict = {}
    app = _register_wake_dispatcher(_exact_wake_registry(recorder), queue)
    wake_kwargs: dict = {
        "logical_task_name": task_name,
        "tenant_id": "tenant-a",
        "run_id": run_id,
        "payload": payload,
        "document_task_id": handle.task_id,
    }
    if wake_idem is not None:
        wake_kwargs["idempotency_key"] = wake_idem
    app.tasks["intergrax.execute"].apply(kwargs=wake_kwargs)
    assert recorder.get("n") == 1
    assert recorder.get("handler") == task_name
    assert recorder.get("payload") == payload
    row = queue._load(handle)
    assert row is not None
    assert recorder.get("idempotency_key") == queue._request_from_row("tenant-a", row).idempotency_key
    assert queue.get_status(handle) is TaskStatus.SUCCEEDED


@pytest.mark.parametrize(
    "field",
    ["logical_task_name", "run_id", "payload", "idempotency_key"],
)
def test_whitespace_changed_wake_rejected_pending(
    tmp_path: Path,
    field: str,
) -> None:
    store = SqliteFileDocumentStore(
        tmp_path / "tasks.db",
        cursor_secret=b"arch-freeze-b-wake-ws-reject-secret-32",
    )
    queue = DocumentStoreTaskQueue(store, idempotency_store=InMemoryIdempotencyStore())
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="tenant-a",
            run_id="run-1 ",
            task_name="demo.echo ",
            payload=b"{} ",
            idempotency_key=" key-1 ",
        )
    )
    calls = {"n": 0}

    class _Registry(TaskExecutionRegistry):
        def get_handler(self, logical_task_name: str):
            @mark_background_task_without_external_side_effects
            def handler(**_kwargs) -> ToolExecutionResult[_DummyOutput]:
                calls["n"] += 1
                return ToolExecutionResult.ok(_DummyOutput())

            return handler

    app = _register_wake_dispatcher(_Registry(), queue)
    kw = {
        "logical_task_name": "demo.echo ",
        "tenant_id": "tenant-a",
        "run_id": "run-1 ",
        "payload": b"{} ",
        "idempotency_key": " key-1 ",
        "document_task_id": handle.task_id,
    }
    if field == "payload":
        bad = {**kw, "payload": b"{}"}
    elif field == "idempotency_key":
        bad = {**kw, "idempotency_key": "key-1"}
    elif field == "logical_task_name":
        bad = {**kw, "logical_task_name": "demo.echo"}
    else:
        bad = {**kw, "run_id": "run-1"}
    with pytest.raises(DocumentStoreWakeClaimNotGrantedError):
        app.tasks["intergrax.execute"].apply(kwargs=bad)
    assert calls["n"] == 0
    assert queue.get_status(handle) is TaskStatus.PENDING
    app.tasks["intergrax.execute"].apply(kwargs=kw)
    assert calls["n"] == 1


@pytest.mark.parametrize("field", ["logical_task_name", "run_id", "payload", "idempotency_key"])
def test_whitespace_changed_wake_rejected_terminal(
    tmp_path: Path,
    field: str,
) -> None:
    store = SqliteFileDocumentStore(
        tmp_path / "tasks.db",
        cursor_secret=b"arch-freeze-b-wake-ws-term-secret-32b",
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
            @mark_background_task_without_external_side_effects
            def handler(**_kwargs) -> ToolExecutionResult[_DummyOutput]:
                calls["n"] += 1
                return ToolExecutionResult.ok(_DummyOutput())

            return handler

    app = _register_wake_dispatcher(_Registry(), queue)
    kw = {
        "logical_task_name": "demo.echo",
        "tenant_id": "tenant-a",
        "run_id": "run-1",
        "payload": b"{}",
        "document_task_id": handle.task_id,
    }
    if field == "logical_task_name":
        bad = {**kw, "logical_task_name": "demo.echo "}
    elif field == "run_id":
        bad = {**kw, "run_id": "run-1 "}
    elif field == "payload":
        bad = {**kw, "payload": b"{} "}
    else:
        bad = {**kw, "idempotency_key": "x"}
    with pytest.raises(DocumentStoreWakeClaimNotGrantedError):
        app.tasks["intergrax.execute"].apply(kwargs=bad)
    assert calls["n"] == 0
    assert queue.get_status(handle) is TaskStatus.SUCCEEDED


def test_claimed_durable_request_authority(tmp_path: Path) -> None:
    store = SqliteFileDocumentStore(
        tmp_path / "tasks.db",
        cursor_secret=b"arch-freeze-b-wake-claim-auth-secret-32",
    )
    queue = DocumentStoreTaskQueue(store, idempotency_store=InMemoryIdempotencyStore())
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="tenant-a",
            run_id="run-1",
            task_name="demo.echo",
            payload=b'{"stored":true}',
            idempotency_key="wake-idem-1",
        )
    )
    recorder: dict = {}

    @mark_background_task_without_external_side_effects
    def _echo_handler(**kwargs) -> ToolExecutionResult[_DummyOutput]:
        recorder["n"] = recorder.get("n", 0) + 1
        recorder["payload"] = kwargs.get("payload", b"")
        return ToolExecutionResult.ok(_DummyOutput())

    registry = TaskExecutionRegistry()
    registry.register("demo.echo", _echo_handler)
    app = _register_wake_dispatcher(registry, queue)
    wake_kwargs = _valid_wake_kwargs(handle)
    app.tasks["intergrax.execute"].apply(kwargs=wake_kwargs)
    assert recorder.get("n") == 1
    assert recorder.get("payload") == b'{"stored":true}'

    store2 = SqliteFileDocumentStore(
        tmp_path / "tasks2.db",
        cursor_secret=b"arch-freeze-b-wake-claim-bad-secret-32b",
    )
    queue2 = DocumentStoreTaskQueue(store2, idempotency_store=InMemoryIdempotencyStore())
    handle2 = queue2.enqueue(
        TaskRequest(
            tenant_id="tenant-a",
            run_id="run-1",
            task_name="demo.echo",
            payload=b'{"stored":true}',
            idempotency_key="wake-idem-1",
        )
    )
    calls: dict = {}
    app2 = _register_wake_dispatcher(_exact_wake_registry(calls), queue2)
    real_claim = queue2.claim_task_for_wake

    def _forged_claim(h, *, claim_context):
        granted = real_claim(h, claim_context=claim_context)
        if granted is None:
            return None
        forged = replace(granted.request, payload=b'{"forged":true}')
        return DocumentStoreWakeClaim(request=forged, presented_claim=granted.presented_claim)

    with patch.object(queue2, "claim_task_for_wake", side_effect=_forged_claim):
        with pytest.raises(DocumentStoreWakeClaimNotGrantedError):
            app2.tasks["intergrax.execute"].apply(kwargs=_valid_wake_kwargs(handle2))
    assert calls.get("n", 0) == 0
    assert queue2.get_status(handle2) is not TaskStatus.SUCCEEDED


def _register_legacy_dispatcher(
    registry: TaskExecutionRegistry,
    *,
    rate_limiter: DistributedRateLimiter | None = None,
) -> Celery:
    app = Celery("arch-freeze-b-legacy-dispatcher")
    app.conf.task_always_eager = True
    app.conf.task_eager_propagates = True
    kv_store = DispatcherTestKVStore()
    admission = wire_background_execution_admission_dependencies(kv_store=kv_store)

    def rate_limit_config(_: str) -> tuple[int, float]:
        return (10, 1.0)

    register_dispatcher_task(
        app=app,
        registry=registry,
        rate_limiter=rate_limiter,
        retry_policy=_wake_retry_policy() if rate_limiter is not None else None,
        rate_limit_config=rate_limit_config if rate_limiter is not None else None,
        identity_persistence=wire_background_execution_identity_persistence(
            kv_store=kv_store,
        ),
        causal_evidence_persistence=dispatcher_test_causal_persistence(),
        attempt_lifecycle=admission.attempt_lifecycle,
        execution_terminal=admission.execution_terminal,
    )
    return app


def test_wake_without_durable_queue_refused_before_execution(tmp_path: Path) -> None:
    calls = {"handler": 0}

    class _Registry(TaskExecutionRegistry):
        def get_handler(self, logical_task_name: str):
            @mark_background_task_without_external_side_effects
            def handler(**_kwargs) -> ToolExecutionResult[_DummyOutput]:
                calls["handler"] += 1
                return ToolExecutionResult.ok(_DummyOutput())

            return handler

    rate_limiter = _SpyRateLimiter()
    app = _register_legacy_dispatcher(_Registry(), rate_limiter=rate_limiter)
    wake_kwargs = {
        "logical_task_name": "demo.echo",
        "tenant_id": "tenant-a",
        "run_id": "run-1",
        "payload": b"{}",
        "document_task_id": "orphan-row-id",
    }
    with (
        patch(
            "intergrax.queueing.worker.dispatcher.admit_background_execution_reentry",
        ) as reentry_spy,
        patch(
            "intergrax.queueing.worker.dispatcher.admit_background_execution_handler",
        ) as handler_spy,
    ):
        with pytest.raises(DocumentStoreWakeClaimNotGrantedError):
            app.tasks["intergrax.execute"].apply(kwargs=wake_kwargs)
        reentry_spy.assert_not_called()
        handler_spy.assert_not_called()
    assert calls["handler"] == 0
    assert rate_limiter.acquire_calls == 0


@pytest.mark.parametrize(
    "document_task_id",
    [pytest.param(None, id="omitted"), pytest.param("", id="empty_string")],
)
def test_durable_dispatcher_without_row_id_refused_before_execution(
    tmp_path: Path,
    document_task_id: str | None,
) -> None:
    store = SqliteFileDocumentStore(
        tmp_path / "tasks.db",
        cursor_secret=b"arch-freeze-b-wake-no-row-secret-32",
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
    calls = {"handler": 0}

    class _Registry(TaskExecutionRegistry):
        def get_handler(self, logical_task_name: str):
            @mark_background_task_without_external_side_effects
            def handler(**_kwargs) -> ToolExecutionResult[_DummyOutput]:
                calls["handler"] += 1
                return ToolExecutionResult.ok(_DummyOutput())

            return handler

    rate_limiter = _SpyRateLimiter()
    app = _register_wake_dispatcher(_Registry(), queue, rate_limiter=rate_limiter)
    kw: dict = {
        "logical_task_name": "demo.echo",
        "tenant_id": "tenant-a",
        "run_id": "run-1",
        "payload": b"{}",
    }
    if document_task_id is not None:
        kw["document_task_id"] = document_task_id
    with (
        patch(
            "intergrax.queueing.worker.dispatcher.admit_background_execution_reentry",
        ) as reentry_spy,
        patch(
            "intergrax.queueing.worker.dispatcher.admit_background_execution_handler",
        ) as handler_spy,
    ):
        with pytest.raises(DocumentStoreWakeClaimNotGrantedError):
            app.tasks["intergrax.execute"].apply(kwargs=kw)
        reentry_spy.assert_not_called()
        handler_spy.assert_not_called()
    assert calls["handler"] == 0
    assert queue.get_status(handle) is TaskStatus.PENDING
    assert rate_limiter.acquire_calls == 0


def test_explicit_legacy_dispatch_without_row_id_still_executes() -> None:
    calls = {"n": 0}

    class _Registry(TaskExecutionRegistry):
        def get_handler(self, logical_task_name: str):
            @mark_background_task_without_external_side_effects
            def handler(**_kwargs) -> ToolExecutionResult[_DummyOutput]:
                calls["n"] += 1
                return ToolExecutionResult.ok(_DummyOutput())

            return handler

    app = _register_legacy_dispatcher(_Registry())
    result = app.tasks["intergrax.execute"].apply(
        kwargs={
            "logical_task_name": "demo.echo",
            "tenant_id": "tenant-a",
            "run_id": "run-1",
            "payload": b"{}",
        }
    )
    assert result.successful()
    assert calls["n"] == 1


def _reopen_queue(
    tmp_path: Path,
    *,
    cursor_secret: bytes,
) -> tuple[SqliteFileDocumentStore, DocumentStoreTaskQueue]:
    store = SqliteFileDocumentStore(
        tmp_path / "tasks.db",
        cursor_secret=cursor_secret,
    )
    queue = DocumentStoreTaskQueue(store, idempotency_store=InMemoryIdempotencyStore())
    return store, queue


def _nexus_wake_registry(
    *,
    calls: dict[str, int],
    store: SqliteFileDocumentStore,
    handle,
    fault: str | None = None,
) -> TaskExecutionRegistry:
    partition = _task_queue_partition(handle.tenant_id)

    class _Registry(TaskExecutionRegistry):
        def get_handler(self, logical_task_name: str):
            @mark_background_task_without_external_side_effects
            def handler(**_kwargs) -> ToolExecutionResult[NexusTaskWorkerOutput]:
                calls["n"] += 1
                if fault == "delete_row":
                    store.delete(partition, handle.task_id)
                elif fault == "nonterminal_row":
                    record = store.get(partition, handle.task_id)
                    assert record is not None
                    data = dict(record.data)
                    data["status"] = TaskStatus.PENDING.value
                    data["output_base64"] = None
                    from intergrax.integrations.contracts.document_store import DocumentRecord

                    store.put(
                        DocumentRecord(partition_key=partition, row_key=handle.task_id, data=data),
                    )
                elif fault == "conflicting_succeeded":
                    record = store.get(partition, handle.task_id)
                    assert record is not None
                    data = dict(record.data)
                    data["status"] = TaskStatus.SUCCEEDED.value
                    data["output_base64"] = base64.b64encode(b"conflicting-terminal").decode("ascii")
                    from intergrax.integrations.contracts.document_store import DocumentRecord

                    store.put(
                        DocumentRecord(partition_key=partition, row_key=handle.task_id, data=data),
                    )
                elif fault == "conflicting_failed":
                    record = store.get(partition, handle.task_id)
                    assert record is not None
                    data = dict(record.data)
                    data["status"] = TaskStatus.FAILED.value
                    data["error_message"] = "already_failed"
                    data["output_base64"] = None
                    from intergrax.integrations.contracts.document_store import DocumentRecord

                    store.put(
                        DocumentRecord(partition_key=partition, row_key=handle.task_id, data=data),
                    )
                return ToolExecutionResult.ok(
                    NexusTaskWorkerOutput(result_payload=_CANONICAL_NESTED_PAYLOAD),
                )

            return handler

    return _Registry()


def test_durable_wake_persists_canonical_host_result(tmp_path: Path) -> None:
    secret = b"af-0005-wake-canonical-secret-32b0"
    store, queue = _reopen_queue(tmp_path, cursor_secret=secret)
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="tenant-a",
            run_id="run-1",
            task_name="demo.echo",
            payload=b"{}",
            idempotency_key="wake-canonical-1",
        ),
    )
    calls = {"n": 0}
    app = _register_wake_dispatcher(_nexus_wake_registry(calls=calls, store=store, handle=handle), queue)
    returned = app.tasks["intergrax.execute"].apply(
        kwargs={
            "logical_task_name": "demo.echo",
            "tenant_id": "tenant-a",
            "run_id": "run-1",
            "payload": b"{}",
            "idempotency_key": "wake-canonical-1",
            "document_task_id": handle.task_id,
        },
    )
    assert returned.successful()
    assert calls["n"] == 1
    persisted = queue.get_result(handle)
    assert persisted is not None
    assert persisted.status is TaskStatus.SUCCEEDED
    returned_bytes = returned.result
    assert isinstance(returned_bytes, bytes)
    assert returned_bytes == persisted.output
    assert decode_host_task_result_payload(persisted.output) == _CANONICAL_NESTED_PAYLOAD

    _, queue_reopened = _reopen_queue(tmp_path, cursor_secret=secret)
    reopened = queue_reopened.get_result(handle)
    assert reopened is not None
    assert reopened.output == persisted.output
    assert decode_host_task_result_payload(reopened.output) == _CANONICAL_NESTED_PAYLOAD

    calls["n"] = 0
    app.tasks["intergrax.execute"].apply(
        kwargs={
            "logical_task_name": "demo.echo",
            "tenant_id": "tenant-a",
            "run_id": "run-1",
            "payload": b"{}",
            "idempotency_key": "wake-canonical-1",
            "document_task_id": handle.task_id,
        },
    )
    assert calls["n"] == 0
    assert queue_reopened.get_result(handle).output == persisted.output


@pytest.mark.parametrize(
    "fault",
    [
        "delete_row",
        "nonterminal_row",
        "conflicting_succeeded",
        "conflicting_failed",
    ],
    ids=["missing", "nonterminal", "conflicting_succeeded", "conflicting_failed"],
)
def test_durable_wake_refuses_unconfirmed_settlement(tmp_path: Path, fault: str) -> None:
    secret = b"af-0005-wake-settlement-secret-32b"
    store, queue = _reopen_queue(tmp_path, cursor_secret=secret)
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="tenant-a",
            run_id="run-1",
            task_name="demo.echo",
            payload=b"{}",
            idempotency_key=f"wake-settle-{fault}",
        ),
    )
    calls = {"n": 0}
    app = _register_wake_dispatcher(
        _nexus_wake_registry(calls=calls, store=store, handle=handle, fault=fault),
        queue,
    )
    with pytest.raises(DocumentStoreWakeClaimNotGrantedError):
        app.tasks["intergrax.execute"].apply(
            kwargs={
                "logical_task_name": "demo.echo",
                "tenant_id": "tenant-a",
                "run_id": "run-1",
                "payload": b"{}",
                "idempotency_key": f"wake-settle-{fault}",
                "document_task_id": handle.task_id,
            },
        )
    assert calls["n"] == 1


def test_durable_wake_failed_result_remains_failed(tmp_path: Path) -> None:
    secret = b"af-0005-wake-failed-secret-32byte"
    store, queue = _reopen_queue(tmp_path, cursor_secret=secret)
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="tenant-a",
            run_id="run-1",
            task_name="demo.echo",
            payload=b"{}",
            idempotency_key="wake-failed-1",
        ),
    )
    calls = {"n": 0}

    class _Registry(TaskExecutionRegistry):
        def get_handler(self, logical_task_name: str):
            @mark_background_task_without_external_side_effects
            def handler(**_kwargs) -> ToolExecutionResult[NexusTaskWorkerOutput]:
                calls["n"] += 1
                return ToolExecutionResult.fail("demo_fail", "logical_handler_failed")

            return handler

    app = _register_wake_dispatcher(_Registry(), queue)
    returned = app.tasks["intergrax.execute"].apply(
        kwargs={
            "logical_task_name": "demo.echo",
            "tenant_id": "tenant-a",
            "run_id": "run-1",
            "payload": b"{}",
            "idempotency_key": "wake-failed-1",
            "document_task_id": handle.task_id,
        },
    )
    assert returned.successful()
    durable = queue.get_result(handle)
    assert durable is not None
    assert durable.status is TaskStatus.FAILED
    assert durable.error_message == "logical_handler_failed"
    assert durable.output is None
    assert calls["n"] == 1


def test_durable_wake_failed_settlement_unconfirmed(tmp_path: Path) -> None:
    secret = b"af-0005-wake-failed-settle-32b00"
    store, queue = _reopen_queue(tmp_path, cursor_secret=secret)
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="tenant-a",
            run_id="run-1",
            task_name="demo.echo",
            payload=b"{}",
            idempotency_key="wake-failed-settle",
        ),
    )
    calls = {"n": 0}

    class _Registry(TaskExecutionRegistry):
        def get_handler(self, logical_task_name: str):
            @mark_background_task_without_external_side_effects
            def handler(**_kwargs) -> ToolExecutionResult[NexusTaskWorkerOutput]:
                calls["n"] += 1
                store.delete(_task_queue_partition(handle.tenant_id), handle.task_id)
                return ToolExecutionResult.fail("demo_fail", "logical_handler_failed")

            return handler

    app = _register_wake_dispatcher(_Registry(), queue)
    with pytest.raises(DocumentStoreWakeClaimNotGrantedError):
        app.tasks["intergrax.execute"].apply(
            kwargs={
                "logical_task_name": "demo.echo",
                "tenant_id": "tenant-a",
                "run_id": "run-1",
                "payload": b"{}",
                "idempotency_key": "wake-failed-settle",
                "document_task_id": handle.task_id,
            },
        )
    assert calls["n"] == 1


_AF0006_CELERY_TRANSPORT = "af0006-celery-transport-fixed-id01"


def _af0006_carried_identity() -> TaskExecutionIdentity:
    return TaskExecutionIdentity(
        task_id=mint_task_id(),
        run_id=mint_run_id(),
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
    )


def _af0006_alternate_carried_identity() -> TaskExecutionIdentity:
    return TaskExecutionIdentity(
        task_id=mint_task_id(),
        run_id=mint_run_id(),
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
    )


def _register_wake_dispatcher_with_lifecycle(
    registry: TaskExecutionRegistry,
    queue: DocumentStoreTaskQueue,
) -> tuple[Celery, BackgroundExecutionIdentityPersistence, AttemptLifecycleService]:
    kv_store = DispatcherTestKVStore()
    admission = wire_background_execution_admission_dependencies(kv_store=kv_store)
    identity_persistence = wire_background_execution_identity_persistence(kv_store=kv_store)
    app = Celery("arch-freeze-af0006-wake-dispatcher")
    app.conf.task_always_eager = True
    app.conf.task_eager_propagates = True
    register_dispatcher_task(
        app=app,
        registry=registry,
        idempotency_store=queue._idempotency_store,
        identity_persistence=identity_persistence,
        causal_evidence_persistence=dispatcher_test_causal_persistence(),
        attempt_lifecycle=admission.attempt_lifecycle,
        execution_terminal=admission.execution_terminal,
        document_store_task_queue=queue,
    )
    return app, identity_persistence, admission.attempt_lifecycle


def _register_wake_dispatcher_with_lifecycle_and_terminal(
    registry: TaskExecutionRegistry,
    queue: DocumentStoreTaskQueue,
):
    kv_store = DispatcherTestKVStore()
    admission = wire_background_execution_admission_dependencies(kv_store=kv_store)
    identity_persistence = wire_background_execution_identity_persistence(kv_store=kv_store)
    app = Celery("arch-freeze-af0007-wake-dispatcher")
    app.conf.task_always_eager = True
    app.conf.task_eager_propagates = True
    register_dispatcher_task(
        app=app,
        registry=registry,
        idempotency_store=queue._idempotency_store,
        identity_persistence=identity_persistence,
        causal_evidence_persistence=dispatcher_test_causal_persistence(),
        attempt_lifecycle=admission.attempt_lifecycle,
        execution_terminal=admission.execution_terminal,
        document_store_task_queue=queue,
    )
    return app, identity_persistence, admission.attempt_lifecycle, admission.execution_terminal


def _af0006_wake_kwargs(handle) -> dict:
    return {
        "logical_task_name": "demo.echo",
        "tenant_id": handle.tenant_id,
        "run_id": "run-transport-1",
        "payload": b"{}",
        "document_task_id": handle.task_id,
    }


def test_durable_wake_preserves_carried_canonical_identity(tmp_path: Path) -> None:
    store = SqliteFileDocumentStore(
        tmp_path / "tasks.db",
        cursor_secret=b"af0006-wake-preserve-carried-32b0",
    )
    queue = DocumentStoreTaskQueue(store, idempotency_store=InMemoryIdempotencyStore())
    carried = _af0006_carried_identity()
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="tenant-a",
            run_id="run-transport-1",
            task_name="demo.echo",
            payload=b"{}",
            identity=carried,
        ),
    )
    recorder: dict = {}

    @mark_background_task_without_external_side_effects
    def _handler(**kwargs) -> ToolExecutionResult[_DummyOutput]:
        recorder["n"] = recorder.get("n", 0) + 1
        ex = kwargs.get("execution_identity")
        recorder["tenant"] = kwargs.get("tenant_id")
        recorder["task_id"] = str(ex.task_id) if ex is not None else None
        recorder["run_id"] = str(ex.run_id) if ex is not None else None
        recorder["attempt_id"] = str(ex.attempt_id) if ex is not None else None
        recorder["execution_id"] = str(ex.execution_id) if ex is not None else None
        return ToolExecutionResult.ok(_DummyOutput())

    registry = TaskExecutionRegistry()
    registry.register("demo.echo", _handler)
    app = _register_wake_dispatcher(registry, queue)
    kwargs = _af0006_wake_kwargs(handle)
    app.tasks["intergrax.execute"].apply(kwargs=kwargs, task_id=_AF0006_CELERY_TRANSPORT)
    assert recorder.get("n") == 1
    assert recorder["tenant"] == "tenant-a"
    assert recorder["task_id"] == carried.task_id
    assert recorder["run_id"] == carried.run_id
    assert recorder["attempt_id"] == carried.attempt_id
    assert recorder["execution_id"] == carried.execution_id
    assert queue.get_status(handle) is TaskStatus.SUCCEEDED
    app.tasks["intergrax.execute"].apply(kwargs=kwargs, task_id=_AF0006_CELERY_TRANSPORT)
    assert recorder.get("n") == 1


@pytest.mark.parametrize("conflict_field", ["task_id", "run_id", "attempt_id", "execution_id"])
def test_durable_wake_refuses_conflicting_carried_identity(
    tmp_path: Path,
    conflict_field: str,
) -> None:
    store = SqliteFileDocumentStore(
        tmp_path / "tasks.db",
        cursor_secret=f"af0006-wake-conflict-{conflict_field}-32".encode()[:32].ljust(32, b"0"),
    )
    queue = DocumentStoreTaskQueue(store, idempotency_store=InMemoryIdempotencyStore())
    carried = _af0006_carried_identity()
    alternate = _af0006_alternate_carried_identity()
    preexisting = replace(carried, **{conflict_field: optional(alternate, conflict_field)})
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="tenant-a",
            run_id="run-transport-1",
            task_name="demo.echo",
            payload=b"{}",
            identity=carried,
        ),
    )
    calls = {"n": 0}

    class _Registry(TaskExecutionRegistry):
        def get_handler(self, logical_task_name: str):
            @mark_background_task_without_external_side_effects
            def handler(**_kwargs) -> ToolExecutionResult[_DummyOutput]:
                calls["n"] += 1
                return ToolExecutionResult.ok(_DummyOutput())

            return handler

    app, identity_persistence, _ = _register_wake_dispatcher_with_lifecycle(_Registry(), queue)
    transport_ref = BackgroundTransportExecutionRef(
        tenant_id="tenant-a",
        provider="celery",
        transport_task_id=_AF0006_CELERY_TRANSPORT,
    )
    identity_persistence.store_if_absent(
        transport_ref,
        BackgroundTransportIdentity(
            task_id=preexisting.task_id,
            run_id=preexisting.run_id,
            attempt_id=preexisting.attempt_id,
            execution_id=preexisting.execution_id,
        ),
    )
    with pytest.raises(DocumentStoreWakeClaimNotGrantedError):
        app.tasks["intergrax.execute"].apply(
            kwargs=_af0006_wake_kwargs(handle),
            task_id=_AF0006_CELERY_TRANSPORT,
        )
    assert calls["n"] == 0
    assert queue.get_status(handle) is not TaskStatus.SUCCEEDED


def test_durable_wake_conflicting_mapping_exact_control_allows_matching(tmp_path: Path) -> None:
    store = SqliteFileDocumentStore(
        tmp_path / "tasks.db",
        cursor_secret=b"af0006-wake-exact-mapping-control-32",
    )
    queue = DocumentStoreTaskQueue(store, idempotency_store=InMemoryIdempotencyStore())
    carried = _af0006_carried_identity()
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="tenant-a",
            run_id="run-transport-1",
            task_name="demo.echo",
            payload=b"{}",
            identity=carried,
        ),
    )
    calls = {"n": 0}

    class _Registry(TaskExecutionRegistry):
        def get_handler(self, logical_task_name: str):
            @mark_background_task_without_external_side_effects
            def handler(**_kwargs) -> ToolExecutionResult[_DummyOutput]:
                calls["n"] += 1
                return ToolExecutionResult.ok(_DummyOutput())

            return handler

    app, identity_persistence, _ = _register_wake_dispatcher_with_lifecycle(_Registry(), queue)
    transport_ref = BackgroundTransportExecutionRef(
        tenant_id="tenant-a",
        provider="celery",
        transport_task_id=_AF0006_CELERY_TRANSPORT,
    )
    identity_persistence.store_if_absent(
        transport_ref,
        BackgroundTransportIdentity(
            task_id=carried.task_id,
            run_id=carried.run_id,
            attempt_id=carried.attempt_id,
            execution_id=carried.execution_id,
        ),
    )
    app.tasks["intergrax.execute"].apply(
        kwargs=_af0006_wake_kwargs(handle),
        task_id=_AF0006_CELERY_TRANSPORT,
    )
    assert calls["n"] == 1
    assert queue.get_status(handle) is TaskStatus.SUCCEEDED


@pytest.mark.parametrize(
    "tamper",
    [
        "foreign_tenant",
        "missing_identity",
        "task_id",
        "run_id",
        "attempt_id",
        "execution_id",
    ],
)
def test_durable_wake_refuses_claimed_identity_mismatch(tmp_path: Path, tamper: str) -> None:
    store = SqliteFileDocumentStore(
        tmp_path / "tasks.db",
        cursor_secret=f"af0006-wake-claim-tamper-{tamper}-32".encode()[:32].ljust(32, b"0"),
    )
    queue = DocumentStoreTaskQueue(store, idempotency_store=InMemoryIdempotencyStore())
    carried = _af0006_carried_identity()
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="tenant-a",
            run_id="run-transport-1",
            task_name="demo.echo",
            payload=b"{}",
            identity=carried,
        ),
    )
    calls = {"n": 0}

    class _Registry(TaskExecutionRegistry):
        def get_handler(self, logical_task_name: str):
            @mark_background_task_without_external_side_effects
            def handler(**_kwargs) -> ToolExecutionResult[_DummyOutput]:
                calls["n"] += 1
                return ToolExecutionResult.ok(_DummyOutput())

            return handler

    app = _register_wake_dispatcher(_Registry(), queue)
    real_claim = queue.claim_task_for_wake

    def _tampered_claim(h, *, claim_context):
        granted = real_claim(h, claim_context=claim_context)
        if granted is None:
            return None
        request = granted.request
        if tamper == "foreign_tenant":
            request = replace(request, tenant_id="tenant-foreign")
        elif tamper == "missing_identity":
            request = replace(request, identity=None)
        else:
            alt = _af0006_alternate_carried_identity()
            request = replace(request, identity=replace(carried, **{tamper: optional(alt, tamper)}))
        return DocumentStoreWakeClaim(request=request, presented_claim=granted.presented_claim)

    with patch.object(queue, "claim_task_for_wake", side_effect=_tampered_claim):
        with pytest.raises(DocumentStoreWakeClaimNotGrantedError):
            app.tasks["intergrax.execute"].apply(
                kwargs=_af0006_wake_kwargs(handle),
                task_id=_AF0006_CELERY_TRANSPORT,
            )
    assert calls["n"] == 0
    row = store.get(_task_queue_partition("tenant-a"), handle.task_id)
    assert row is not None
    assert row.data.get("identity", {}).get("task_id") == carried.task_id


def test_durable_wake_refuses_claimed_identity_mismatch_matching_control(tmp_path: Path) -> None:
    store = SqliteFileDocumentStore(
        tmp_path / "tasks.db",
        cursor_secret=b"af0006-wake-claim-match-control-32b",
    )
    queue = DocumentStoreTaskQueue(store, idempotency_store=InMemoryIdempotencyStore())
    carried = _af0006_carried_identity()
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="tenant-a",
            run_id="run-transport-1",
            task_name="demo.echo",
            payload=b"{}",
            identity=carried,
        ),
    )
    calls = {"n": 0}

    class _Registry(TaskExecutionRegistry):
        def get_handler(self, logical_task_name: str):
            @mark_background_task_without_external_side_effects
            def handler(**_kwargs) -> ToolExecutionResult[_DummyOutput]:
                calls["n"] += 1
                return ToolExecutionResult.ok(_DummyOutput())

            return handler

    app = _register_wake_dispatcher(_Registry(), queue)
    app.tasks["intergrax.execute"].apply(
        kwargs=_af0006_wake_kwargs(handle),
        task_id=_AF0006_CELERY_TRANSPORT,
    )
    assert calls["n"] == 1


def test_durable_wake_uses_active_attempt_for_carried_identity(tmp_path: Path) -> None:
    store = SqliteFileDocumentStore(
        tmp_path / "tasks.db",
        cursor_secret=b"af0006-wake-active-attempt-a2---32",
    )
    queue = DocumentStoreTaskQueue(store, idempotency_store=InMemoryIdempotencyStore())
    carried = _af0006_carried_identity()
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="tenant-a",
            run_id="run-transport-1",
            task_name="demo.echo",
            payload=b"{}",
            identity=carried,
        ),
    )
    recorder: dict = {}

    @mark_background_task_without_external_side_effects
    def _handler(**kwargs) -> ToolExecutionResult[_DummyOutput]:
        recorder["attempts"] = recorder.get("attempts", [])
        ex = kwargs.get("execution_identity")
        recorder["attempts"].append(str(ex.attempt_id) if ex is not None else None)
        return ToolExecutionResult.ok(_DummyOutput())

    registry = TaskExecutionRegistry()
    registry.register("demo.echo", _handler)
    app, identity_persistence, attempt_lifecycle = _register_wake_dispatcher_with_lifecycle(registry, queue)
    transport_ref = BackgroundTransportExecutionRef(
        tenant_id="tenant-a",
        provider="celery",
        transport_task_id=_AF0006_CELERY_TRANSPORT,
    )
    identity_persistence.store_if_absent(
        transport_ref,
        BackgroundTransportIdentity(
            task_id=carried.task_id,
            run_id=carried.run_id,
            attempt_id=carried.attempt_id,
            execution_id=carried.execution_id,
        ),
    )
    attempt_lifecycle.record_initial_attempt(
        tenant_id="tenant-a",
        run_id=carried.run_id,
        attempt_id=carried.attempt_id,
    )
    a2 = attempt_lifecycle.transition_to_next_attempt(
        tenant_id="tenant-a",
        run_id=carried.run_id,
        expected_attempt_id=carried.attempt_id,
        reason=AttemptTransitionReason.RETRY,
    ).active_attempt_id
    app.tasks["intergrax.execute"].apply(
        kwargs=_af0006_wake_kwargs(handle),
        task_id=_AF0006_CELERY_TRANSPORT,
    )
    assert recorder["attempts"] == [a2]
    loaded = identity_persistence.load(transport_ref)
    assert loaded is not None
    assert str(loaded.attempt_id) == carried.attempt_id


def _af0007_commit_recorded_terminal(
    *,
    identity_persistence: BackgroundExecutionIdentityPersistence,
    execution_terminal,
    carried: TaskExecutionIdentity,
    outcome: ExecutionTerminalOutcome,
    tenant_id: str = "tenant-a",
    reason: str = "af0007",
) -> None:
    transport_ref = BackgroundTransportExecutionRef(
        tenant_id=tenant_id,
        provider="celery",
        transport_task_id=_AF0006_CELERY_TRANSPORT,
    )
    identity_persistence.store_if_absent(
        transport_ref,
        BackgroundTransportIdentity(
            task_id=carried.task_id,
            run_id=carried.run_id,
            attempt_id=carried.attempt_id,
            execution_id=carried.execution_id,
        ),
    )
    execution_terminal.commit_terminal_outcome(
        tenant_id=tenant_id,
        task_id=carried.task_id,
        run_id=carried.run_id,
        outcome=outcome,
        reason=reason,
    )


@pytest.mark.parametrize(
    "tamper",
    [
        "foreign_tenant",
        "missing_identity",
        "task_id",
        "run_id",
        "attempt_id",
        "execution_id",
        "principal_id",
        "trace_id",
        "logical_task_name",
        "payload",
        "transport_run_id",
        "idempotency_key",
    ],
)
def test_durable_wake_refuses_non_authoritative_claim(tmp_path: Path, tamper: str) -> None:
    store = SqliteFileDocumentStore(
        tmp_path / "tasks.db",
        cursor_secret=f"af0007-wake-claim-{tamper}-32bytes".encode()[:32].ljust(32, b"0"),
    )
    queue = DocumentStoreTaskQueue(store, idempotency_store=InMemoryIdempotencyStore())
    carried = _af0006_carried_identity()
    idem = "idem-af0007" if tamper == "idempotency_key" else None
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="tenant-a",
            run_id="run-transport-1",
            task_name="demo.echo",
            payload=b"{}",
            identity=carried,
            idempotency_key=idem,
        ),
    )
    calls = {"n": 0}

    class _Registry(TaskExecutionRegistry):
        def get_handler(self, logical_task_name: str):
            @mark_background_task_without_external_side_effects
            def handler(**_kwargs) -> ToolExecutionResult[_DummyOutput]:
                calls["n"] += 1
                return ToolExecutionResult.ok(_DummyOutput())

            return handler

    app = _register_wake_dispatcher(_Registry(), queue)
    real_claim = queue.claim_task_for_wake
    wake_kwargs = _af0006_wake_kwargs(handle)
    if tamper == "logical_task_name":
        wake_kwargs = {**wake_kwargs, "logical_task_name": "other.task"}
    elif tamper == "payload":
        wake_kwargs = {**wake_kwargs, "payload": b"X"}
    elif tamper == "transport_run_id":
        wake_kwargs = {**wake_kwargs, "run_id": "other-run"}
    elif tamper == "idempotency_key":
        wake_kwargs = {**wake_kwargs, "idempotency_key": "other-key"}

    def _tampered_claim(h, *, claim_context):
        granted = real_claim(h, claim_context=claim_context)
        if granted is None:
            return None
        request = granted.request
        if tamper == "foreign_tenant":
            request = replace(request, tenant_id="tenant-foreign")
        elif tamper == "missing_identity":
            request = replace(request, identity=None)
        elif tamper == "logical_task_name":
            request = replace(request, task_name="other.task")
        elif tamper == "payload":
            request = replace(request, payload=b"X")
        elif tamper == "transport_run_id":
            request = replace(request, run_id="other-run")
        elif tamper == "idempotency_key":
            request = replace(request, idempotency_key="other-key")
        else:
            alt = _af0006_alternate_carried_identity()
            if tamper in ("principal_id", "trace_id"):
                request = replace(request, identity=replace(carried, **{tamper: f"tamper-{tamper}"}))
            else:
                request = replace(request, identity=replace(carried, **{tamper: optional(alt, tamper)}))
        return DocumentStoreWakeClaim(request=request, presented_claim=granted.presented_claim)

    with patch.object(queue, "claim_task_for_wake", side_effect=_tampered_claim):
        with pytest.raises(DocumentStoreWakeClaimNotGrantedError):
            app.tasks["intergrax.execute"].apply(kwargs=wake_kwargs, task_id=_AF0006_CELERY_TRANSPORT)
    assert calls["n"] == 0


def test_durable_wake_terminal_reentry_identity_mismatch(tmp_path: Path) -> None:
    from intergrax.runtime.background_execution.bootstrap import BackgroundExecutionIdentity

    store = SqliteFileDocumentStore(
        tmp_path / "tasks.db",
        cursor_secret=b"af0007-wake-terminal-id-mismatch-32",
    )
    queue = DocumentStoreTaskQueue(store, idempotency_store=InMemoryIdempotencyStore())
    carried = _af0006_carried_identity()
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="tenant-a",
            run_id="run-transport-1",
            task_name="demo.echo",
            payload=b"{}",
            identity=carried,
        ),
    )
    calls = {"n": 0}
    registry = TaskExecutionRegistry()
    ok_handler = mark_background_task_without_external_side_effects(lambda **_k: ToolExecutionResult.ok(_DummyOutput()))
    registry.register("demo.echo", ok_handler)
    bundle = _register_wake_dispatcher_with_lifecycle_and_terminal(registry, queue)
    app, identity_persistence, _, execution_terminal = bundle
    _af0007_commit_recorded_terminal(
        identity_persistence=identity_persistence,
        execution_terminal=execution_terminal,
        carried=carried,
        outcome=ExecutionTerminalOutcome.FAILED,
    )
    real = admit_background_execution_reentry

    def _mismatch_reentry(**kwargs):
        reentry = real(**kwargs)
        if reentry.disposition is BackgroundExecutionReentryDisposition.TERMINAL_ALREADY_RECORDED:
            bad = BackgroundExecutionIdentity(
                tenant_id=reentry.identity.tenant_id,
                task_id=reentry.identity.task_id,
                run_id=reentry.identity.run_id,
                attempt_id=reentry.identity.attempt_id,
                execution_id=mint_execution_id(),
            )
            return BackgroundExecutionReentry(identity=bad, disposition=reentry.disposition)
        return reentry

    with patch(
        "intergrax.queueing.worker.dispatcher.admit_background_execution_reentry",
        side_effect=_mismatch_reentry,
    ):
        with pytest.raises(DocumentStoreWakeClaimNotGrantedError):
            app.tasks["intergrax.execute"].apply(kwargs=_af0006_wake_kwargs(handle), task_id=_AF0006_CELERY_TRANSPORT)
    assert calls["n"] == 0
    assert queue.get_status(handle) is TaskStatus.RUNNING


@pytest.mark.parametrize("outcome", [ExecutionTerminalOutcome.FAILED, ExecutionTerminalOutcome.CANCELLED])
def test_durable_wake_reconciles_unsuccessful_terminal(tmp_path: Path, outcome: ExecutionTerminalOutcome) -> None:
    store = SqliteFileDocumentStore(
        tmp_path / "tasks.db",
        cursor_secret=f"af0007-wake-terminal-{outcome.value}-32b".encode()[:32].ljust(32, b"0"),
    )
    queue = DocumentStoreTaskQueue(store, idempotency_store=InMemoryIdempotencyStore())
    carried = _af0006_carried_identity()
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="tenant-a",
            run_id="run-transport-1",
            task_name="demo.echo",
            payload=b"{}",
            identity=carried,
        ),
    )
    calls = {"n": 0}
    registry = TaskExecutionRegistry()

    @mark_background_task_without_external_side_effects
    def _inc_and_ok(**_k):
        calls["n"] += 1
        return ToolExecutionResult.ok(_DummyOutput())

    registry.register("demo.echo", _inc_and_ok)
    bundle = _register_wake_dispatcher_with_lifecycle_and_terminal(registry, queue)
    app, identity_persistence, _, execution_terminal = bundle
    _af0007_commit_recorded_terminal(
        identity_persistence=identity_persistence,
        execution_terminal=execution_terminal,
        carried=carried,
        outcome=outcome,
    )
    app.tasks["intergrax.execute"].apply(kwargs=_af0006_wake_kwargs(handle), task_id=_AF0006_CELERY_TRANSPORT)
    assert calls["n"] == 0
    result = queue.get_result(handle)
    assert result is not None
    assert result.status is TaskStatus.FAILED
    assert outcome.value in (result.error_message or "")


def test_durable_wake_refuses_unresolved_terminal(tmp_path: Path) -> None:
    store = SqliteFileDocumentStore(
        tmp_path / "tasks.db",
        cursor_secret=b"af0007-wake-unresolved-terminal-32b",
    )
    queue = DocumentStoreTaskQueue(store, idempotency_store=InMemoryIdempotencyStore())
    carried = _af0006_carried_identity()
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="tenant-a",
            run_id="run-transport-1",
            task_name="demo.echo",
            payload=b"{}",
            identity=carried,
        ),
    )
    calls = {"n": 0}
    registry = TaskExecutionRegistry()

    @mark_background_task_without_external_side_effects
    def _inc_and_ok(**_k):
        calls["n"] += 1
        return ToolExecutionResult.ok(_DummyOutput())

    registry.register("demo.echo", _inc_and_ok)
    bundle = _register_wake_dispatcher_with_lifecycle_and_terminal(registry, queue)
    app, identity_persistence, _, execution_terminal = bundle
    _af0007_commit_recorded_terminal(
        identity_persistence=identity_persistence,
        execution_terminal=execution_terminal,
        carried=carried,
        outcome=ExecutionTerminalOutcome.COMPLETED,
    )
    with pytest.raises(DocumentStoreWakeClaimNotGrantedError):
        app.tasks["intergrax.execute"].apply(kwargs=_af0006_wake_kwargs(handle), task_id=_AF0006_CELERY_TRANSPORT)
    assert calls["n"] == 0
    assert queue.get_status(handle) is TaskStatus.RUNNING


@pytest.mark.parametrize("failed_write", ["mark_succeeded", "mark_failed", "mark_failed_after_raise"])
def test_durable_wake_unrecorded_end_requeues_message_instead_of_ack(tmp_path: Path, failed_write: str) -> None:
    store = SqliteFileDocumentStore(
        tmp_path / "tasks.db",
        cursor_secret=b"af0005-wake-requeue-secret-32-bytes",
    )
    queue = DocumentStoreTaskQueue(store, idempotency_store=InMemoryIdempotencyStore())
    handle = queue.enqueue(
        TaskRequest(
            tenant_id="tenant-a",
            run_id="run-transport-1",
            task_name="demo.echo",
            payload=b"{}",
            identity=_af0006_carried_identity(),
        ),
    )

    @mark_background_task_without_external_side_effects
    def _handler(**_kwargs) -> ToolExecutionResult[_DummyOutput]:
        if failed_write == "mark_failed_after_raise":
            raise RuntimeError("handler raised")
        if failed_write == "mark_failed":
            return ToolExecutionResult.fail("demo_fail", "logical_handler_failed")
        return ToolExecutionResult.ok(_DummyOutput())

    registry = TaskExecutionRegistry()
    registry.register("demo.echo", _handler)
    task = _register_wake_dispatcher(registry, queue).tasks["intergrax.execute"]
    assert task.acks_late is True
    assert task.reject_on_worker_lost is True
    write = failed_write.removesuffix("_after_raise")
    task.push_request(is_eager=False, id=_AF0006_CELERY_TRANSPORT)
    try:
        with patch.object(queue, write, side_effect=OSError("store unavailable")):
            with pytest.raises(Reject) as rejected:
                task.run(**_af0006_wake_kwargs(handle))
    finally:
        task.pop_request()
    assert rejected.value.requeue is True


def _running_row(tmp_path: Path, *, lease_seconds: int):
    """A row left RUNNING by another worker, as after its death or while it still works."""
    store = SqliteFileDocumentStore(
        tmp_path / "tasks.db",
        cursor_secret=b"arch-freeze-b-wake-running-secret-32",
    )
    queue = DocumentStoreTaskQueue(store, idempotency_store=InMemoryIdempotencyStore())
    handle, calls, registry_cls = _enqueue_demo_echo(queue)
    claimed = queue.claim_task_for_wake(
        handle,
        claim_context=TaskRowClaimContext(owner_id="first-worker", lease_seconds=lease_seconds),
    )
    assert claimed is not None
    return queue, handle, calls, registry_cls


def test_redelivered_wake_for_live_running_row_is_deferred_not_dropped(tmp_path: Path) -> None:
    queue, handle, calls, registry_cls = _running_row(tmp_path, lease_seconds=300)
    task = _register_wake_dispatcher(registry_cls(), queue).tasks["intergrax.execute"]
    task.push_request(is_eager=False, id="redelivered-wake", retries=3)
    try:
        with patch.object(task, "retry", side_effect=Retry()) as retried:
            with pytest.raises(Retry):
                task.run(**_valid_wake_kwargs(handle))
    finally:
        task.pop_request()
    assert 250 < retried.call_args.kwargs["countdown"] <= 301
    assert retried.call_args.kwargs["max_retries"] == 4
    assert calls["n"] == 0
    assert queue.get_status(handle) is TaskStatus.RUNNING


def test_redelivered_wake_without_retry_budget_records_the_interrupted_end(tmp_path: Path) -> None:
    queue, handle, calls, registry_cls = _running_row(tmp_path, lease_seconds=0)
    app = _register_wake_dispatcher(registry_cls(), queue)
    app.tasks["intergrax.execute"].apply(kwargs=_valid_wake_kwargs(handle))
    assert calls["n"] == 0
    assert queue.get_status(handle) is TaskStatus.FAILED


def test_redelivered_wake_recovers_expired_row_within_retry_budget(tmp_path: Path) -> None:
    queue, handle, calls, _ = _running_row(tmp_path, lease_seconds=0)

    class _EffectRegistry:
        def get_handler(self, logical_task_name: str):
            @mark_background_task_external_effects_via_runtime_tool_invoker
            @mark_background_task_declares_external_side_effects
            def handler(**_kwargs) -> ToolExecutionResult[_DummyOutput]:
                calls["n"] += 1
                return ToolExecutionResult.ok(_DummyOutput())

            return handler

    assert queue.recover_interrupted_wake(handle, max_retries=3) is True
    assert queue.get_status(handle) is TaskStatus.PENDING
    app = _register_wake_dispatcher(_EffectRegistry(), queue)
    with pytest.raises(InvocationUncertaintyError):
        app.tasks["intergrax.execute"].apply(kwargs=_valid_wake_kwargs(handle))
    assert calls["n"] == 0
    assert queue.get_status(handle) is TaskStatus.FAILED


class _WorkerDied(BaseException):
    """Ends the handler the way a killed worker does: nothing is recorded."""


def _unkeyed_effect_task(tmp_path: Path, *, dies: bool):
    store = SqliteFileDocumentStore(tmp_path / "tasks.db", cursor_secret=b"arch-freeze-b-wake-unkeyed-secret-32")
    queue = DocumentStoreTaskQueue(store, idempotency_store=InMemoryIdempotencyStore())
    handle = queue.enqueue(
        TaskRequest(tenant_id="tenant-a", run_id="run-1", task_name="demo.echo", payload=b"{}"),
    )
    calls = {"n": 0}

    @mark_background_task_external_effects_via_runtime_tool_invoker
    @mark_background_task_declares_external_side_effects
    def handler(**_kwargs) -> ToolExecutionResult[_DummyOutput]:
        calls["n"] += 1
        if dies:
            raise _WorkerDied
        return ToolExecutionResult.ok(_DummyOutput())

    registry = TaskExecutionRegistry()
    registry.register("demo.echo", handler)
    task = _register_wake_dispatcher(registry, queue).tasks["intergrax.execute"]
    kwargs = {**_valid_wake_kwargs(handle), "payload": b"{}", "idempotency_key": None}
    return queue, handle, calls, task, kwargs


def test_durable_wake_first_run_of_unkeyed_external_effect_succeeds(tmp_path: Path) -> None:
    queue, handle, calls, task, kwargs = _unkeyed_effect_task(tmp_path, dies=False)
    task.apply(kwargs=kwargs)
    assert calls["n"] == 1
    assert queue.get_status(handle) is TaskStatus.SUCCEEDED


def test_durable_wake_never_repeats_unkeyed_external_effect_of_a_dead_worker(tmp_path: Path) -> None:
    queue, handle, calls, task, kwargs = _unkeyed_effect_task(tmp_path, dies=True)
    task.push_request(is_eager=False, id="wake-unkeyed")
    try:
        with pytest.raises(_WorkerDied):
            task.run(**kwargs)
    finally:
        task.pop_request()
    assert queue.get_status(handle) is TaskStatus.RUNNING

    class _AfterTheLeases(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.now(tz) + timedelta(hours=1)

    with patch(
        "intergrax.queueing.providers.document_store.document_store_task_queue.row_claim_is_live",
        return_value=False,
    ):
        assert queue.recover_interrupted_wake(handle, max_retries=3) is True
    with patch("intergrax.runtime.tools.in_memory_idempotency_store.datetime", _AfterTheLeases):
        with pytest.raises(InvocationUncertaintyError):
            task.apply(kwargs=kwargs)
    assert calls["n"] == 1
