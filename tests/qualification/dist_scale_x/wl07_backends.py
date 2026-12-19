# © Artur Czarnecki. All rights reserved.

"""Slice executors for the locked WL-7 mix over the product backends (MB-1..MB-5)."""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Iterable
from pathlib import Path

from intergrax.integrations.contracts.document_store import ConditionalDocumentStore
from intergrax.queueing.contracts.task_queue import TaskRequest, TaskStatus
from intergrax.queueing.providers.document_store import DocumentStoreTaskQueue
from intergrax.queueing.providers.document_store.colocated_worker import DocumentStoreTaskWorker
from intergrax.queueing.worker.registry import (
    TaskExecutionRegistry,
    mark_background_task_without_external_side_effects,
)
from intergrax.runtime.background_execution.admission_wiring import (
    wire_background_execution_admission_dependencies,
)
from intergrax.runtime.observability.document_store_causal_evidence_persistence import (
    wire_causal_evidence_persistence,
)
from intergrax.tools.execution_models import ToolExecutionResult
from pydantic import BaseModel
from tests.qualification.dist_scale_x.evidence_schema import CorrectnessInvariantViolation
from tests.qualification.dist_scale_x.p2_task_load import (
    assert_cross_tenant_queue_fail_closed,
    pending_task_count,
)
from tests.qualification.dist_scale_x.wl07_profile import SliceOutcome


class _Out(BaseModel):
    ok: bool = True


def build_queue_worker(
    store: ConditionalDocumentStore,
    *,
    task_name: str,
    effects: list[str],
) -> DocumentStoreTaskWorker:
    """In-process product worker, for harness gates without PostgreSQL."""
    queue = DocumentStoreTaskQueue(store)
    registry = TaskExecutionRegistry()

    @mark_background_task_without_external_side_effects
    def handler(*, tenant_id, run_id, payload, idempotency_key, execution_identity):  # type: ignore[no-untyped-def]
        effects.append(idempotency_key or run_id)
        return ToolExecutionResult.ok(_Out())

    registry.register(task_name, handler)
    admission = wire_background_execution_admission_dependencies(document_store=store)
    return DocumentStoreTaskWorker(
        queue,
        registry,
        claim_limit=2,
        identity_persistence=admission.identity_persistence,
        attempt_lifecycle=admission.attempt_lifecycle,
        execution_terminal=admission.execution_terminal,
        causal_evidence_persistence=wire_causal_evidence_persistence(document_store=store),
    )


class QueueSlices:
    """WL-1 (completed work) and WL-3 (hot idempotency key) on the DocumentStore queue."""

    def __init__(self, queue: DocumentStoreTaskQueue, *, task_name: str, timeout_s: float = 90.0) -> None:
        self._queue = queue
        self._task_name = task_name
        self._timeout_s = timeout_s
        self._hot_task_ids: dict[str, str] = {}
        self.completed_run_ids: list[str] = []

    def _submit_and_wait(self, tenant_id: str, run_id: str, idempotency_key: str | None):  # type: ignore[no-untyped-def]
        handle = self._queue.enqueue(
            TaskRequest(
                tenant_id=tenant_id,
                run_id=run_id,
                task_name=self._task_name,
                payload=b"wl7" * 85,
                idempotency_key=idempotency_key,
            ),
        )
        deadline = time.monotonic() + self._timeout_s
        while True:
            status = self._queue.get_status(handle)
            if status in (TaskStatus.SUCCEEDED, TaskStatus.FAILED) or time.monotonic() >= deadline:
                return handle, status
            time.sleep(0.02)

    def wl1(self, op_index: int, tenant_id: str) -> SliceOutcome:
        run_id = f"wl7-{op_index}-{uuid.uuid4().hex[:8]}"
        _, status = self._submit_and_wait(tenant_id, run_id, None)
        if status is not TaskStatus.SUCCEEDED:
            return SliceOutcome(ok=False, error=f"task status {status}")
        self.completed_run_ids.append(run_id)
        return SliceOutcome(ok=True)

    def wl3(self, op_index: int, tenant_id: str) -> SliceOutcome:
        handle, status = self._submit_and_wait(tenant_id, f"wl7-hot-{op_index}", f"wl7-hot-{tenant_id}")
        first = self._hot_task_ids.setdefault(tenant_id, handle.task_id)
        violations = () if first == handle.task_id else (CorrectnessInvariantViolation.DUPLICATE_SIDE_EFFECT,)
        ok = status is TaskStatus.SUCCEEDED
        return SliceOutcome(ok=ok, violations=violations, error=None if ok else f"task status {status}")

    def cross_tenant_read_denied(self) -> bool:
        outcome = self.wl1(0, "tenant-a")
        if not outcome.ok:
            return False
        try:
            assert_cross_tenant_queue_fail_closed(
                self._queue,
                owner_tenant="tenant-a",
                victim_tenant="tenant-b",
            )
        except AssertionError:
            return False
        return True

    def queue_depth(self, tenants: Iterable[str]) -> int:
        return sum(pending_task_count(self._queue, tenant) for tenant in tenants)


class HttpSlice:
    """WL-4 through the strict-host invoker over HTTP loopback, with its MSE-deny negative."""

    def __init__(self, work_dir: Path) -> None:
        from tests.qualification.dist_scale_x.p3_strict_http_stack import start_p3_strict_http_stack
        from tests.qualification.dist_scale_x.wl07_profile import TENANTS

        (work_dir / "allow").mkdir(parents=True, exist_ok=True)
        (work_dir / "deny").mkdir(parents=True, exist_ok=True)
        self._allow = start_p3_strict_http_stack(work_dir / "allow", tenant_ids=TENANTS)
        self._deny = start_p3_strict_http_stack(
            work_dir / "deny",
            tenant_ids=TENANTS,
            mse_allow=False,
        )

    def __enter__(self) -> HttpSlice:
        return self

    def __exit__(self, *exc: object) -> None:
        self._allow.close()
        self._deny.close()

    def execute(self, op_index: int, tenant_id: str) -> SliceOutcome:
        from tests.qualification.dist_scale_x.p3_strict_http_stack import invoke_idempotent_post

        ok = invoke_idempotent_post(
            self._allow,
            tenant_id=tenant_id,
            idempotency_key=f"wl7-http-{uuid.uuid4().hex[:16]}",
            body=f'{{"n": {op_index}}}',
        )
        return SliceOutcome(ok=ok, error=None if ok else "http invocation failed")

    def mse_denial_holds(self) -> bool:
        """True only on an explicit governance denial; a plain transport failure proves nothing."""
        from intergrax.runtime.agent_governance.errors import ToolGovernanceDeniedError
        from tests.qualification.dist_scale_x.p3_strict_http_stack import invoke_idempotent_post

        try:
            invoke_idempotent_post(
                self._deny,
                tenant_id="tenant-a",
                idempotency_key=f"wl7-deny-{uuid.uuid4().hex[:16]}",
                body="{}",
            )
        except ToolGovernanceDeniedError:
            return True
        return False


class PersistenceSlice:
    """WL-5 on PostgreSQL; read slots read back a task this run wrote."""

    def __init__(self, *, dsn: str, schema: str) -> None:
        self._dsn = dsn
        self._schema = schema
        self._last_task: dict[str, str] = {}
        self._count = 0
        self._lock = threading.Lock()

    def execute(self, op_index: int, tenant_id: str) -> SliceOutcome:
        from tests.qualification.dist_scale_x.p4_persistence_op import execute_p4_persistence_op

        with self._lock:
            self._count += 1
            count = self._count
        is_read = count % 10 == 0
        result = execute_p4_persistence_op(
            dsn=self._dsn,
            schema=self._schema,
            tenant_id=tenant_id,
            op_index=10 if is_read else 1 + (count % 9),
            payload_pad="s" * 256,
            task_id=self._last_task.get(tenant_id) if is_read else None,
        )
        if result.error:
            return SliceOutcome(ok=False, error=result.error)
        if result.kind == "read_skip":
            return SliceOutcome(ok=True, skipped=True)
        if result.kind == "read_miss":
            return SliceOutcome(
                ok=False,
                violations=(CorrectnessInvariantViolation.LOST_STATE,),
                error="written checkpoint not readable",
            )
        if result.kind == "write":
            self._last_task[tenant_id] = result.task_id
        return SliceOutcome(ok=True)


class BrokerSlice:
    """WL-6 on RabbitMQ through the canonical Celery dispatcher and its retry policy."""

    def __init__(self, app, state_db: Path, *, timeout_s: float = 90.0) -> None:  # type: ignore[no-untyped-def]
        self._app = app
        self._state_db = state_db
        self._timeout_s = timeout_s

    def execute(self, op_index: int, tenant_id: str) -> SliceOutcome:
        import json

        from testing_support.dist_scale_x_p3_wl6_celery_app import (
            P3_CELERY_TASK,
            read_completed_logical_ids,
        )

        logical_id = f"wl7-{op_index}-{uuid.uuid4().hex[:8]}"
        self._app.send_task(
            "intergrax.execute",
            kwargs={
                "logical_task_name": P3_CELERY_TASK,
                "tenant_id": tenant_id,
                "run_id": f"run-{logical_id}",
                "payload": json.dumps({"logical_id": logical_id, "tenant_id": tenant_id}).encode(),
                "idempotency_key": logical_id,
            },
        )
        deadline = time.monotonic() + self._timeout_s
        while time.monotonic() < deadline:
            if logical_id in read_completed_logical_ids(self._state_db):
                return SliceOutcome(ok=True)
            time.sleep(0.05)
        return SliceOutcome(
            ok=False,
            violations=(CorrectnessInvariantViolation.LOST_STATE,),
            error="broker task produced no effect",
        )
