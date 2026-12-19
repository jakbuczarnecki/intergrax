# © Artur Czarnecki. All rights reserved.

"""ECS-X-PRODV-R1 LKW-3: a running claimed row counts once in the worker's in-flight (active-work) count."""

from __future__ import annotations

import threading

import pytest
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
from testing_support.uca6c_process_restart_durable_document_store import (
    ProcessRestartQualificationDocumentStore,
)

pytestmark = [pytest.mark.unit]


class _Out(BaseModel):
    ok: bool = True


def _build(claim_limit: int = 4):
    store = ProcessRestartQualificationDocumentStore()
    queue = DocumentStoreTaskQueue(store)
    registry = TaskExecutionRegistry()
    entered = threading.Event()
    release = threading.Event()
    seen_counts: list[int] = []
    holder: dict[str, DocumentStoreTaskWorker] = {}

    @mark_background_task_without_external_side_effects
    def handler(*, tenant_id, run_id, payload, idempotency_key=None, execution_identity):
        _ = tenant_id, run_id, payload, idempotency_key, execution_identity
        seen_counts.append(holder["worker"].in_flight_count())
        entered.set()
        release.wait(10)
        return ToolExecutionResult.ok(_Out())

    registry.register("demo.count", handler)
    admission = wire_background_execution_admission_dependencies(document_store=store)
    worker = DocumentStoreTaskWorker(
        queue,
        registry,
        identity_persistence=admission.identity_persistence,
        attempt_lifecycle=admission.attempt_lifecycle,
        execution_terminal=admission.execution_terminal,
        causal_evidence_persistence=wire_causal_evidence_persistence(document_store=store),
        poll_interval_seconds=0.05,
        claim_limit=claim_limit,
    )
    holder["worker"] = worker
    return queue, worker, entered, release, seen_counts


def _enqueue(queue: DocumentStoreTaskQueue, run_id: str):
    return queue.enqueue(TaskRequest(tenant_id="t1", run_id=run_id, task_name="demo.count", payload=b"{}"))


def test_one_running_row_counts_once_in_the_consumer_loop() -> None:
    queue, worker, entered, release, seen = _build(claim_limit=1)
    handle = _enqueue(queue, "r1")
    worker.start()
    try:
        assert entered.wait(5)
        assert worker.in_flight_count() == 1
        assert seen == [1]
        release.set()
        assert worker.wait_idle(5)
        assert worker.in_flight_count() == 0
        assert queue.get_status(handle) is TaskStatus.SUCCEEDED
    finally:
        release.set()
        worker.stop(timeout_seconds=5)


def test_a_claimed_batch_counts_each_unsettled_row_once() -> None:
    queue, worker, entered, release, seen = _build(claim_limit=2)
    _enqueue(queue, "r1")
    _enqueue(queue, "r2")
    worker.start()
    try:
        assert entered.wait(5)
        assert worker.in_flight_count() == 2
        release.set()
        assert worker.wait_idle(5)
        assert worker.in_flight_count() == 0
    finally:
        release.set()
        worker.stop(timeout_seconds=5)


def test_the_claim_in_progress_still_counts_until_the_claim_returns() -> None:
    queue, worker, _entered, _release, _seen = _build()
    inside_claim: list[int] = []
    original = queue.claim_pending

    def spying_claim(*args, **kwargs):
        inside_claim.append(worker.in_flight_count())
        return original(*args, **kwargs)

    queue.claim_pending = spying_claim  # type: ignore[method-assign]
    worker.start()
    try:
        threading.Event().wait(0.3)
    finally:
        worker.stop(timeout_seconds=5)
    assert inside_claim
    assert set(inside_claim) == {1}
    assert worker.in_flight_count() == 0


def test_a_failing_claim_releases_the_claim_slot() -> None:
    queue, worker, _entered, _release, _seen = _build()

    def broken_claim(*args, **kwargs):
        raise RuntimeError("claim failed")

    queue.claim_pending = broken_claim  # type: ignore[method-assign]
    with pytest.raises(RuntimeError):
        worker._drain_if_open(threading.Event())
    assert worker.in_flight_count() == 0
