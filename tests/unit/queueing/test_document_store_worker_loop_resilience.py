# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42-P20 QW-1: one failed consumer iteration must not end the worker thread."""

from __future__ import annotations

import logging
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


def _build(*, poll_interval_seconds: float = 0.05, fail_names: frozenset[str] = frozenset()):
    store = ProcessRestartQualificationDocumentStore()
    queue = DocumentStoreTaskQueue(store)
    registry = TaskExecutionRegistry()
    executed: list[str] = []
    done: dict[str, threading.Event] = {}

    @mark_background_task_without_external_side_effects
    def handler(*, tenant_id, run_id, payload, idempotency_key=None, execution_identity):
        _ = tenant_id, run_id, idempotency_key, execution_identity
        key = payload.decode() if isinstance(payload, bytes) else str(payload)
        executed.append(key)
        done.setdefault(key, threading.Event()).set()
        if key in fail_names:
            raise RuntimeError("handler failed")
        return ToolExecutionResult.ok(_Out())

    registry.register("demo.loop", handler)
    admission = wire_background_execution_admission_dependencies(document_store=store)
    worker = DocumentStoreTaskWorker(
        queue,
        registry,
        identity_persistence=admission.identity_persistence,
        attempt_lifecycle=admission.attempt_lifecycle,
        execution_terminal=admission.execution_terminal,
        causal_evidence_persistence=wire_causal_evidence_persistence(document_store=store),
        poll_interval_seconds=poll_interval_seconds,
        claim_limit=1,
    )
    return queue, worker, executed, done


def _enqueue(queue: DocumentStoreTaskQueue, run_id: str):
    return queue.enqueue(TaskRequest(tenant_id="t1", run_id=run_id, task_name="demo.loop", payload=run_id.encode()))


def _event(done: dict[str, threading.Event], run_id: str) -> threading.Event:
    return done.setdefault(run_id, threading.Event())


def test_claim_pending_raising_once_does_not_end_the_consumer(caplog: pytest.LogCaptureFixture) -> None:
    queue, worker, executed, done = _build()
    handle = _enqueue(queue, "r1")
    original = queue.claim_pending
    calls: list[int] = []

    def flaky_claim(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("transient claim failure")
        return original(*args, **kwargs)

    queue.claim_pending = flaky_claim  # type: ignore[method-assign]
    with caplog.at_level(logging.ERROR):
        worker.start()
        try:
            assert _event(done, "r1").wait(10)
            assert worker.wait_idle(10)
            assert worker._thread is not None and worker._thread.is_alive()
        finally:
            assert worker.stop(timeout_seconds=5)
    assert executed == ["r1"]
    assert queue.get_status(handle) is TaskStatus.SUCCEEDED
    assert worker.in_flight_count() == 0
    assert any("document_store_task_worker_iteration_failed" in r.getMessage() and r.exc_info for r in caplog.records)


def test_settlement_raising_once_keeps_the_thread_and_leaves_the_row_recoverable() -> None:
    queue, worker, executed, done = _build(fail_names=frozenset({"r1"}))
    first = _enqueue(queue, "r1")
    second = _enqueue(queue, "r2")
    settle_called = threading.Event()
    original_mark_failed = queue.mark_failed
    seen: list[str] = []

    def failing_settlement(handle, *args, **kwargs):
        if handle == first and not seen:
            seen.append("raised")
            settle_called.set()
            raise RuntimeError("settlement store unavailable")
        return original_mark_failed(handle, *args, **kwargs)

    queue.mark_failed = failing_settlement  # type: ignore[method-assign]
    worker.start()
    try:
        assert settle_called.wait(10)
        assert _event(done, "r2").wait(10)
        assert worker.wait_idle(10)
        assert worker._thread is not None and worker._thread.is_alive()
    finally:
        assert worker.stop(timeout_seconds=5)
    # The row whose settlement failed is still held under its lease: not succeeded, not run again.
    assert queue.get_status(first) is TaskStatus.RUNNING
    assert executed.count("r1") == 1
    assert queue.get_status(second) is TaskStatus.SUCCEEDED
    assert worker.in_flight_count() == 0


def test_permanent_claim_error_backs_off_and_stop_is_prompt() -> None:
    queue, worker, _executed, _done = _build(poll_interval_seconds=30.0)
    first_call = threading.Event()
    extra_call = threading.Event()
    calls: list[int] = []

    def broken_claim(*args, **kwargs):
        calls.append(1)
        (first_call if len(calls) == 1 else extra_call).set()
        raise RuntimeError("permanent claim failure")

    queue.claim_pending = broken_claim  # type: ignore[method-assign]
    worker.start()
    assert first_call.wait(10)
    # No hot loop: a second claim within the window would mean the backoff is missing.
    assert not extra_call.wait(0.5)
    assert worker._thread is not None and worker._thread.is_alive()
    # The consumer is backing off for 30 s; stop must interrupt that wait instead of riding it out.
    assert worker.stop(timeout_seconds=5) is True
    assert len(calls) == 1
    assert worker.in_flight_count() == 0


def test_in_flight_returns_to_zero_after_each_failed_iteration() -> None:
    queue, worker, _executed, _done = _build()
    handled = threading.Event()
    calls: list[int] = []

    def broken_claim(*args, **kwargs):
        calls.append(1)
        if len(calls) >= 2:
            handled.set()
        raise RuntimeError("claim failure")

    queue.claim_pending = broken_claim  # type: ignore[method-assign]
    worker.start()
    try:
        assert handled.wait(10)
        assert worker.wait_idle(10)
    finally:
        assert worker.stop(timeout_seconds=5)
    assert worker.in_flight_count() == 0


def test_delivery_mismatch_settles_the_row_failed_and_runs_no_handler() -> None:
    from intergrax.queueing.providers.document_store.document_store_task_queue import TaskDeliveryMismatchError

    queue, worker, executed, _ = _build()
    handle = _enqueue(queue, "r1")

    def refuse(*args, **kwargs):
        raise TaskDeliveryMismatchError("claimed durable request does not match authoritative row fields")

    queue.assert_authoritative_claimed_request = refuse  # type: ignore[method-assign]

    assert worker.drain_once() == 1

    assert executed == []
    assert queue.get_status(handle) is TaskStatus.FAILED
    assert worker.in_flight_count() == 0


def test_delivery_mismatch_with_a_lost_claim_leaves_the_row_to_its_owner() -> None:
    from intergrax.contracts.lease_claim import StaleClaimError
    from intergrax.queueing.providers.document_store.document_store_task_queue import TaskDeliveryMismatchError

    queue, worker, executed, _ = _build()
    handle = _enqueue(queue, "r1")

    def refuse(*args, **kwargs):
        raise TaskDeliveryMismatchError("mismatch")

    def stale(*args, **kwargs):
        raise StaleClaimError("claim lost")

    queue.assert_authoritative_claimed_request = refuse  # type: ignore[method-assign]
    queue.mark_failed = stale  # type: ignore[method-assign]

    assert worker.drain_once() == 1
    assert executed == []
    assert queue.get_status(handle) is TaskStatus.RUNNING


def test_lease_expiry_during_handler_is_detected() -> None:
    from datetime import UTC, datetime, timedelta

    from intergrax.queueing.providers.document_store.colocated_worker import lease_expired_during_handler

    now = datetime(2026, 12, 13, 10, 0, tzinfo=UTC)
    assert lease_expired_during_handler(now - timedelta(seconds=1), now=now) is True
    assert lease_expired_during_handler(now + timedelta(seconds=1), now=now) is False
