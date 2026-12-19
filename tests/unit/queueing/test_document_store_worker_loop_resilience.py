# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42-P20 QW-1: one failed consumer iteration must not end the worker thread."""

from __future__ import annotations

import logging
import threading
import time
from types import SimpleNamespace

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


# --- ECS-S5-42-P33 V2-QW-2 / R-WORKER-LEASE-LOG-TEST: fenced lease renewal and the overrun log -------------------

_HEARTBEAT_THREAD = "intergrax-document-store-task-lease-heartbeat"


def _heartbeat_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == _HEARTBEAT_THREAD and t.is_alive()]


def _build_leased(*, heartbeat_interval: float, handler_body, poll_interval_seconds: float = 0.05):
    """Worker over a queue with an idempotency store, so every claimed row carries a fenced lease."""
    from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore

    store = ProcessRestartQualificationDocumentStore()
    queue = DocumentStoreTaskQueue(store, idempotency_store=InMemoryIdempotencyStore())
    registry = TaskExecutionRegistry()

    @mark_background_task_without_external_side_effects
    def handler(*, tenant_id, run_id, payload, idempotency_key=None, execution_identity):
        _ = tenant_id, run_id, idempotency_key, execution_identity
        handler_body(payload.decode())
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
        lease_heartbeat_interval_seconds=heartbeat_interval,
    )
    return queue, worker


def _row_claim(queue: DocumentStoreTaskQueue, handle):
    from intergrax.queueing.providers.document_store.task_row_lease import read_claim_from_row

    row = queue._load(handle)
    assert row is not None
    parsed = read_claim_from_row(row)
    assert parsed is not None
    return parsed[0]


def _watch_renewals(queue: DocumentStoreTaskQueue):
    """Wrap renew_row_claim; returns (calls, renewed_ok event, attempted event)."""
    original = queue.renew_row_claim
    calls: list[int] = []
    renewed = threading.Event()
    attempted = threading.Event()

    def watching(*args, **kwargs):
        calls.append(1)
        try:
            result = original(*args, **kwargs)
        except BaseException:
            attempted.set()
            raise
        renewed.set()
        attempted.set()
        return result

    queue.renew_row_claim = watching  # type: ignore[method-assign]
    return calls, renewed, attempted


def test_long_handler_keeps_its_row_through_lease_renewal_and_the_beat_ends_with_the_worker() -> None:
    handles: list = []
    first_lease: list = []
    seen: dict[str, bool] = {}
    holder: dict[str, object] = {}
    started = threading.Event()

    def body(run_id: str) -> None:
        first_lease.append(_row_claim(queue, handles[0]).lease_expires_at)
        started.set()
        seen["renewed"] = holder["renewed"].wait(10)  # type: ignore[union-attr]
        seen["beat_alive_in_handler"] = bool(_heartbeat_threads())

    queue, worker = _build_leased(heartbeat_interval=0.02, handler_body=body)
    _calls, renewed, _attempted = _watch_renewals(queue)
    holder["renewed"] = renewed
    handles.append(_enqueue(queue, "r1"))
    worker.start()
    try:
        assert started.wait(10)
        assert worker.wait_idle(10)
    finally:
        assert worker.stop(timeout_seconds=5)
    assert seen == {"renewed": True, "beat_alive_in_handler": True}
    assert queue.get_status(handles[0]) is TaskStatus.SUCCEEDED
    assert _row_claim(queue, handles[0]).lease_expires_at > first_lease[0]
    assert _heartbeat_threads() == []


def test_handler_finishing_before_the_first_interval_causes_no_renewal_write() -> None:
    queue, worker = _build_leased(heartbeat_interval=30.0, handler_body=lambda run_id: None)
    calls, _renewed, _attempted = _watch_renewals(queue)
    handle = _enqueue(queue, "r1")

    assert worker.drain_once() == 1

    assert calls == []
    assert queue.get_status(handle) is TaskStatus.SUCCEEDED
    assert _heartbeat_threads() == []


def test_raising_handler_stops_the_beat_and_settles_with_the_renewed_claim() -> None:
    holder: dict[str, threading.Event] = {}
    seen: dict[str, bool] = {}

    def body(run_id: str) -> None:
        seen["renewed"] = holder["renewed"].wait(10)
        raise RuntimeError("handler failed")

    queue, worker = _build_leased(heartbeat_interval=0.02, handler_body=body)
    _calls, renewed, _attempted = _watch_renewals(queue)
    holder["renewed"] = renewed
    handle = _enqueue(queue, "r1")

    assert worker.drain_once() == 1

    assert seen == {"renewed": True}
    assert queue.get_status(handle) is TaskStatus.FAILED
    assert _heartbeat_threads() == []
    assert worker.in_flight_count() == 0


def test_lease_overrun_with_a_lost_claim_logs_the_warning_and_the_settlement_stays_fenced(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datetime import UTC, datetime, timedelta

    from intergrax.queueing.providers.document_store import colocated_worker

    holder: dict[str, threading.Event] = {}

    def body(run_id: str) -> None:
        # Another consumer reclaims the row while this handler runs: new owner, next fence.
        queue._cas_update(
            "t1",
            handles[0].task_id,
            lambda row: {**row, "claim_owner_id": "other-consumer", "claim_fence": int(row["claim_fence"]) + 1},
        )
        assert holder["attempted"].wait(10)

    queue, worker = _build_leased(heartbeat_interval=0.02, handler_body=body)
    _calls, _renewed, attempted = _watch_renewals(queue)
    holder["attempted"] = attempted
    handles = [_enqueue(queue, "r1")]
    # The wall clock passes the lease end while the handler runs (injected clock, no sleep).
    monkeypatch.setattr(colocated_worker, "_utc_now", lambda: datetime.now(UTC) + timedelta(seconds=10_000))

    with caplog.at_level(logging.WARNING):
        assert worker.drain_once() == 1

    messages = [r.getMessage() for r in caplog.records]
    assert any("document_store_task_worker_lease_renewal_lost" in m for m in messages)
    assert any("document_store_task_worker_lease_expired_during_handler" in m for m in messages)
    # Settlement was fenced: the reclaimed row is neither succeeded nor failed by the first run.
    assert queue.get_status(handles[0]) is TaskStatus.RUNNING
    assert _row_claim(queue, handles[0]).owner_id == "other-consumer"
    assert _heartbeat_threads() == []
    assert worker.in_flight_count() == 0


def test_renewed_lease_logs_no_overrun_warning(caplog: pytest.LogCaptureFixture) -> None:
    holder: dict[str, threading.Event] = {}

    def body(run_id: str) -> None:
        assert holder["renewed"].wait(10)

    queue, worker = _build_leased(heartbeat_interval=0.02, handler_body=body)
    _calls, renewed, _attempted = _watch_renewals(queue)
    holder["renewed"] = renewed
    handle = _enqueue(queue, "r1")
    with caplog.at_level(logging.WARNING):
        assert worker.drain_once() == 1
    assert queue.get_status(handle) is TaskStatus.SUCCEEDED
    assert not any("lease_expired_during_handler" in r.getMessage() for r in caplog.records)


def _claimed_row(tenant_lease_seconds: int = 300):
    from intergrax.queueing.providers.document_store.document_store_task_queue import TaskRowClaimContext
    from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore

    store = ProcessRestartQualificationDocumentStore()
    queue = DocumentStoreTaskQueue(store, idempotency_store=InMemoryIdempotencyStore())
    handle = _enqueue(queue, "r1")
    claimed = queue.claim_pending(claim_context=TaskRowClaimContext(owner_id="w1", lease_seconds=tenant_lease_seconds))
    assert [h for h, _ in claimed] == [handle]
    return queue, handle, _row_claim(queue, handle)


def _expire_row_lease(queue: DocumentStoreTaskQueue, handle) -> None:
    queue._cas_update(
        "t1",
        handle.task_id,
        lambda row: {**row, "claim_lease_expires_at": "2000-01-01T00:00:00+00:00"},
    )


def test_renew_row_claim_moves_only_the_lease_end() -> None:
    queue, handle, claim = _claimed_row(5)

    renewed = queue.renew_row_claim(handle, presented_claim=claim, lease_seconds=600)

    assert renewed.owner_id == claim.owner_id and renewed.fence == claim.fence
    assert renewed.lease_expires_at > claim.lease_expires_at
    assert _row_claim(queue, handle) == renewed
    assert queue.get_status(handle) is TaskStatus.RUNNING


def test_renew_row_claim_refuses_a_lost_expired_or_settled_claim_and_never_resurrects_it() -> None:
    from intergrax.contracts.lease_claim import LeaseOwnership, StaleClaimError

    queue, handle, claim = _claimed_row()
    wrong_fence = LeaseOwnership(
        owner_id=claim.owner_id, lease_expires_at=claim.lease_expires_at, fence=claim.fence + 1
    )
    before = queue._load(handle)
    with pytest.raises(StaleClaimError):
        queue.renew_row_claim(handle, presented_claim=wrong_fence, lease_seconds=600)
    assert queue._load(handle) == before

    _expire_row_lease(queue, handle)
    expired = _row_claim(queue, handle)
    before = queue._load(handle)
    with pytest.raises(StaleClaimError):
        queue.renew_row_claim(handle, presented_claim=expired, lease_seconds=600)
    assert queue._load(handle) == before

    # A settled row stays settled: renewing its old claim fails and changes nothing.
    queue2, handle2, claim2 = _claimed_row()
    queue2.mark_succeeded(handle2, presented_claim=claim2)
    before = queue2._load(handle2)
    with pytest.raises(StaleClaimError):
        queue2.renew_row_claim(handle2, presented_claim=claim2, lease_seconds=600)
    assert queue2._load(handle2) == before
    assert queue2.get_status(handle2) is TaskStatus.SUCCEEDED


def test_a_dead_workers_row_is_still_reclaimed_after_its_last_renewed_lease_expires() -> None:
    queue, handle, claim = _claimed_row()
    queue.renew_row_claim(handle, presented_claim=claim, lease_seconds=600)

    # The worker died after its last renewal: while the lease is live the row is left alone ...
    assert queue.recover_interrupted_wake(handle) is False
    assert queue.get_status(handle) is TaskStatus.RUNNING
    # ... and once the lease ends it is reclaimed (no beat is running to extend it).
    _expire_row_lease(queue, handle)
    assert [h for h, _ in queue.recover_interrupted_running()] == [handle]
    assert queue.get_status(handle) is TaskStatus.FAILED


# --- ECS-S5-42-P33 correction: heartbeat stop without a lock, settlement guard before reentry ---------------


def test_heartbeat_stop_returns_within_bounds_when_a_renewal_hangs_and_logs_the_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from datetime import UTC, datetime, timedelta

    from intergrax.contracts.lease_claim import LeaseOwnership
    from intergrax.queueing.providers.document_store.colocated_worker import _LeaseHeartbeat

    entered = threading.Event()
    release = threading.Event()
    initial = LeaseOwnership(owner_id="w", lease_expires_at=datetime.now(UTC) + timedelta(seconds=300), fence=1)

    def hanging_renewal(handle, *, presented_claim, lease_seconds):
        entered.set()
        release.wait(30)
        return presented_claim

    queue = SimpleNamespace(renew_row_claim=hanging_renewal)
    beat = _LeaseHeartbeat(
        queue,  # type: ignore[arg-type]
        SimpleNamespace(task_id="task-hang"),  # type: ignore[arg-type]
        initial,
        lease_seconds=300,
        interval_seconds=0.01,
        join_seconds=0.2,
    )
    beat.start()
    try:
        assert entered.wait(10)
        with caplog.at_level(logging.WARNING):
            started = time.monotonic()
            presented = beat.stop()
            elapsed = time.monotonic() - started
        assert elapsed < 5
        assert presented is initial
        assert any(
            "document_store_task_worker_lease_heartbeat_join_timeout" in r.getMessage()
            and "task-hang" in r.getMessage()
            for r in caplog.records
        )
    finally:
        release.set()
        beat._thread.join(10)
    assert not beat._thread.is_alive()


def _store_bootstrap_identity(worker, handle):
    from intergrax.contracts.execution_identity import mint_attempt_id, mint_execution_id, mint_run_id, mint_task_id
    from intergrax.runtime.background_execution.transport_ref import BackgroundTransportExecutionRef
    from intergrax.runtime.execution.identity_authority import BackgroundTransportIdentity

    worker._identity_persistence.store_if_absent(
        BackgroundTransportExecutionRef(tenant_id="t1", provider=handle.provider, transport_task_id=handle.task_id),
        BackgroundTransportIdentity(
            task_id=mint_task_id(),
            run_id=mint_run_id(),
            attempt_id=mint_attempt_id(),
            execution_id=mint_execution_id(),
        ),
    )


def _refuse_before_reentry(queue) -> None:
    from intergrax.queueing.providers.document_store.document_store_task_queue import TaskDeliveryMismatchError

    def refuse(*args, **kwargs):
        raise TaskDeliveryMismatchError("claimed durable request does not match authoritative row fields")

    queue.assert_authoritative_claimed_request = refuse  # type: ignore[method-assign]


def test_refusal_before_reentry_does_not_settle_failed_when_a_terminal_is_recorded(
    caplog: pytest.LogCaptureFixture,
) -> None:
    queue, worker, executed, _ = _build()
    handle = _enqueue(queue, "r1")
    _store_bootstrap_identity(worker, handle)
    _refuse_before_reentry(queue)
    lookups: list[str] = []

    def recorded(*, tenant_id, task_id):
        lookups.append(task_id)
        return object()

    worker._execution_terminal = SimpleNamespace(get_terminal_record=recorded)  # type: ignore[assignment]

    with caplog.at_level(logging.WARNING):
        assert worker.drain_once() == 1

    assert lookups
    assert executed == []
    assert queue.get_status(handle) is TaskStatus.RUNNING
    assert any(
        "document_store_task_worker_delivery_mismatch_not_settled" in r.getMessage()
        and handle.task_id in r.getMessage()
        for r in caplog.records
    )


def test_refusal_before_reentry_does_not_settle_failed_when_the_terminal_is_unreadable() -> None:
    queue, worker, executed, _ = _build()
    handle = _enqueue(queue, "r1")
    _store_bootstrap_identity(worker, handle)
    _refuse_before_reentry(queue)

    def unreadable(*, tenant_id, task_id):
        raise RuntimeError("terminal authority unavailable")

    worker._execution_terminal = SimpleNamespace(get_terminal_record=unreadable)  # type: ignore[assignment]

    assert worker.drain_once() == 1

    assert executed == []
    assert queue.get_status(handle) is TaskStatus.RUNNING


def test_refusal_before_reentry_settles_failed_when_no_terminal_is_recorded() -> None:
    queue, worker, executed, _ = _build()
    handle = _enqueue(queue, "r1")
    _store_bootstrap_identity(worker, handle)
    _refuse_before_reentry(queue)

    assert worker.drain_once() == 1

    assert executed == []
    assert queue.get_status(handle) is TaskStatus.FAILED
