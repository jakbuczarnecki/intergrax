# © Artur Czarnecki. All rights reserved.

"""AFS-W3-23-P9: queued work survives a crash between the two writes of a queue transition.

Each test uses a store double that fails at one named write, then reopens a queue over the same
rows (a restart) and asserts that the task is still reachable and runs exactly once.
"""

from __future__ import annotations

import pytest
from celery import Celery
from celery.exceptions import Retry
from intergrax.integrations.contracts.document_store import DocumentRecord
from intergrax.queueing.contracts.task_queue import TaskHandle, TaskRequest, TaskStatus
from intergrax.queueing.providers.document_store import DocumentStoreTaskQueue
from intergrax.queueing.providers.document_store import (
    document_store_task_queue as dstq,
)
from intergrax.queueing.providers.document_store.document_store_task_queue import TaskRowClaimContext
from intergrax.queueing.providers.document_store.durable_wake_task_queue import DurableWakeTaskQueue
from intergrax.queueing.worker.dispatcher import register_dispatcher_task
from intergrax.queueing.worker.execution import RetryableHandlerError
from intergrax.queueing.worker.registry import (
    TaskExecutionRegistry,
    mark_background_task_without_external_side_effects,
)
from intergrax.queueing.worker.retry_policy import RetryPolicy
from intergrax.runtime.background_execution.admission_wiring import (
    wire_background_execution_admission_dependencies,
)
from intergrax.runtime.background_execution.identity_persistence import (
    wire_background_execution_identity_persistence,
)
from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore
from intergrax.tools.execution_models import ToolExecutionResult
from pydantic import BaseModel
from testing_support.uca6c_process_restart_durable_document_store import (
    ProcessRestartQualificationDocumentStore,
)
from tests.unit.queueing.worker.dispatcher_test_kv import (
    DispatcherTestKVStore,
    dispatcher_test_causal_persistence,
)

pytestmark = [pytest.mark.unit]

_PENDING = dstq._PENDING_INDEX_PARTITION
_RUNNING = dstq._RUNNING_INDEX_PARTITION
_TENANT = "t1"


class _Crash(RuntimeError):
    """Simulated process death at one write."""


class _CrashingStore(ProcessRestartQualificationDocumentStore):
    """Fails the n-th matching ``put`` / ``delete`` of one partition once, then behaves normally."""

    def __init__(self) -> None:
        super().__init__()
        self._armed: tuple[str, str, int] | None = None
        self.crashed = False

    def crash_on(self, op: str, partition: str, *, occurrence: int = 1) -> None:
        self._armed = (op, partition, occurrence)
        self.crashed = False

    def _maybe_crash(self, op: str, partition: str) -> None:
        if self._armed is None:
            return
        armed_op, armed_partition, remaining = self._armed
        if armed_op != op or armed_partition != partition:
            return
        if remaining > 1:
            self._armed = (armed_op, armed_partition, remaining - 1)
            return
        self._armed = None
        self.crashed = True
        raise _Crash(f"{op} {partition}")

    def put(self, record: DocumentRecord) -> None:  # type: ignore[override]
        self._maybe_crash("put", record.partition_key)
        super().put(record)

    def delete(self, partition_key: str, row_key: str):  # type: ignore[override]
        self._maybe_crash("delete", partition_key)
        return super().delete(partition_key, row_key)


def _request(*, key: str | None = None, run_id: str = "r1") -> TaskRequest:
    return TaskRequest(tenant_id=_TENANT, run_id=run_id, task_name="demo.task", payload=b"{}", idempotency_key=key)


def _task_ids(store: _CrashingStore) -> list[str]:
    rows = store.query(dstq._partition(_TENANT), limit=100).documents
    return [str(d.row_key) for d in rows if not str(d.row_key).startswith(dstq._IDEMPOTENCY_PREFIX)]


def _index_keys(store: _CrashingStore, partition: str) -> set[str]:
    return {str(d.row_key) for d in store.query(partition, limit=100).documents}


def _retry_policy(max_retries: int = 3) -> RetryPolicy:
    return RetryPolicy(
        max_retries=max_retries,
        initial_backoff_seconds=0.0,
        backoff_multiplier=1.0,
        max_backoff_seconds=None,
        jitter=False,
        retry_on_lock_conflict=True,
        retry_on_handler_exception=True,
    )


# --- claim 1: enqueue ---------------------------------------------------------------------------


@pytest.mark.parametrize("crash_write", ["row", "index"])
def test_enqueue_crash_between_row_and_index_leaves_no_unpolled_pending_row(crash_write: str) -> None:
    store = _CrashingStore()
    queue = DocumentStoreTaskQueue(store)
    if crash_write == "index":
        store.crash_on("put", _PENDING)
    else:
        store.crash_on("put", dstq._partition(_TENANT))
    with pytest.raises(_Crash):
        queue.enqueue(_request())

    restarted = DocumentStoreTaskQueue(store)
    claimed = restarted.claim_pending(limit=10)
    # Every task row the crash left behind is polled; nothing PENDING stays unreachable.
    assert len(claimed) == len(_task_ids(store))
    assert len(claimed) <= 1
    assert restarted.claim_pending(limit=10) == []


def test_idempotent_reenqueue_after_enqueue_crash_heals_missing_pending_index() -> None:
    store = _CrashingStore()
    queue = DocumentStoreTaskQueue(store)
    first = queue.enqueue(_request(key="k1"))
    # State left by a crash after the row and the reservation were written but before the index row.
    store.delete(_PENDING, dstq._index_row(_TENANT, first.task_id))
    assert DocumentStoreTaskQueue(store).claim_pending(limit=10) == []

    restarted = DocumentStoreTaskQueue(store)
    again = restarted.enqueue(_request(key="k1"))
    assert again.task_id == first.task_id
    claimed = restarted.claim_pending(limit=10)
    assert [h.task_id for h, _ in claimed] == [first.task_id]
    assert restarted.claim_pending(limit=10) == []


# --- claim 1: claim -----------------------------------------------------------------------------


@pytest.mark.parametrize("claim_context", [None, TaskRowClaimContext(owner_id="w1", lease_seconds=300)])
def test_claim_crash_after_status_change_keeps_task_recoverable_and_runs_once(
    claim_context: TaskRowClaimContext | None,
) -> None:
    store = _CrashingStore()
    queue = DocumentStoreTaskQueue(store)
    handle = queue.enqueue(_request())
    store.crash_on("put", _RUNNING)
    with pytest.raises(_Crash):
        queue.claim_pending(limit=1, claim_context=claim_context)

    restarted = DocumentStoreTaskQueue(store)
    executed: list[str] = []
    status = restarted.get_status(handle)
    if status is TaskStatus.RUNNING:
        # The row was moved to RUNNING: recovery must find it through the running index.
        if claim_context is not None:
            # A live lease keeps the row for its owner; it must still be indexed for a later recovery.
            assert dstq._index_row(_TENANT, handle.task_id) in _index_keys(store, _RUNNING)
            return
        executed.extend(h.task_id for h, _ in restarted.recover_interrupted_running(max_retries=3))
        assert executed == [handle.task_id]
        executed = [h.task_id for h, _ in restarted.claim_pending(limit=10)]
    else:
        assert status is TaskStatus.PENDING
        executed = [h.task_id for h, _ in restarted.claim_pending(limit=10)]
    assert executed == [handle.task_id]
    assert restarted.claim_pending(limit=10) == []


def test_claim_for_wake_crash_after_status_change_keeps_task_recoverable() -> None:
    store = _CrashingStore()
    queue = DocumentStoreTaskQueue(store)
    handle = queue.enqueue(_request())
    store.crash_on("put", _RUNNING)
    ctx = TaskRowClaimContext(owner_id="w1", lease_seconds=300)
    with pytest.raises(_Crash):
        queue.claim_task_for_wake(handle, claim_context=ctx)

    restarted = DocumentStoreTaskQueue(store)
    if restarted.get_status(handle) is TaskStatus.RUNNING:
        # Reachable through the running index so a restart recovery sees the row.
        assert dstq._index_row(_TENANT, handle.task_id) in _index_keys(store, _RUNNING)
    else:
        second = restarted.claim_task_for_wake(handle, claim_context=ctx)
        assert second is not None
        assert restarted.claim_task_for_wake(handle, claim_context=ctx) is None


# --- claim 1: settle ----------------------------------------------------------------------------


def test_retry_settle_crash_before_pending_index_is_rebuilt_by_recovery_and_runs_once() -> None:
    store = _CrashingStore()
    queue = DocumentStoreTaskQueue(store)
    handle = queue.enqueue(_request())
    assert len(queue.claim_pending(limit=1)) == 1
    store.crash_on("put", _PENDING)
    with pytest.raises(_Crash):
        queue.retry_or_dead_letter(handle, error_message="boom", retry_policy=_retry_policy())

    restarted = DocumentStoreTaskQueue(store)
    assert restarted.get_status(handle) is TaskStatus.PENDING
    restarted.recover_interrupted_running(max_retries=3)
    claimed = restarted.claim_pending(limit=10)
    assert [h.task_id for h, _ in claimed] == [handle.task_id]
    assert restarted.claim_pending(limit=10) == []


def test_retry_settle_crash_before_running_index_delete_runs_once() -> None:
    store = _CrashingStore()
    queue = DocumentStoreTaskQueue(store)
    handle = queue.enqueue(_request())
    assert len(queue.claim_pending(limit=1)) == 1
    store.crash_on("delete", _RUNNING)
    with pytest.raises(_Crash):
        queue.retry_or_dead_letter(handle, error_message="boom", retry_policy=_retry_policy())

    restarted = DocumentStoreTaskQueue(store)
    restarted.recover_interrupted_running(max_retries=3)
    claimed = restarted.claim_pending(limit=10)
    assert [h.task_id for h, _ in claimed] == [handle.task_id]
    assert restarted.claim_pending(limit=10) == []
    assert restarted.get_status(handle) is TaskStatus.RUNNING


# --- claim 4: live lease ------------------------------------------------------------------------


def test_recovery_keeps_running_index_of_a_row_whose_lease_is_live(monkeypatch: pytest.MonkeyPatch) -> None:
    store = _CrashingStore()
    queue = DocumentStoreTaskQueue(store)
    handle = queue.enqueue(_request())
    ctx = TaskRowClaimContext(owner_id="w1", lease_seconds=300)
    assert len(queue.claim_pending(limit=1, claim_context=ctx)) == 1

    assert queue.recover_interrupted_running() == []
    assert queue.get_status(handle) is TaskStatus.RUNNING
    assert dstq._index_row(_TENANT, handle.task_id) in _index_keys(store, _RUNNING)

    # Once the lease has ended, the same row is recovered (and only once).
    monkeypatch.setattr(dstq, "row_claim_is_live", lambda row: False)
    recovered = queue.recover_interrupted_running()
    assert [h.task_id for h, _ in recovered] == [handle.task_id]
    assert queue.recover_interrupted_running() == []


# --- claim 5: retryable error on the durable wake path --------------------------------------------


class _Out(BaseModel):
    ok: bool = True


def _wake_app(queue: DocumentStoreTaskQueue, registry: TaskExecutionRegistry, policy: RetryPolicy) -> Celery:
    app = Celery("afs-w3-23-p9-wake")
    app.conf.task_always_eager = True
    app.conf.task_eager_propagates = True
    kv_store = DispatcherTestKVStore()
    admission = wire_background_execution_admission_dependencies(kv_store=kv_store)
    register_dispatcher_task(
        app=app,
        registry=registry,
        idempotency_store=queue._idempotency_store,
        retry_policy=policy,
        identity_persistence=wire_background_execution_identity_persistence(kv_store=kv_store),
        causal_evidence_persistence=dispatcher_test_causal_persistence(),
        attempt_lifecycle=admission.attempt_lifecycle,
        execution_terminal=admission.execution_terminal,
        document_store_task_queue=queue,
    )
    return app


def _wake_kwargs(handle: TaskHandle) -> dict:
    return {
        "logical_task_name": "demo.task",
        "tenant_id": _TENANT,
        "run_id": "r1",
        "payload": b"{}",
        "idempotency_key": "wake-idem",
        "document_task_id": handle.task_id,
    }


def _deliver_wakes(app: Celery, queue: DocumentStoreTaskQueue, handle: TaskHandle) -> None:
    """Deliver the wake, then every redelivery the broker would make, until the row is terminal."""
    for _ in range(8):
        try:
            app.tasks["intergrax.execute"].apply(kwargs=_wake_kwargs(handle))
        except (Retry, RetryableHandlerError):
            pass
        if queue.get_status(handle) in (TaskStatus.SUCCEEDED, TaskStatus.FAILED, TaskStatus.DEAD_LETTERED):
            return


def _retry_registry(fail_times: int, calls: dict) -> TaskExecutionRegistry:
    class _Registry(TaskExecutionRegistry):
        def get_handler(self, logical_task_name: str):
            @mark_background_task_without_external_side_effects
            def handler(**_kwargs) -> ToolExecutionResult[_Out]:
                calls["n"] += 1
                if calls["n"] <= fail_times:
                    raise RetryableHandlerError("transient")
                return ToolExecutionResult.ok(_Out())

            return handler

    return _Registry()


def test_durable_wake_retryable_error_keeps_row_retryable_and_redelivered_wake_runs_it() -> None:
    queue = DocumentStoreTaskQueue(_CrashingStore(), idempotency_store=InMemoryIdempotencyStore())
    handle = queue.enqueue(_request(key="wake-idem"))
    calls = {"n": 0}
    app = _wake_app(queue, _retry_registry(1, calls), _retry_policy())

    _deliver_wakes(app, queue, handle)

    # The first delivery failed retryably; the redelivered wake ran the retry once and succeeded.
    assert calls["n"] == 2
    assert queue.get_status(handle) is TaskStatus.SUCCEEDED


def test_durable_wake_retryable_error_spends_budget_then_dead_letters_without_extra_runs() -> None:
    queue = DocumentStoreTaskQueue(_CrashingStore(), idempotency_store=InMemoryIdempotencyStore())
    handle = queue.enqueue(_request(key="wake-idem"))
    calls = {"n": 0}
    app = _wake_app(queue, _retry_registry(99, calls), _retry_policy(max_retries=2))

    _deliver_wakes(app, queue, handle)

    assert calls["n"] == 3  # first run plus max_retries redeliveries, never more
    assert queue.get_status(handle) is TaskStatus.DEAD_LETTERED


# --- claim 2: lost wake ---------------------------------------------------------------------------


def _failing_publish(handle: TaskHandle, request: TaskRequest) -> None:
    raise ConnectionError("broker down")


def test_failed_wake_publish_is_republished_from_the_pending_row_and_runs_once() -> None:
    durable = DocumentStoreTaskQueue(_CrashingStore())
    lost = DurableWakeTaskQueue(durable_queue=durable, publish_wake=_failing_publish)
    handle = lost.enqueue(_request())
    assert durable.get_status(handle) is TaskStatus.PENDING  # the row stays durable

    delivered: list[TaskHandle] = []
    claims: list[object] = []

    def _publish(h: TaskHandle, request: TaskRequest) -> None:
        delivered.append(h)
        context = TaskRowClaimContext(owner_id="w", lease_seconds=300)
        claims.append(durable.claim_task_for_wake(h, claim_context=context))

    sweeper = DurableWakeTaskQueue(durable_queue=durable, publish_wake=_publish)
    assert sweeper.republish_pending_wakes(min_age_seconds=0.0) == 1
    assert [h.task_id for h in delivered] == [handle.task_id]
    # The wake claims the row; a second sweep (and a duplicate wake) neither republish nor claim again.
    assert claims[0] is not None
    assert sweeper.republish_pending_wakes(min_age_seconds=0.0) == 0
    assert durable.claim_task_for_wake(handle, claim_context=TaskRowClaimContext(owner_id="w2")) is None


def test_republish_skips_fresh_rows_and_survives_a_failing_publisher() -> None:
    durable = DocumentStoreTaskQueue(_CrashingStore())
    queue = DurableWakeTaskQueue(durable_queue=durable, publish_wake=_failing_publish)
    handle = queue.enqueue(_request())
    assert queue.republish_pending_wakes(min_age_seconds=3600.0) == 0  # one interval has not passed yet
    assert queue.republish_pending_wakes(min_age_seconds=0.0) == 0  # publish fails: logged, no raise
    assert durable.get_status(handle) is TaskStatus.PENDING


def test_pending_wake_republish_is_scheduled_on_the_worker_beat() -> None:
    from intergrax.runtime.task.worker_bootstrap import (
        PENDING_WAKE_REPUBLISH_TRIGGER_NAME,
        schedule_pending_wake_republish,
    )

    app = Celery("afs-w3-23-p9-beat")
    published: list[TaskHandle] = []
    durable = DocumentStoreTaskQueue(_CrashingStore())
    queue = DurableWakeTaskQueue(durable_queue=durable, publish_wake=lambda h, r: published.append(h))
    handle = durable.enqueue(_request())
    schedule_pending_wake_republish(app, queue, interval_seconds=0.001)
    assert app.conf.beat_schedule[PENDING_WAKE_REPUBLISH_TRIGGER_NAME]["task"] == PENDING_WAKE_REPUBLISH_TRIGGER_NAME
    import time

    time.sleep(0.01)
    app.tasks[PENDING_WAKE_REPUBLISH_TRIGGER_NAME]()
    assert [h.task_id for h in published] == [handle.task_id]
