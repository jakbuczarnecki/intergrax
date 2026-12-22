# © Artur Czarnecki. All rights reserved.

"""AFS-W7-05: a refused row claim must not delete the ledger entry of a peer with the same owner id.

Owner ids repeat (a redelivered Celery message keeps its request id, colocated workers use their pid)
and the ledger re-grants a live claim to an equal owner. Claimers are interleaved with events hooked
on the row compare-and-set; lease expiry is a controllable clock.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from celery import Celery
from intergrax.contracts.idempotency_store import InvocationStatus, InvocationUncertaintyError
from intergrax.queueing.contracts.task_queue import TaskHandle, TaskRequest, TaskStatus
from intergrax.queueing.providers.document_store import document_store_task_queue as queue_module
from intergrax.queueing.providers.document_store import task_row_lease as row_lease_module
from intergrax.queueing.providers.document_store.colocated_worker import DocumentStoreTaskWorker
from intergrax.queueing.providers.document_store.document_store_task_queue import (
    DocumentStoreTaskQueue,
    TaskRowClaimContext,
)
from intergrax.queueing.providers.document_store.task_row_lease import invocation_claim_from_row
from intergrax.queueing.worker import execution as execution_module
from intergrax.queueing.worker.dispatcher import register_dispatcher_task
from intergrax.queueing.worker.execution import execute_logical_task
from intergrax.queueing.worker.registry import (
    TaskExecutionRegistry,
    mark_background_task_declares_external_side_effects,
    mark_background_task_external_effects_via_runtime_tool_invoker,
)
from intergrax.queueing.worker.retry_policy import RetryPolicy
from intergrax.runtime.background_execution.admission_wiring import (
    wire_background_execution_admission_dependencies,
)
from intergrax.runtime.background_execution.identity_persistence import (
    wire_background_execution_identity_persistence,
)
from intergrax.runtime.background_execution.reentry_admission import admit_background_execution_reentry
from intergrax.runtime.background_execution.transport_ref import BackgroundTransportExecutionRef
from intergrax.runtime.tools import in_memory_idempotency_store as in_memory_module
from intergrax.runtime.tools import sqlite_idempotency_store as sqlite_module
from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore
from intergrax.runtime.tools.sqlite_idempotency_store import SQLiteIdempotencyStore
from intergrax.tools.execution_models import ToolExecutionResult
from pydantic import BaseModel
from testing_support.cross_process_spine.durable_document_store import SqliteFileDocumentStore
from tests.unit.queueing.worker.dispatcher_test_kv import (
    DispatcherTestKVStore,
    dispatcher_test_causal_persistence,
)

pytestmark = pytest.mark.unit

_TENANT, _NAME, _IDEM = "tenant-a", "demo.effect", "equal-owner-key"
_LEDGER_KEY = f"{_NAME}:{_IDEM}"
_LEASE = 300
_OWNER = "celery-wake-req-1"
_CONTEXT = TaskRowClaimContext(owner_id=_OWNER, lease_seconds=_LEASE)
_JOIN = 60.0


class _Out(BaseModel):
    value: str = "ok"


class _ProcessDied(BaseException):
    """The worker process dies: no settlement code runs for it."""


class _Clock:
    def __init__(self) -> None:
        self._start = datetime.now(UTC)
        self.offset = timedelta()

    def now(self) -> datetime:
        return self._start + self.offset

    def expire_leases(self) -> None:
        self.offset += timedelta(seconds=_LEASE + 1)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    fake = _Clock()

    class _FakeDatetime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:  # type: ignore[override]
            return fake.now()

    for module in (in_memory_module, sqlite_module, row_lease_module, queue_module, execution_module):
        monkeypatch.setattr(module, "datetime", _FakeDatetime)
    return fake


class _World:
    """One row store, one ledger and one admission state; claimers A and B with their own queue objects."""

    def __init__(self, directory: Path, ledger_kind: str, *, max_retries: int | None = None) -> None:
        self.docs = SqliteFileDocumentStore(directory / "tasks.db", cursor_secret=b"equal-owner-cursor-secret-32-by!")
        if ledger_kind == "memory":
            ledger_a = ledger_b = InMemoryIdempotencyStore()
        else:
            ledger_a = SQLiteIdempotencyStore(str(directory / "ledger.db"))
            ledger_b = SQLiteIdempotencyStore(str(directory / "ledger.db"))
        self.ledger = ledger_a
        self.qa = DocumentStoreTaskQueue(self.docs, idempotency_store=ledger_a)
        self.qb = DocumentStoreTaskQueue(self.docs, idempotency_store=ledger_b)
        kv = DispatcherTestKVStore()
        self.identity = wire_background_execution_identity_persistence(kv_store=kv)
        self.admission = wire_background_execution_admission_dependencies(kv_store=kv)
        self.causal = dispatcher_test_causal_persistence()
        self.retry = (
            None
            if max_retries is None
            else RetryPolicy(
                max_retries=max_retries,
                initial_backoff_seconds=0.0,
                backoff_multiplier=1.0,
                jitter=False,
                max_backoff_seconds=None,
                retry_on_lock_conflict=True,
                retry_on_handler_exception=True,
            )
        )
        self.calls = 0
        self.in_handler: Callable[[], None] = lambda: None
        self.errors: list[BaseException] = []
        world = self

        class _Registry(TaskExecutionRegistry):
            def get_handler(self, logical_task_name: str):  # type: ignore[override]
                @mark_background_task_external_effects_via_runtime_tool_invoker
                @mark_background_task_declares_external_side_effects
                def handler(**_kwargs: object) -> ToolExecutionResult[_Out]:
                    world.calls += 1
                    hook, world.in_handler = world.in_handler, lambda: None
                    hook()
                    return ToolExecutionResult.ok(_Out())

                return handler

        self.registry = _Registry()
        self.handle = self.qa.enqueue(
            TaskRequest(tenant_id=_TENANT, run_id="run-1", task_name=_NAME, payload=b"{}", idempotency_key=_IDEM)
        )

    def attempt(self, run: Callable[[], object]) -> None:
        try:
            run()
        except BaseException as exc:  # noqa: BLE001 - every outcome is asserted through state
            self.errors.append(exc)

    def row(self) -> dict[str, object]:
        row = self.qa._load(self.handle)
        assert row is not None
        return row

    def ledger_status(self) -> InvocationStatus | None:
        return self.ledger.get_status(_TENANT, _LEDGER_KEY)

    def assert_ran_once_and_stored(self) -> None:
        assert self.calls == 1
        assert self.row()["status"] == TaskStatus.SUCCEEDED.value
        assert self.ledger_status() is InvocationStatus.COMPLETED
        assert self.ledger.get_completed_result(_TENANT, _LEDGER_KEY) is not None

    def wake(self, queue: DocumentStoreTaskQueue, request_id: str = "req-1") -> Callable[[], object]:
        app = Celery(f"equal-owner-{id(queue)}")
        app.conf.task_always_eager = True
        app.conf.task_eager_propagates = True
        register_dispatcher_task(
            app=app,
            registry=self.registry,
            idempotency_store=queue._idempotency_store,
            lock_ttl_seconds=_LEASE,
            retry_policy=self.retry,
            identity_persistence=self.identity,
            causal_evidence_persistence=self.causal,
            attempt_lifecycle=self.admission.attempt_lifecycle,
            execution_terminal=self.admission.execution_terminal,
            document_store_task_queue=queue,
        )
        kwargs = {
            "logical_task_name": _NAME,
            "tenant_id": _TENANT,
            "run_id": "run-1",
            "payload": b"{}",
            "idempotency_key": _IDEM,
            "document_task_id": self.handle.task_id,
        }
        return lambda: app.tasks["intergrax.execute"].apply(task_id=request_id, kwargs=kwargs)

    def colocated(self, queue: DocumentStoreTaskQueue) -> DocumentStoreTaskWorker:
        return DocumentStoreTaskWorker(
            queue,
            self.registry,
            identity_persistence=self.identity,
            causal_evidence_persistence=self.causal,
            attempt_lifecycle=self.admission.attempt_lifecycle,
            execution_terminal=self.admission.execution_terminal,
            retry_policy=self.retry,
        )

    def other_transport_same_key(self) -> None:
        reentry = admit_background_execution_reentry(
            transport_ref=BackgroundTransportExecutionRef(
                tenant_id=_TENANT, provider="kafka", transport_task_id="other-1"
            ),
            identity_persistence=self.identity,
            attempt_lifecycle=self.admission.attempt_lifecycle,
            execution_terminal=self.admission.execution_terminal,
        )
        execute_logical_task(
            registry=self.registry,
            logical_task_name=_NAME,
            tenant_id=_TENANT,
            run_id=str(reentry.identity.run_id),
            payload=b"{}",
            idempotency_key=_IDEM,
            idempotency_store=self.ledger,
            execution_identity=reentry.identity,
        )


def _before_first_cas(queue: DocumentStoreTaskQueue, hook: Callable[[], None], *, after: bool = False) -> None:
    original = queue._cas_update
    used: list[bool] = []

    def wrapped(*args: Any, **kwargs: Any):
        if used:
            return original(*args, **kwargs)
        used.append(True)
        if not after:
            hook()
        result = original(*args, **kwargs)
        if after:
            hook()
        return result

    queue._cas_update = wrapped  # type: ignore[method-assign]


def _race(
    world: _World,
    run_a: Callable[[], object],
    run_b: Callable[[], object],
    *,
    abandon: str,
    first_ledger_claim: str,
) -> list[InvocationStatus | None]:
    """A wins the row, B is refused. Returns the ledger status seen inside A's handler after B finished."""
    b_at_cas, release_b = threading.Event(), threading.Event()
    seen: list[InvocationStatus | None] = []

    def pause_b() -> None:
        b_at_cas.set()
        assert release_b.wait(_JOIN)

    thread = threading.Thread(target=world.attempt, args=(run_b,))

    def start_b() -> None:
        thread.start()
        assert b_at_cas.wait(_JOIN)

    def finish_b() -> None:
        release_b.set()
        thread.join(_JOIN)
        assert not thread.is_alive()

    def inside_handler() -> None:
        finish_b()
        seen.append(world.ledger_status())

    _before_first_cas(world.qb, pause_b)
    if first_ledger_claim == "winner":
        _before_first_cas(world.qa, start_b)
    if abandon == "before-handler":
        original = world.qa._cas_update

        def cas_then_finish_b(*args: Any, **kwargs: Any):
            world.qa._cas_update = original  # type: ignore[method-assign]
            result = original(*args, **kwargs)
            finish_b()
            return result

        world.qa._cas_update = cas_then_finish_b  # type: ignore[method-assign]
        world.in_handler = lambda: seen.append(world.ledger_status())
    else:
        world.in_handler = inside_handler
    if first_ledger_claim == "loser":
        start_b()
    world.attempt(run_a)
    finish_b()
    return seen


@pytest.mark.parametrize("ledger_kind", ["memory", "sqlite"])
@pytest.mark.parametrize("abandon", ["before-handler", "during-handler"])
@pytest.mark.parametrize("first_ledger_claim", ["loser", "winner"])
def test_equal_owner_wake_race_keeps_the_winner_ledger_entry(
    tmp_path: Path, ledger_kind: str, abandon: str, first_ledger_claim: str
) -> None:
    world = _World(tmp_path, ledger_kind)

    seen = _race(
        world, world.wake(world.qa), world.wake(world.qb), abandon=abandon, first_ledger_claim=first_ledger_claim
    )

    assert seen == [InvocationStatus.STARTED]
    world.assert_ran_once_and_stored()
    world.attempt(world.wake(world.qa))
    world.attempt(world.other_transport_same_key)
    world.assert_ran_once_and_stored()


@pytest.mark.parametrize("ledger_kind", ["memory", "sqlite"])
def test_equal_pid_colocated_race_with_retry_budget_runs_once(tmp_path: Path, clock: _Clock, ledger_kind: str) -> None:
    world = _World(tmp_path, ledger_kind, max_retries=3)
    worker_a, worker_b = world.colocated(world.qa), world.colocated(world.qb)

    _race(world, worker_a.drain_once, worker_b.drain_once, abandon="before-handler", first_ledger_claim="loser")
    clock.expire_leases()
    world.qa.recover_interrupted_running(max_retries=3)
    world.attempt(worker_a.drain_once)

    world.assert_ran_once_and_stored()


@pytest.mark.parametrize("ledger_kind", ["memory", "sqlite"])
def test_winner_dies_in_handler_with_retry_budget_is_not_rerun(tmp_path: Path, clock: _Clock, ledger_kind: str) -> None:
    world = _World(tmp_path, ledger_kind, max_retries=3)

    def die() -> None:
        raise _ProcessDied

    original = world.qa._cas_update
    b_at_cas, release_b = threading.Event(), threading.Event()

    def pause_b() -> None:
        b_at_cas.set()
        assert release_b.wait(_JOIN)

    def cas_then_finish_b(*args: Any, **kwargs: Any):
        world.qa._cas_update = original  # type: ignore[method-assign]
        result = original(*args, **kwargs)
        release_b.set()
        thread.join(_JOIN)
        return result

    _before_first_cas(world.qb, pause_b)
    thread = threading.Thread(target=world.attempt, args=(world.wake(world.qb),))
    thread.start()
    assert b_at_cas.wait(_JOIN)
    world.qa._cas_update = cas_then_finish_b  # type: ignore[method-assign]
    world.in_handler = die
    world.attempt(world.wake(world.qa))
    assert world.ledger_status() is InvocationStatus.STARTED

    clock.expire_leases()
    world.attempt(world.wake(world.qa))

    assert world.calls == 1
    assert world.ledger_status() is InvocationStatus.UNCERTAIN
    assert isinstance(world.errors[-1], InvocationUncertaintyError)


def _claim(queue: DocumentStoreTaskQueue, handle: TaskHandle, method: str) -> object:
    if method == "wake":
        return queue.claim_task_for_wake(handle, claim_context=_CONTEXT)
    return queue.claim_pending(claim_context=_CONTEXT) or None


def _requeue(world: _World, *, abandon_ledger: bool, countdown: float = 0.0) -> None:
    """A claims the row and hands it back for a retry, as a retryable failure does."""
    wake_claim = world.qa.claim_task_for_wake(world.handle, claim_context=_CONTEXT)
    assert wake_claim is not None
    if abandon_ledger:
        claim = invocation_claim_from_row(world.row(), tenant_id=_TENANT)
        assert claim is not None
        world.ledger.abandon_pre_effect_with_claim(tenant_id=_TENANT, key=_LEDGER_KEY, claim=claim)
    world.qa.retry_or_dead_letter(
        world.handle,
        error_message="retryable",
        retry_policy=RetryPolicy(
            max_retries=3,
            initial_backoff_seconds=countdown,
            backoff_multiplier=1.0,
            jitter=False,
            max_backoff_seconds=None,
            retry_on_lock_conflict=True,
            retry_on_handler_exception=True,
        ),
        presented_claim=wake_claim.presented_claim,
    )


@pytest.mark.parametrize("ledger_kind", ["memory", "sqlite"])
@pytest.mark.parametrize("method", ["wake", "pending"])
@pytest.mark.parametrize("earlier_attempt", [False, True], ids=["never-claimed", "claimed-before-by-me"])
def test_claim_refused_by_cancel_releases_the_ledger_claim(
    tmp_path: Path, ledger_kind: str, method: str, earlier_attempt: bool
) -> None:
    world = _World(tmp_path, ledger_kind)
    if earlier_attempt:
        _requeue(world, abandon_ledger=True)
        assert world.row()["claim_owner_id"] == _OWNER
    cancelled: list[bool] = []
    _before_first_cas(world.qa, lambda: cancelled.append(world.qb.cancel(world.handle)))

    assert _claim(world.qa, world.handle, method) is None

    assert cancelled == [True]
    assert world.ledger_status() is None


@pytest.mark.parametrize("method", ["wake", "pending"])
def test_claim_of_a_vanished_row_is_released(tmp_path: Path, method: str) -> None:
    world = _World(tmp_path, "memory")
    partition = queue_module._partition(_TENANT)
    _before_first_cas(world.qa, lambda: world.docs.delete(partition, world.handle.task_id))

    assert _claim(world.qa, world.handle, method) is None

    assert world.ledger_status() is None


@pytest.mark.parametrize("method", ["wake", "pending"])
def test_failed_row_reread_leaves_the_ledger_claim_to_its_lease(tmp_path: Path, method: str) -> None:
    world = _World(tmp_path, "memory")

    def break_reads() -> None:
        def fail(*_args: object) -> None:
            raise OSError("row store unavailable")

        world.docs.get = fail  # type: ignore[method-assign]

    _before_first_cas(world.qa, break_reads)

    with pytest.raises(OSError):
        _claim(world.qa, world.handle, method)

    assert world.ledger_status() is InvocationStatus.STARTED


@pytest.mark.parametrize("ledger_kind", ["memory", "sqlite"])
def test_redelivery_after_death_between_ledger_claim_and_row_write_resumes(tmp_path: Path, ledger_kind: str) -> None:
    world = _World(tmp_path, ledger_kind)

    def die() -> None:
        raise _ProcessDied

    original = world.qa._cas_update
    _before_first_cas(world.qa, die)
    world.attempt(world.wake(world.qa))
    world.qa._cas_update = original  # type: ignore[method-assign]
    assert (world.calls, world.row()["status"], world.ledger_status()) == (
        0,
        TaskStatus.PENDING.value,
        InvocationStatus.STARTED,
    )

    world.attempt(world.wake(world.qa))

    world.assert_ran_once_and_stored()


@pytest.mark.parametrize("ledger_kind", ["memory", "sqlite"])
@pytest.mark.parametrize("then_cancelled", [False, True], ids=["requeued", "cancelled"])
@pytest.mark.parametrize("winner_settles_ledger", [True, False], ids=["settled", "left-started"])
def test_peer_requeued_the_row_before_the_reread(
    tmp_path: Path, clock: _Clock, ledger_kind: str, then_cancelled: bool, winner_settles_ledger: bool
) -> None:
    """The refused claimer leaves the entry as the peer left it: released, or STARTED until the lease ends."""
    world = _World(tmp_path, ledger_kind)

    def peer() -> None:
        _requeue(world, abandon_ledger=winner_settles_ledger, countdown=0.0 if then_cancelled else 3600.0)
        if then_cancelled:
            assert world.qa.cancel(world.handle)

    _before_first_cas(world.qb, peer)

    assert _claim(world.qb, world.handle, "wake") is None

    assert world.ledger_status() is (None if winner_settles_ledger else InvocationStatus.STARTED)
    if not winner_settles_ledger:
        clock.expire_leases()
        with pytest.raises(InvocationUncertaintyError):
            world.other_transport_same_key()
    assert world.calls == 0
