# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

"""ECS-S5-42-P36: the durable Celery wake renews the task ROW claim while its handler runs.

``_execute_document_store_wake`` is called directly with a stub ``self`` (celery is not needed). Time is
injected: the row lease reads ``datetime`` from two modules, so a test replaces it with a controllable
clock, and the beat interval is injected, so no test sleeps for a lease to run out.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from intergrax.contracts.lease_claim import LeaseOwnership
from intergrax.queueing.contracts.task_queue import TaskHandle, TaskRequest, TaskStatus
from intergrax.queueing.providers.document_store import document_store_task_queue as queue_module
from intergrax.queueing.providers.document_store import task_row_lease as row_lease_module
from intergrax.queueing.providers.document_store.document_store_task_queue import DocumentStoreTaskQueue
from intergrax.queueing.providers.document_store.task_row_lease import (
    read_claim_from_row,
    write_claim_to_row,
)
from intergrax.queueing.worker import dispatcher as dispatcher_module
from intergrax.queueing.worker.dispatcher import (
    _DurableWakeEndNotRecordedError,
    _execute_document_store_wake,
)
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

pytestmark = pytest.mark.unit

_BEAT_THREAD = "intergrax-document-store-task-lease-heartbeat"
_LEASE = 10
_STEP = 6.0  # a step shorter than the lease; three of them outlive it
_TENANT = "t1"


class _Out(BaseModel):
    value: str = "ok"


class _Clock:
    def __init__(self) -> None:
        self._start = datetime.now(UTC)
        self.offset = 0.0

    def now(self) -> datetime:
        return self._start + timedelta(seconds=self.offset)

    def advance(self, seconds: float) -> None:
        self.offset = self.offset + seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    fake = _Clock()

    class _FakeDatetime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:  # type: ignore[override]
            return fake.now()

    for module in (queue_module, row_lease_module):
        monkeypatch.setattr(module, "datetime", _FakeDatetime)
    return fake


def _beats() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == _BEAT_THREAD and t.is_alive()]


class _Harness:
    def __init__(self, clock: _Clock) -> None:
        self.clock = clock
        self.documents = ProcessRestartQualificationDocumentStore()
        self.queue = DocumentStoreTaskQueue(self.documents)
        self.admission = wire_background_execution_admission_dependencies(document_store=self.documents)
        self.causal = wire_causal_evidence_persistence(document_store=self.documents)
        self.renewals: list[LeaseOwnership] = []
        self.handle = self.queue.enqueue(
            TaskRequest(tenant_id=_TENANT, run_id="r1", task_name="demo.loop", payload=b"p")
        )
        original = self.queue.renew_row_claim

        def spy(handle: TaskHandle, *, presented_claim: LeaseOwnership, lease_seconds: int) -> LeaseOwnership:
            renewed = original(handle, presented_claim=presented_claim, lease_seconds=lease_seconds)
            self.renewals.append(renewed)
            return renewed

        self.queue.renew_row_claim = spy  # type: ignore[method-assign]

    def row_claim(self) -> LeaseOwnership:
        row = self.queue._load(self.handle)
        assert row is not None
        parsed = read_claim_from_row(row)
        assert parsed is not None
        return parsed[0]

    def wait_for_renewal_after_advance(self) -> None:
        """Block until the row lease end is a full fresh lease ahead of the (advanced) clock."""
        for _ in range(4000):
            if self.row_claim().lease_expires_at >= self.clock.now() + timedelta(seconds=_LEASE - 1):
                return
            threading.Event().wait(0.005)
        raise AssertionError("the row lease was never renewed")

    def long_body(self, steps: int = 3) -> Callable[[], None]:
        def body() -> None:
            for _ in range(steps):
                self.clock.advance(_STEP)
                self.wait_for_renewal_after_advance()

        return body

    def run(self, body: Callable[[], ToolExecutionResult[Any] | None], *, interval: float | None = 0.005) -> bytes:
        registry = TaskExecutionRegistry()

        @mark_background_task_without_external_side_effects
        def handler(*, tenant_id, run_id, payload, idempotency_key=None, execution_identity):  # type: ignore[no-untyped-def]
            _ = tenant_id, run_id, payload, idempotency_key, execution_identity
            outcome = body()
            return outcome if outcome is not None else ToolExecutionResult.ok(_Out())

        registry.register("demo.loop", handler)
        return _execute_document_store_wake(
            self=SimpleNamespace(request=SimpleNamespace(id="celery-1")),
            document_store_task_queue=self.queue,
            document_task_id=self.handle.task_id,
            logical_task_name="demo.loop",
            tenant_id=_TENANT,
            run_id="r1",
            payload=b"p",
            idempotency_key=None,
            registry=registry,
            idempotency_store=None,
            lock_ttl_seconds=_LEASE,
            completed_ttl_seconds=None,
            identity_persistence=self.admission.identity_persistence,
            causal_evidence_persistence=self.causal,
            attempt_lifecycle=self.admission.attempt_lifecycle,
            execution_terminal=self.admission.execution_terminal,
            max_retries=None,
            lease_heartbeat_interval_seconds=interval,
        )


@pytest.fixture
def harness(clock: _Clock) -> _Harness:
    return _Harness(clock)


def test_a_handler_outliving_the_lease_keeps_its_row_and_settles_succeeded(harness: _Harness) -> None:
    initial_end: list[datetime] = []

    def body() -> None:
        initial_end.append(harness.row_claim().lease_expires_at)
        harness.long_body()()

    harness.run(body)

    assert harness.queue.get_status(harness.handle) is TaskStatus.SUCCEEDED
    assert harness.renewals
    assert harness.clock.now() > initial_end[0]  # the handler really outlived the first lease
    assert _beats() == []


def test_a_failure_result_settles_failed_with_the_renewed_claim(harness: _Harness) -> None:
    def body() -> ToolExecutionResult[Any]:
        harness.long_body()()
        return ToolExecutionResult.fail("demo_fail", "logical_handler_failed")

    harness.run(body)

    assert harness.queue.get_status(harness.handle) is TaskStatus.FAILED
    assert harness.renewals
    assert _beats() == []


def test_a_raised_exception_settles_failed_with_the_renewed_claim(harness: _Harness) -> None:
    def body() -> None:
        harness.long_body()()
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        harness.run(body)

    assert harness.queue.get_status(harness.handle) is TaskStatus.FAILED
    assert harness.renewals
    assert _beats() == []


def test_a_claim_lost_mid_run_is_refused_and_never_overwritten(harness: _Harness) -> None:
    foreign = LeaseOwnership(
        owner_id="intruder", lease_expires_at=harness.clock.now() + timedelta(seconds=500), fence=99
    )

    def body() -> None:
        def _steal(row: dict[str, object]) -> dict[str, object]:
            write_claim_to_row(row, claim=_as_claim(foreign), ledger_key="k")  # type: ignore[arg-type]
            return row

        harness.queue._cas_update(_TENANT, harness.handle.task_id, _steal)
        # the beat finds the claim gone (once) and ends; the handler then runs past the old lease
        harness.clock.advance(_STEP * 3)

    with pytest.raises(_DurableWakeEndNotRecordedError):
        harness.run(body)

    assert harness.queue.get_status(harness.handle) is TaskStatus.RUNNING
    assert harness.row_claim().owner_id == "intruder"
    assert harness.renewals == []
    assert _beats() == []


def _as_claim(ownership: LeaseOwnership) -> Any:
    from intergrax.contracts.idempotency_store import InvocationClaim

    return InvocationClaim(
        tenant_id=_TENANT,
        key="k",
        owner_id=ownership.owner_id,
        lease_expires_at=ownership.lease_expires_at,
        fence=ownership.fence,
    )


def test_a_second_delivery_cannot_take_the_row_while_the_beat_lives(harness: _Harness) -> None:
    observed: dict[str, Any] = {}

    def body() -> None:
        harness.long_body()()
        # the first lease ended long ago; the renewed one has not
        observed["recovered"] = harness.queue.recover_interrupted_wake(harness.handle)
        observed["status"] = harness.queue.get_status(harness.handle)
        observed["beats"] = len(_beats())

    harness.run(body)

    assert observed == {"recovered": False, "status": TaskStatus.RUNNING, "beats": 1}
    assert harness.queue.get_status(harness.handle) is TaskStatus.SUCCEEDED


def test_a_dead_worker_row_is_reclaimable_at_lease_end(harness: _Harness) -> None:
    observed: dict[str, Any] = {}

    def body() -> None:
        # a beat interval of one hour never fires: nothing renews, so the lease runs out
        harness.clock.advance(_LEASE + 1)
        observed["recovered"] = harness.queue.recover_interrupted_wake(harness.handle)

    with pytest.raises(_DurableWakeEndNotRecordedError):
        harness.run(body, interval=3600.0)

    assert observed["recovered"] is True
    assert harness.renewals == []
    assert _beats() == []


def test_a_short_handler_causes_no_renewal(harness: _Harness) -> None:
    harness.run(lambda: None, interval=None)  # the default interval is a third of the lease

    assert harness.queue.get_status(harness.handle) is TaskStatus.SUCCEEDED
    assert harness.renewals == []
    assert _beats() == []


def test_the_default_interval_is_a_third_of_the_lease(harness: _Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[float] = []
    original = dispatcher_module._LeaseHeartbeat

    class _Spy(original):  # type: ignore[valid-type, misc]
        def __init__(self, *args: Any, interval_seconds: float, **kwargs: Any) -> None:
            seen.append(interval_seconds)
            super().__init__(*args, interval_seconds=interval_seconds, **kwargs)

    monkeypatch.setattr(dispatcher_module, "_LeaseHeartbeat", _Spy)
    harness.run(lambda: None, interval=None)

    assert seen == [_LEASE / 3]
