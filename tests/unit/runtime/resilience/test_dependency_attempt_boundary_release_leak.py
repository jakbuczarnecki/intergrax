# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42-P21 (NV-4-D2): a failed permit release never leaks the attempt record.

A leaked record made ``drain_and_close`` wait forever. The release failure is still reported
(``DependencyAttemptReleaseInvariantError``), never a clean drain.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from concurrent.futures import Future
from typing import Any

import pytest
from intergrax.contracts.dependency_concurrency_admission import (
    DependencyConcurrencyAdmissionRequest,
    DependencyConcurrencyIdentity,
    DependencyConcurrencyKind,
    DependencyConcurrencyOverloadMode,
    DependencyConcurrencyPolicy,
)
from intergrax.runtime.resilience.dependency_attempt_execution_boundary import (
    DependencyAttemptExecutionBoundary,
    DependencyAttemptReleaseInvariantError,
)
from intergrax.runtime.resilience.local_dependency_concurrency_admission import (
    LocalDependencyConcurrencyAdmission,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_TOOL = "p21.tool"
_DRAIN_JOIN_SECONDS = 10.0


def _request() -> DependencyConcurrencyAdmissionRequest:
    return DependencyConcurrencyAdmissionRequest(
        dependency=DependencyConcurrencyIdentity(kind=DependencyConcurrencyKind.TOOL, value=_TOOL),
        tenant_id="tenant-a",
    )


@pytest.fixture
def boundary() -> Iterator[DependencyAttemptExecutionBoundary]:
    identity = DependencyConcurrencyIdentity(kind=DependencyConcurrencyKind.TOOL, value=_TOOL)
    instance = DependencyAttemptExecutionBoundary(
        LocalDependencyConcurrencyAdmission(
            {
                identity: DependencyConcurrencyPolicy(
                    max_concurrent_calls=2,
                    overload_mode=DependencyConcurrencyOverloadMode.WAIT_WITH_TIMEOUT,
                    wait_timeout_seconds=5.0,
                ),
            }
        )
    )
    yield instance
    # Teardown: a leaked record would keep the non-daemon admission thread alive and hang pytest.
    with instance._registry_lock:
        instance._attempts.clear()
        instance._drain_condition.notify_all()
    try:
        instance.close()
    except Exception:  # noqa: BLE001
        pass


def _failing_schedule(boundary: DependencyAttemptExecutionBoundary, monkeypatch: pytest.MonkeyPatch) -> None:
    real = boundary._schedule_permit_release
    state = {"failed": False}

    def _schedule(permit: Any) -> Any:
        if not state["failed"]:
            state["failed"] = True
            raise RuntimeError("release could not be scheduled")
        return real(permit)

    monkeypatch.setattr(boundary, "_schedule_permit_release", _schedule)


def _drain_outcome(boundary: DependencyAttemptExecutionBoundary) -> tuple[bool, BaseException | None]:
    """Run ``drain_and_close`` off-thread; returns (finished, error)."""
    box: list[BaseException | None] = []

    def _run() -> None:
        try:
            boundary.drain_and_close()
            box.append(None)
        except BaseException as exc:  # noqa: BLE001
            box.append(exc)

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    thread.join(timeout=_DRAIN_JOIN_SECONDS)
    return (not thread.is_alive(), box[0] if box else None)


def test_attached_release_scheduling_failure_clears_record_and_drain_reports_it(
    boundary: DependencyAttemptExecutionBoundary,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handle = boundary.acquire(_request(), acquire_timeout_seconds=5.0)
    _failing_schedule(boundary, monkeypatch)

    with pytest.raises(DependencyAttemptReleaseInvariantError):
        boundary.complete_direct(handle)

    assert boundary._attempts == {}
    finished, error = _drain_outcome(boundary)
    assert finished, "drain_and_close hung on a leaked attempt record"
    assert isinstance(error, DependencyAttemptReleaseInvariantError)


def test_detached_release_scheduling_failure_clears_record_and_drain_reports_it(
    boundary: DependencyAttemptExecutionBoundary,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handle = boundary.acquire(_request(), acquire_timeout_seconds=5.0)
    worker: Future[object] = Future()
    boundary.bind_worker(handle, worker)
    assert boundary.detach_if_still_running(handle) is True
    _failing_schedule(boundary, monkeypatch)

    worker.set_result(None)

    assert boundary._attempts == {}
    finished, error = _drain_outcome(boundary)
    assert finished, "drain_and_close hung on a leaked attempt record"
    assert isinstance(error, DependencyAttemptReleaseInvariantError)


# --- ECS-S5-42-P29 (NV-4-D2): a stuck release is waited for with a bound, never reported done ----


def _stuck_schedule(boundary: DependencyAttemptExecutionBoundary, monkeypatch: pytest.MonkeyPatch) -> Future[object]:
    stuck: Future[object] = Future()
    monkeypatch.setattr(boundary, "_schedule_permit_release", lambda permit: stuck)
    boundary._RELEASE_WAIT_SECONDS = 0.2  # noqa: SLF001 - instance override keeps the test fast
    return stuck


def test_attached_release_that_never_finishes_is_bounded_and_stays_accounted(
    boundary: DependencyAttemptExecutionBoundary,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handle = boundary.acquire(_request(), acquire_timeout_seconds=5.0)
    stuck = _stuck_schedule(boundary, monkeypatch)

    with pytest.raises(DependencyAttemptReleaseInvariantError, match="not confirmed"):
        boundary.complete_direct(handle)

    # Not released: the attempt (and so the permit) stays accounted until the release really ends.
    assert len(boundary._attempts) == 1
    stuck.set_result(None)
    assert boundary._attempts == {}


def test_drain_with_a_stuck_detached_release_fails_within_the_bound_and_keeps_the_record(
    boundary: DependencyAttemptExecutionBoundary,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handle = boundary.acquire(_request(), acquire_timeout_seconds=5.0)
    worker: Future[object] = Future()
    boundary.bind_worker(handle, worker)
    assert boundary.detach_if_still_running(handle) is True
    stuck = _stuck_schedule(boundary, monkeypatch)
    worker.set_result(None)

    finished, error = _drain_outcome(boundary)

    assert finished, "drain_and_close waited unbounded on a stuck release"
    assert isinstance(error, RuntimeError)
    assert "did not finish within the bound" in str(error)
    assert len(boundary._attempts) == 1  # still accounted, not reported released
    stuck.set_result(None)
    assert boundary._attempts == {}


def test_unfinished_release_without_wait_budget_stays_in_drain_accounting(
    boundary: DependencyAttemptExecutionBoundary,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stuck = _stuck_schedule(boundary, monkeypatch)

    boundary._execute_permit_release(object(), wait=True)  # type: ignore[arg-type]

    assert stuck in boundary._pending_async_release_futures
    stuck.set_result(None)
    assert stuck not in boundary._pending_async_release_futures
