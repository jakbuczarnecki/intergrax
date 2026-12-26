# © Artur Czarnecki. All rights reserved.

"""R-1: a failed idempotency swap (drain bound expired) never orphans the boundary."""

from __future__ import annotations

import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import pytest
from intergrax.contracts.dependency_concurrency_admission import (
    DependencyConcurrencyIdentity,
    DependencyConcurrencyKind,
    DependencyConcurrencyOverloadMode,
    DependencyConcurrencyPolicy,
)
from intergrax.contracts.tool_execution_outcome import ToolEffectCertainty
from intergrax.runtime.nexus.tools.invoker import (
    RuntimeToolInvoker,
    RuntimeToolInvokerShutdownTimeoutError,
)
from intergrax.runtime.resilience.dependency_attempt_execution_boundary import (
    DependencyAttemptExecutionBoundary,
    DependencyAttemptExecutionBoundaryClosedError,
)
from intergrax.runtime.resilience.local_dependency_concurrency_admission import (
    LocalDependencyConcurrencyAdmission,
)
from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore
from tests.qualification.harness_01.test_harness_01_w2_r6_r2_runtime_tool_invoker_reconfiguration_lifecycle import (
    _admission_request,
    _boundary_acquire_and_release,
    _invoker_with_boundary,
)
from tests.unit.runtime.nexus.tools.test_tool_life_x_independent_review_defects import (
    _TOOL_ID,
    _contract,
    _GatedExecutor,
    _invoker,
    _request,
)
from tests.unit.runtime.tools.test_tools_side_effect_safety import (
    _side_effect_safety_governed_scope,
    _state_with_enforce_allow,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def test_swap_drain_failure_keeps_boundary_owned_and_closable() -> None:
    invoker, boundary = _invoker_with_boundary()
    invoker._close_drain_timeout_seconds = 0.05
    hung: Future = Future()
    invoker._inflight_attempts.add(hung)

    with pytest.raises(RuntimeToolInvokerShutdownTimeoutError):
        invoker.with_idempotency_store(InMemoryIdempotencyStore())

    assert invoker._dependency_attempt_boundary is boundary
    _boundary_acquire_and_release(boundary)

    hung.set_result(None)
    invoker._inflight_attempts.discard(hung)
    invoker.close()
    assert invoker._dependency_attempt_boundary is None
    with pytest.raises(DependencyAttemptExecutionBoundaryClosedError):
        boundary.acquire(_admission_request())


# --------------------------------------------------------------------------------------------
# ECS-S5-42-P16 (TLXV3-NV-2): a failed swap leaves the installed invoker fully operational.
# --------------------------------------------------------------------------------------------

_TIMEOUT_MS = 5_000


class _CountingBoundary(DependencyAttemptExecutionBoundary):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.acquire_calls = 0
        self._count_lock = threading.Lock()

    def acquire(self, *args: Any, **kwargs: Any) -> Any:
        with self._count_lock:
            self.acquire_calls += 1
        return super().acquire(*args, **kwargs)


def _counting_boundary() -> _CountingBoundary:
    identity = DependencyConcurrencyIdentity(kind=DependencyConcurrencyKind.TOOL, value=_TOOL_ID)
    return _CountingBoundary(
        LocalDependencyConcurrencyAdmission(
            {
                identity: DependencyConcurrencyPolicy(
                    max_concurrent_calls=4,
                    overload_mode=DependencyConcurrencyOverloadMode.WAIT_WITH_TIMEOUT,
                    wait_timeout_seconds=5.0,
                ),
            }
        )
    )


def _invoke(invoker: RuntimeToolInvoker, value: int) -> Any:
    with _side_effect_safety_governed_scope():
        return invoker.invoke(
            state=_state_with_enforce_allow(),
            agent_id="agent",
            request=_request(value),
        )


def _plain_invoker(
    executor: _GatedExecutor,
    boundary: DependencyAttemptExecutionBoundary | None,
) -> RuntimeToolInvoker:
    return _invoker(executor, contract=_contract(timeout_ms=_TIMEOUT_MS), boundary=boundary)


def test_failed_swap_new_call_runs_and_is_accounted_once() -> None:
    executor = _GatedExecutor()
    boundary = _counting_boundary()
    invoker = _plain_invoker(executor, boundary)
    invoker._close_drain_timeout_seconds = 0.05
    hung: Future = Future()
    invoker._inflight_attempts.add(hung)

    with pytest.raises(RuntimeToolInvokerShutdownTimeoutError):
        invoker.with_idempotency_store(InMemoryIdempotencyStore())

    result = _invoke(invoker, 2)

    assert result.success is True
    assert executor.effects == [2]
    assert boundary.acquire_calls == 1
    assert boundary._attempts == {}
    assert invoker._dependency_attempt_boundary is boundary
    assert invoker._execution_pool_closed is False

    hung.set_result(None)
    invoker._inflight_attempts.discard(hung)
    invoker.close()
    with pytest.raises(DependencyAttemptExecutionBoundaryClosedError):
        boundary.acquire(_admission_request())


def test_failed_swap_new_call_runs_without_boundary() -> None:
    executor = _GatedExecutor()
    invoker = _plain_invoker(executor, None)
    invoker._close_drain_timeout_seconds = 0.05
    hung: Future = Future()
    invoker._inflight_attempts.add(hung)

    with pytest.raises(RuntimeToolInvokerShutdownTimeoutError):
        invoker.with_idempotency_store(InMemoryIdempotencyStore())

    assert _invoke(invoker, 2).success is True
    assert executor.effects == [2]
    hung.set_result(None)
    invoker._inflight_attempts.discard(hung)
    invoker.close()


def test_failed_swap_does_not_cancel_accepted_attempts() -> None:
    executor = _GatedExecutor()
    invoker = _plain_invoker(executor, _counting_boundary())
    invoker._close_drain_timeout_seconds = 0.05
    invoker._execution_pool.shutdown(wait=True)
    invoker._execution_pool = ThreadPoolExecutor(max_workers=1)
    running = invoker._submit_physical_attempt(_request(1), timeout_s=30.0)
    assert executor.started.wait(timeout=10.0)
    queued = invoker._submit_physical_attempt(_request(2), timeout_s=30.0)
    try:
        with pytest.raises(RuntimeToolInvokerShutdownTimeoutError):
            invoker.with_idempotency_store(InMemoryIdempotencyStore())
        assert queued.cancelled() is False
        assert queued.done() is False
    finally:
        executor.release.set()
    assert running.result(timeout=10.0).result == 1
    assert queued.result(timeout=10.0).result == 2
    assert executor.effects == [1, 2]
    invoker.close()


@pytest.mark.parametrize("with_boundary", [False, True], ids=["direct", "dependency_boundary"])
def test_call_after_completed_close_is_refused_not_started(with_boundary: bool) -> None:
    executor = _GatedExecutor()
    invoker = _plain_invoker(executor, _counting_boundary() if with_boundary else None)
    invoker.close()

    result = _invoke(invoker, 2)

    assert result.success is False
    assert result.effect_certainty is ToolEffectCertainty.NOT_STARTED
    assert executor.effects == []


@pytest.mark.parametrize("with_boundary", [False, True], ids=["direct", "dependency_boundary"])
def test_call_after_started_close_is_refused_not_started(with_boundary: bool) -> None:
    executor = _GatedExecutor()
    invoker = _plain_invoker(executor, _counting_boundary() if with_boundary else None)
    invoker._close_drain_timeout_seconds = 0.05
    hung: Future = Future()
    invoker._inflight_attempts.add(hung)
    with pytest.raises(RuntimeToolInvokerShutdownTimeoutError):
        invoker.close()

    result = _invoke(invoker, 2)

    assert result.effect_certainty is ToolEffectCertainty.NOT_STARTED
    assert executor.effects == []
    hung.set_result(None)
    invoker._inflight_attempts.discard(hung)
    invoker.close()


def test_swap_racing_with_calls_loses_no_attempt_and_never_runs_unaccounted() -> None:
    executor = _GatedExecutor()
    boundary = _counting_boundary()
    invoker = _plain_invoker(executor, boundary)
    invoker._close_drain_timeout_seconds = 30.0
    results: dict[str, Any] = {}

    def _call(name: str, value: int) -> None:
        results[name] = _invoke(invoker, value)

    first = threading.Thread(target=_call, args=("first", 1))
    first.start()
    assert executor.started.wait(timeout=10.0)

    swap_started = threading.Event()

    def _swap() -> None:
        swap_started.set()
        results["replacement"] = invoker.with_idempotency_store(InMemoryIdempotencyStore())

    swapper = threading.Thread(target=_swap)
    swapper.start()
    assert swap_started.wait(timeout=10.0)
    racing = threading.Thread(target=_call, args=("racing", 2))
    racing.start()
    racing.join(timeout=10.0)
    assert not racing.is_alive()

    executor.release.set()
    first.join(timeout=10.0)
    swapper.join(timeout=10.0)
    assert not first.is_alive()
    assert not swapper.is_alive()

    replacement = results["replacement"]
    assert results["first"].success is True
    racing_result = results["racing"]
    if racing_result.success:
        assert executor.effects.count(2) == 1
        assert boundary.acquire_calls == 2
    else:
        assert racing_result.effect_certainty is ToolEffectCertainty.NOT_STARTED
        assert 2 not in executor.effects
        assert boundary.acquire_calls in (1, 2)
    assert executor.effects.count(1) == 1
    assert boundary._attempts == {}
    assert invoker._execution_pool_closed is True
    assert invoker._dependency_attempt_boundary is None
    assert replacement._dependency_attempt_boundary is boundary

    after = _invoke(invoker, 3)
    assert after.effect_certainty is ToolEffectCertainty.NOT_STARTED
    assert 3 not in executor.effects
    assert _invoke(replacement, 4).success is True
    assert executor.effects.count(4) == 1
    replacement.close()


class _FailThenStopAdmissionExecutor:
    """First call fails after stopping admission (as a started close would); counts calls."""

    def __init__(self) -> None:
        self.calls = 0
        self.invoker: RuntimeToolInvoker | None = None

    def execute(self, request: Any) -> Any:
        self.calls += 1
        assert self.invoker is not None
        with self.invoker._inflight_lock:
            self.invoker._admission_stopped = True
            self.invoker._execution_pool.shutdown(wait=False)
        raise ValueError("first attempt failed after it ran")


def _retry_contract() -> Any:
    import dataclasses

    from intergrax.tools.core.contracts import ToolRetryPolicy

    return dataclasses.replace(_contract(timeout_ms=_TIMEOUT_MS), retry_policy=ToolRetryPolicy(max_attempts=2))


def test_refusal_after_an_attempt_ran_is_uncertain_not_not_started() -> None:
    executor = _FailThenStopAdmissionExecutor()
    invoker = _invoker(executor, contract=_retry_contract())
    executor.invoker = invoker

    result = _invoke(invoker, 2)

    assert result.success is False
    assert executor.calls == 1
    assert result.effect_certainty is ToolEffectCertainty.UNCERTAIN


def test_every_attempt_refused_is_not_started() -> None:
    executor = _GatedExecutor()
    invoker = _invoker(executor, contract=_retry_contract())
    invoker.close()

    result = _invoke(invoker, 2)

    assert result.success is False
    assert executor.effects == []
    assert result.effect_certainty is ToolEffectCertainty.NOT_STARTED


class _NestedRefusalExecutor:
    """The handler runs, does its work and raises the public boundary-closed refusal itself."""

    def __init__(self, *, stop_admission: bool = False) -> None:
        self.effects: list[int] = []
        self.invoker: RuntimeToolInvoker | None = None
        self._stop_admission = stop_admission

    def execute(self, request: Any) -> Any:
        self.effects.append(request.input.value)
        if self._stop_admission:
            assert self.invoker is not None
            with self.invoker._inflight_lock:
                self.invoker._admission_stopped = True
                self.invoker._execution_pool.shutdown(wait=False)
        raise DependencyAttemptExecutionBoundaryClosedError("a nested boundary is closed")


@pytest.mark.parametrize("with_boundary", [False, True])
def test_refusal_raised_by_a_running_handler_is_uncertain(with_boundary: bool) -> None:
    executor = _NestedRefusalExecutor()
    invoker = _invoker(
        executor,
        contract=_contract(timeout_ms=_TIMEOUT_MS),
        boundary=_counting_boundary() if with_boundary else None,
    )

    result = _invoke(invoker, 2)

    assert result.success is False
    assert executor.effects == [2]
    assert result.effect_certainty is ToolEffectCertainty.UNCERTAIN
    invoker.close()


def test_handler_refusal_then_invoker_refusal_is_uncertain() -> None:
    executor = _NestedRefusalExecutor(stop_admission=True)
    invoker = _invoker(executor, contract=_retry_contract())
    executor.invoker = invoker

    result = _invoke(invoker, 2)

    assert result.success is False
    assert executor.effects == [2]
    assert result.effect_certainty is ToolEffectCertainty.UNCERTAIN


def test_closed_boundary_refusal_is_not_started() -> None:
    executor = _NestedRefusalExecutor()
    boundary = _counting_boundary()
    invoker = _invoker(executor, contract=_retry_contract(), boundary=boundary)
    boundary.close()

    result = _invoke(invoker, 2)

    assert result.success is False
    assert executor.effects == []
    assert result.effect_certainty is ToolEffectCertainty.NOT_STARTED
