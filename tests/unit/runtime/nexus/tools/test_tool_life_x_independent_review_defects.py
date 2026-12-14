# © Artur Czarnecki. All rights reserved.

"""ECS-S5-34 independent review of TOOL-LIFE-X: regressions for defects D-1, D-2, D-4, D-5, D-6.

Findings: ``docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-34/
INDEPENDENT_REVIEW_TOOL_LIFE_X.md``.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import pytest
from intergrax.contracts.dependency_concurrency_admission import (
    DependencyConcurrencyIdentity,
    DependencyConcurrencyKind,
    DependencyConcurrencyOverloadMode,
    DependencyConcurrencyPolicy,
)
from intergrax.contracts.external_operation_cancellation import ExternalOperationPhysicalState
from intergrax.runtime.external_operations import sanctioned_physical_redrive_dispatch_admission
from intergrax.runtime.external_operations.external_operation_ownership import (
    ProcessLocalExternalOperationOwner,
)
from intergrax.runtime.external_operations.external_operation_state_store import (
    InMemoryExternalOperationStateStore,
)
from intergrax.runtime.nexus.errors.error_codes import RuntimeErrorCode
from intergrax.runtime.nexus.tools.invoker import (
    RuntimeToolInvoker,
    RuntimeToolInvokerShutdownTimeoutError,
)
from intergrax.runtime.nexus.tools.tool_operation_termination import ToolExecutorTerminationPort
from intergrax.runtime.resilience.dependency_attempt_execution_boundary import (
    DependencyAttemptExecutionBoundary,
)
from intergrax.runtime.resilience.local_dependency_concurrency_admission import (
    LocalDependencyConcurrencyAdmission,
)
from intergrax.tools.core.contracts import ToolContract, ToolRetryPolicy
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.registry import ToolRegistry
from pydantic import BaseModel
from tests.unit.runtime.tools import test_tools_side_effect_safety as _helpers  # noqa: F401
from tests.unit.runtime.tools.test_tools_side_effect_safety import (
    DummyHandler,
    ValueInput,
    ValueOutput,
    _side_effect_safety_governed_scope,
    _state_with_enforce_allow,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_TOOL_ID = "review.tool"
_SHORT_TIMEOUT_MS = 150


class _Other(BaseModel):
    other: int


class _GatedExecutor:
    """Records every physical effect; calls with ``value == 1`` hang until released."""

    def __init__(self) -> None:
        self.effects: list[int] = []
        self.started = threading.Event()
        self.release = threading.Event()

    def execute(self, request: ToolExecutionRequest[ValueInput]) -> ValueOutput:
        if request.input.value == 1:
            self.started.set()
            assert self.release.wait(timeout=30.0)
        self.effects.append(request.input.value)
        return ValueOutput(result=request.input.value)


class _FailingAfterSubmitExecutor:
    def __init__(self) -> None:
        self.calls = 0

    def execute(self, request: ToolExecutionRequest[ValueInput]) -> ValueOutput:
        self.calls += 1
        raise RuntimeError("connection lost after the effect was applied")


class _BindFailingPort(ToolExecutorTerminationPort):
    def bind_future(self, operation_id: str, future: object) -> None:  # type: ignore[override]
        raise ValueError("bind-boom")


def _contract(*, side_effects: bool = False, timeout_ms: int = _SHORT_TIMEOUT_MS) -> ToolContract:
    return ToolContract(
        tool_id=_TOOL_ID,
        name="review",
        description="",
        input_schema=ValueInput,
        output_schema=ValueOutput,
        error_mapping={},
        side_effects=side_effects,
        timeout_ms=timeout_ms,
        retry_policy=ToolRetryPolicy(max_attempts=1),
    )


def _boundary(max_calls: int = 4) -> DependencyAttemptExecutionBoundary:
    identity = DependencyConcurrencyIdentity(kind=DependencyConcurrencyKind.TOOL, value=_TOOL_ID)
    return DependencyAttemptExecutionBoundary(
        LocalDependencyConcurrencyAdmission(
            {
                identity: DependencyConcurrencyPolicy(
                    max_concurrent_calls=max_calls,
                    overload_mode=DependencyConcurrencyOverloadMode.WAIT_WITH_TIMEOUT,
                    wait_timeout_seconds=5.0,
                ),
            }
        )
    )


def _invoker(
    executor: Any,
    *,
    contract: ToolContract | None = None,
    boundary: DependencyAttemptExecutionBoundary | None = None,
    store: InMemoryExternalOperationStateStore | None = None,
    coordinator: Any = None,
) -> RuntimeToolInvoker:
    registry = ToolRegistry()
    registry.register(contract or _contract(), DummyHandler())
    return RuntimeToolInvoker(
        registry=registry,
        executor=executor,
        pre_effect_coordinator=coordinator,
        dependency_attempt_boundary=boundary,
        external_operation_store=store,
        external_operation_owner=(ProcessLocalExternalOperationOwner.mint() if store is not None else None),
    )


def _request(value: int, *, step_id: str | None = None) -> ToolExecutionRequest[ValueInput]:
    return ToolExecutionRequest(
        run_id=_helpers._SIDE_EFFECT_SAFETY_RUN_ID,  # noqa: SLF001
        step_id=step_id or f"step{value}",
        tool_id=_TOOL_ID,
        input=ValueInput(value=value),
    )


def _single_worker(invoker: RuntimeToolInvoker) -> None:
    invoker._execution_pool.shutdown(wait=True)  # noqa: SLF001
    invoker._execution_pool = ThreadPoolExecutor(max_workers=1)  # noqa: SLF001


def _states(store: InMemoryExternalOperationStateStore) -> list[ExternalOperationPhysicalState]:
    return [record.physical_state for record in store._records.values()]  # noqa: SLF001


@pytest.mark.parametrize("with_boundary", [False, True], ids=["direct", "dependency_boundary"])
def test_d1_queued_call_reported_timed_out_never_executes(with_boundary: bool) -> None:
    executor = _GatedExecutor()
    invoker = _invoker(executor, boundary=_boundary() if with_boundary else None)
    _single_worker(invoker)
    state = _state_with_enforce_allow()
    with _side_effect_safety_governed_scope():
        first = invoker.invoke(state=state, agent_id="agent", request=_request(1))
        second = invoker.invoke(state=state, agent_id="agent", request=_request(2))
    executor.release.set()
    invoker.close()

    assert first.error is not None
    assert first.error.error_code == RuntimeErrorCode.TIMEOUT
    assert second.error is not None
    assert second.error.error_code == RuntimeErrorCode.TIMEOUT
    assert executor.effects == [1]


def test_d1_worker_picking_up_an_expired_attempt_does_not_execute(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cancel can lose the race against a worker dequeuing; the start gate still refuses."""
    executor = _GatedExecutor()
    invoker = _invoker(executor)
    captured: list[Any] = []

    def _submit(fn: Any, *args: Any) -> Future[Any]:
        captured.append((fn, args))
        future: Future[Any] = Future()
        future.set_running_or_notify_cancel()
        return future

    monkeypatch.setattr(invoker._execution_pool, "submit", _submit)  # noqa: SLF001
    with _side_effect_safety_governed_scope():
        result = invoker.invoke(state=_state_with_enforce_allow(), agent_id="agent", request=_request(2))

    assert result.error is not None
    assert result.error.error_code == RuntimeErrorCode.TIMEOUT
    fn, args = captured[0]
    with pytest.raises(TimeoutError):
        fn(*args)
    assert executor.effects == []


class _RecordingCoordinator:
    def __init__(self) -> None:
        self.post_claim_exceptions: list[bool] = []
        self.committed = 0

    def start_claim_renewal(self, *, claim_context: Any) -> Any:
        return type("Renewal", (), {"stop": lambda self: claim_context})()

    def before_external_effect_sanctioned_physical_redrive(self, **kwargs: Any) -> Any:
        return type(
            "Coordination",
            (),
            {"outcome": None, "replay_result": None, "claim_context": object()},
        )()

    def on_post_claim_exception(self, *, effect_may_have_started: bool, **kwargs: Any) -> None:
        self.post_claim_exceptions.append(effect_may_have_started)

    def after_external_effect(self, **kwargs: Any) -> None:
        self.committed += 1


def test_d2_redrive_output_validation_failure_settles_the_claim(monkeypatch: pytest.MonkeyPatch) -> None:
    coordinator = _RecordingCoordinator()
    contract = _contract(side_effects=True)
    invoker = _invoker(
        _GatedExecutor(),
        contract=contract,
        store=InMemoryExternalOperationStateStore(),
        coordinator=coordinator,
    )
    monkeypatch.setattr(invoker, "_prepare_invocation", lambda **kwargs: contract)
    monkeypatch.setattr(invoker, "_execute_once", lambda *args, **kwargs: _Other(other=1))
    monkeypatch.setattr(
        sanctioned_physical_redrive_dispatch_admission,
        "assert_sanctioned_physical_redrive_dispatch_admitted",
        lambda *args, **kwargs: type("Rec", (), {"worker_instance_id": "w", "ownership_epoch_fence": 1})(),
    )
    request = ToolExecutionRequest(
        run_id=_helpers._SIDE_EFFECT_SAFETY_RUN_ID,  # noqa: SLF001
        step_id="redrive",
        tool_id=_TOOL_ID,
        input=ValueInput(value=3),
        idempotency_key="review-d2",
    )
    try:
        with pytest.raises(TypeError, match="invalid output type"):
            invoker.invoke_sanctioned_physical_redrive(
                state=_state_with_enforce_allow(),
                agent_id="agent",
                request=request,
                physical_attempt_sequence=2,
                durable_operation_id="op-d2",
            )
    finally:
        invoker.close()

    assert coordinator.post_claim_exceptions == [True]
    assert coordinator.committed == 0


@pytest.mark.parametrize("with_boundary", [False, True], ids=["direct", "dependency_boundary"])
def test_d4_bind_future_failure_neither_leaves_running_nor_releases_a_busy_permit(
    with_boundary: bool,
) -> None:
    executor = _GatedExecutor()
    store = InMemoryExternalOperationStateStore()
    boundary = _boundary(max_calls=1) if with_boundary else None
    contract = _contract(timeout_ms=5_000)
    invoker = _invoker(executor, contract=contract, boundary=boundary, store=store)
    invoker._tool_termination_port = _BindFailingPort()  # noqa: SLF001
    real_submit = invoker._execution_pool.submit  # noqa: SLF001

    def _submit_and_wait_for_start(fn: Any, *args: Any) -> Future[Any]:
        future = real_submit(fn, *args)
        assert executor.started.wait(timeout=10.0)
        return future

    invoker._execution_pool.submit = _submit_and_wait_for_start  # type: ignore[method-assign]  # noqa: SLF001
    try:
        with _side_effect_safety_governed_scope():
            with pytest.raises(ValueError, match="bind-boom"):
                invoker._execute_once(  # noqa: SLF001
                    _state_with_enforce_allow(), "agent", contract, _request(1)
                )
        assert _states(store) == [ExternalOperationPhysicalState.UNKNOWN]
        if boundary is not None:
            assert len(boundary._attempts) == 1  # noqa: SLF001
    finally:
        executor.release.set()
        invoker.close()
    if boundary is not None:
        assert boundary._attempts == {}  # noqa: SLF001


def test_d5_keyless_side_effect_failure_after_submit_is_abandoned() -> None:
    executor = _FailingAfterSubmitExecutor()
    invoker = _invoker(executor, contract=_contract(side_effects=True, timeout_ms=5_000))
    try:
        with _side_effect_safety_governed_scope():
            result = invoker.invoke(state=_state_with_enforce_allow(), agent_id="agent", request=_request(5))
    finally:
        invoker.close()

    assert executor.calls == 1
    assert result.error is not None
    assert result.error.error_code == RuntimeErrorCode.ABANDONED


@pytest.mark.parametrize("with_boundary", [False, True], ids=["direct", "dependency_boundary"])
def test_d6_close_is_bounded_when_a_tool_worker_hangs(with_boundary: bool) -> None:
    executor = _GatedExecutor()
    invoker = _invoker(executor, boundary=_boundary() if with_boundary else None)
    invoker._close_drain_timeout_seconds = 0.2  # noqa: SLF001
    _single_worker(invoker)
    state = _state_with_enforce_allow()
    with _side_effect_safety_governed_scope():
        invoker.invoke(state=state, agent_id="agent", request=_request(1))

    # Releases the worker late so that an unbounded close fails the assertion instead of hanging.
    safety = threading.Timer(5.0, executor.release.set)
    safety.start()
    try:
        started = time.monotonic()
        with pytest.raises(RuntimeToolInvokerShutdownTimeoutError):
            invoker.close()
        assert time.monotonic() - started < 3.0
    finally:
        safety.cancel()
        executor.release.set()
    invoker.close()
    assert executor.effects == [1]
