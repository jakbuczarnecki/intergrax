# © Artur Czarnecki. All rights reserved.

"""RP5-5b-6: cooperative cancellation that arrives while the caller waits is honoured in the middle failure branch.

The middle branch of ``RuntimeToolInvoker._execute_once`` (dependency boundary present) is the one entered when the
caller's wait times out, the worker is already finished and its result is a failure. Since #1795 it classifies through
``_record_physical_failure_terminal`` like the other two. Deterministic: the future is a controlled fake and the
cancellation request is raised from inside the caller's timed wait; no sleeps.
"""

from __future__ import annotations

from concurrent.futures import Future as ConcurrentFuture
from concurrent.futures import TimeoutError as FuturesTimeoutError

import pytest
from intergrax.contracts.dependency_concurrency_admission import (
    DependencyConcurrencyIdentity,
    DependencyConcurrencyKind,
    DependencyConcurrencyOverloadMode,
    DependencyConcurrencyPolicy,
)
from intergrax.contracts.external_operation_cancellation import ExternalOperationPhysicalState
from intergrax.runtime.cancellation.coordinator import CANCELLATION_REQUESTED_KEY
from intergrax.runtime.external_operations.external_operation_ownership import (
    ProcessLocalExternalOperationOwner,
)
from intergrax.runtime.external_operations.external_operation_state_store import (
    InMemoryExternalOperationStateStore,
)
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.runtime.nexus.tools.registry_tool_executor import RegistryToolExecutor
from intergrax.runtime.resilience.dependency_attempt_execution_boundary import (
    DependencyAttemptExecutionBoundary,
)
from intergrax.runtime.resilience.local_dependency_concurrency_admission import (
    LocalDependencyConcurrencyAdmission,
)
from intergrax.tools.core.contracts import ToolContract
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.registry import ToolRegistry
from pydantic import BaseModel
from testing_support.builder import canonical_governed_execution_scope, canonical_run_id_for_tests

# Loading the side-effect-safety helper module first avoids a circular import (see the C0 module).
from tests.unit.runtime.tools import test_tools_side_effect_safety as _helpers  # noqa: F401

pytestmark = [pytest.mark.unit]

_RUN_ID = canonical_run_id_for_tests("rp5-5b-6-cancel-middle")
_TOOL_ID = "rp5.cancel.middle"
_PHYS = ExternalOperationPhysicalState


class _In(BaseModel):
    value: int


class _Out(BaseModel):
    value: int


class _Handler:
    def execute(self, request: ToolExecutionRequest[_In]) -> _Out:
        return _Out(value=request.input.value)


class _State:
    tenant_id = "tenant-rp5"
    run_id = _RUN_ID
    task_id = None

    def __init__(self) -> None:
        self.metadata: dict[str, object] = {}
        self.request = type("Req", (), {"metadata": self.metadata})()


class _FailedWorkerFuture(ConcurrentFuture[_Out]):
    """Worker already failed; the caller's timed wait times out and raises the cancellation request first."""

    def __init__(self, exc: BaseException, state: _State) -> None:
        super().__init__()
        self._run_state = state
        self.timed_waits = 0
        self.set_running_or_notify_cancel()
        self.set_exception(exc)

    def result(self, timeout: float | None = None) -> _Out:
        if timeout is not None:
            self.timed_waits += 1
            self._run_state.metadata[CANCELLATION_REQUESTED_KEY] = True
            raise FuturesTimeoutError()
        return super().result(timeout)


def _boundary() -> DependencyAttemptExecutionBoundary:
    identity = DependencyConcurrencyIdentity(kind=DependencyConcurrencyKind.TOOL, value=_TOOL_ID)
    return DependencyAttemptExecutionBoundary(
        LocalDependencyConcurrencyAdmission(
            {
                identity: DependencyConcurrencyPolicy(
                    max_concurrent_calls=1,
                    overload_mode=DependencyConcurrencyOverloadMode.WAIT_WITH_TIMEOUT,
                    wait_timeout_seconds=5.0,
                ),
            }
        )
    )


def test_cancellation_raised_during_the_late_failure_branch_is_recorded_and_the_worker_error_surfaces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = InMemoryExternalOperationStateStore()
    registry = ToolRegistry()
    contract = ToolContract(
        tool_id=_TOOL_ID,
        name="rp5",
        description="",
        input_schema=_In,
        output_schema=_Out,
        error_mapping={},
        side_effects=True,
    )
    registry.register(contract, _Handler())
    boundary = _boundary()
    invoker = RuntimeToolInvoker(
        registry=registry,
        executor=RegistryToolExecutor(registry),
        external_operation_store=store,
        external_operation_owner=ProcessLocalExternalOperationOwner.mint(),
        dependency_attempt_boundary=boundary,
    )
    state = _State()
    worker_error = RuntimeError("rp5-plain-worker-failure")
    future = _FailedWorkerFuture(worker_error, state)

    def _submit(request: object, *, timeout_s: float) -> ConcurrentFuture[_Out]:
        return future

    monkeypatch.setattr(invoker, "_submit_physical_attempt", _submit)
    monkeypatch.setattr(invoker, "_require_current_attempt_authorization", lambda **_: None)
    request = ToolExecutionRequest(run_id=_RUN_ID, step_id="1", tool_id=_TOOL_ID, input=_In(value=1))
    assert CANCELLATION_REQUESTED_KEY not in state.metadata
    try:
        with canonical_governed_execution_scope(_RUN_ID):
            with pytest.raises(RuntimeError) as excinfo:
                invoker._execute_once(state, "agent", contract, request)  # type: ignore[arg-type]  # noqa: SLF001
        # The caller sees the worker's own failure, not the wait timeout and not a cancellation error.
        assert excinfo.value is worker_error
        # The middle branch was taken: exactly one timed wait, then the finished worker was read.
        assert future.timed_waits == 1
        assert state.metadata[CANCELLATION_REQUESTED_KEY] is True
        # Cancellation (not a plain failure): without a bound termination port it completes as UNKNOWN.
        assert [rec.physical_state for rec in store._records.values()] == [_PHYS.UNKNOWN]  # noqa: SLF001
        # The permit was handed back: no attempt is left on the boundary.
        assert boundary._attempts == {}  # noqa: SLF001
    finally:
        invoker.close()
        boundary.close()
