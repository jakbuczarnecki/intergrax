# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42-TSF (TSD-1, TSD-3): NOT_STARTED exactly when no attempt was durably admitted or submitted."""

from __future__ import annotations

import dataclasses
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from intergrax.contracts.dependency_concurrency_admission import (
    DependencyConcurrencyExceededError,
    DependencyConcurrencyIdentity,
    DependencyConcurrencyKind,
    DependencyConcurrencyOverloadMode,
    DependencyConcurrencyPolicy,
)
from intergrax.contracts.idempotency_store import InvocationStatus, InvocationUncertaintyError
from intergrax.contracts.tool_execution_outcome import ToolEffectCertainty
from intergrax.contracts.tools.tool_invocation_wiring_resolution import ToolInvocationContext
from intergrax.runtime.external_operations.tool_external_operation_attempt import (
    ExternalOperationStartSuppressedError,
)
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.runtime.resilience.dependency_attempt_execution_boundary import (
    DependencyAttemptExecutionBoundary,
)
from intergrax.runtime.resilience.local_dependency_concurrency_admission import (
    LocalDependencyConcurrencyAdmission,
)
from intergrax.runtime.tools.idempotency_pre_effect_coordinator import (
    IdempotencyPreEffectCoordinator,
)
from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore
from intergrax.tools.core.contracts import SideEffectRetrySafety, ToolRetryPolicy
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.invocation_wiring import ToolWiringResolutionError
from intergrax.tools.registry import ToolRegistry
from tests.unit.runtime.tools.test_tools_side_effect_safety import (
    ValueInput,
    ValueOutput,
    _register_tool,
    _request,
    _side_effect_safety_governed_scope,
    _state_with_enforce_allow,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_TOOL = "tool_a"
_TENANT = "tenant_test"
_KEY = "tsf-key"
_WAIT_S = 10.0


class _Executor:
    """Counts handler entries; raises ``errors`` in order, then succeeds."""

    def __init__(self, *errors: BaseException) -> None:
        self.calls = 0
        self._errors = list(errors)

    def execute(self, request: ToolExecutionRequest[ValueInput]) -> ValueOutput:
        self.calls += 1
        if self._errors:
            raise self._errors.pop(0)
        return ValueOutput(result=request.input.value)


class _FailingResolver:
    def resolve(self, **kwargs: Any) -> Any:
        raise LookupError("no wiring")


class _OneSlotBoundary(DependencyAttemptExecutionBoundary):
    """Admits ``admitted`` attempts, then refuses on concurrency."""

    admitted = 1_000
    acquired = 0

    def acquire(self, *args: Any, **kwargs: Any) -> Any:
        if self.acquired >= self.admitted:
            raise DependencyConcurrencyExceededError("no slot")
        self.acquired += 1
        return super().acquire(*args, **kwargs)


def _boundary(admitted: int = 1_000) -> _OneSlotBoundary:
    identity = DependencyConcurrencyIdentity(kind=DependencyConcurrencyKind.TOOL, value=_TOOL)
    boundary = _OneSlotBoundary(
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
    boundary.admitted = admitted
    return boundary


def _invoker(
    executor: _Executor,
    *,
    claimed: bool,
    boundary: DependencyAttemptExecutionBoundary | None = None,
    side_effects: bool | None = None,
    timeout_ms: int = 30_000,
) -> tuple[RuntimeToolInvoker, InMemoryIdempotencyStore]:
    registry = ToolRegistry()
    _register_tool(
        registry,
        tool_id=_TOOL,
        side_effects=claimed if side_effects is None else side_effects,
        retry_policy=ToolRetryPolicy(max_attempts=2),
        side_effect_retry_safety=SideEffectRetrySafety.EXPLICITLY_RETRY_SAFE,
        timeout_ms=timeout_ms,
    )
    ledger = InMemoryIdempotencyStore()
    invoker = RuntimeToolInvoker(
        registry=registry,
        executor=executor,
        pre_effect_coordinator=IdempotencyPreEffectCoordinator(idempotency_store=ledger) if claimed else None,
        dependency_attempt_boundary=boundary,
        invocation_wiring_resolver=_FailingResolver(),
    )
    return invoker, ledger


def _call_request(*, claimed: bool, wiring: bool = False) -> ToolExecutionRequest[ValueInput]:
    request = _request(tool_id=_TOOL, key=_KEY)
    if not claimed:
        request = dataclasses.replace(request, idempotency_key=None)
    if wiring:
        context = ToolInvocationContext(run_id="run1", step_id="step1", tool_id=_TOOL, wiring_resolver=object())
        request = dataclasses.replace(request, invocation_context=context)
    return request


def _invoke(invoker: RuntimeToolInvoker, request: ToolExecutionRequest[ValueInput], state: Any = None) -> Any:
    with _side_effect_safety_governed_scope():
        return invoker.invoke(state=state or _state_with_enforce_allow(), agent_id="agent", request=request)


def _fail_external_operation_build(
    invoker: RuntimeToolInvoker,
    monkeypatch: pytest.MonkeyPatch,
    error: BaseException,
    *,
    from_attempt: int = 1,
) -> None:
    original = invoker._build_tool_external_operation_attempt  # noqa: SLF001

    def _build(*args: Any, **kwargs: Any) -> Any:
        if kwargs["physical_attempt_sequence"] >= from_attempt:
            raise error
        return original(*args, **kwargs)

    monkeypatch.setattr(invoker, "_build_tool_external_operation_attempt", _build)


def _arrange_early_failure(
    failure: str,
    invoker: RuntimeToolInvoker,
    monkeypatch: pytest.MonkeyPatch,
    *,
    from_attempt: int = 1,
) -> None:
    if failure == "external_operation":
        _fail_external_operation_build(invoker, monkeypatch, RuntimeError("store down"), from_attempt=from_attempt)
    elif failure == "external_operation_timeout":
        _fail_external_operation_build(invoker, monkeypatch, TimeoutError("store slow"), from_attempt=from_attempt)


def _assert_uncertain_and_refused(
    invoker: RuntimeToolInvoker,
    ledger: InMemoryIdempotencyStore,
    executor: _Executor,
    request: ToolExecutionRequest[ValueInput],
) -> None:
    calls = executor.calls
    assert ledger.get_status(_TENANT, _KEY) == InvocationStatus.UNCERTAIN
    with pytest.raises(InvocationUncertaintyError):
        _invoke(invoker, request)
    assert executor.calls == calls
    assert ledger.get_status(_TENANT, _KEY) == InvocationStatus.UNCERTAIN


_FAILURES = ["wiring", "external_operation", "external_operation_timeout"]


@pytest.mark.parametrize("with_boundary", [False, True], ids=["direct", "boundary"])
@pytest.mark.parametrize("claimed", [False, True], ids=["unclaimed", "claimed"])
@pytest.mark.parametrize("failure", _FAILURES)
def test_failure_before_admission_and_submit_is_not_started(
    failure: str, claimed: bool, with_boundary: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = _Executor()
    invoker, ledger = _invoker(executor, claimed=claimed, boundary=_boundary() if with_boundary else None)
    _arrange_early_failure(failure, invoker, monkeypatch)
    request = _call_request(claimed=claimed, wiring=failure == "wiring")

    result = _invoke(invoker, request)

    assert result.success is False
    assert executor.calls == 0
    assert result.effect_certainty is ToolEffectCertainty.NOT_STARTED
    if claimed:
        # A safe terminal: the same key is not refused; the ledger replays the stored failure.
        assert ledger.get_status(_TENANT, _KEY) == InvocationStatus.COMPLETED
        assert _invoke(invoker, request) == result
        assert executor.calls == 0
    invoker.close()


@pytest.mark.parametrize("claimed", [False, True], ids=["unclaimed", "claimed"])
def test_wiring_error_raised_by_a_handler_stays_uncertain(claimed: bool) -> None:
    executor = _Executor(ToolWiringResolutionError("nested", "raised by the handler"))
    invoker, ledger = _invoker(executor, claimed=claimed)
    request = _call_request(claimed=claimed)

    result = _invoke(invoker, request)

    assert executor.calls == 1
    assert result.effect_certainty is ToolEffectCertainty.UNCERTAIN
    if claimed:
        _assert_uncertain_and_refused(invoker, ledger, executor, request)
    invoker.close()


@pytest.mark.parametrize("claimed", [False, True], ids=["unclaimed", "claimed"])
@pytest.mark.parametrize("failure", _FAILURES)
def test_early_failure_after_a_submitted_attempt_stays_uncertain(
    failure: str, claimed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = _Executor(RuntimeError("retryable"))
    invoker, ledger = _invoker(executor, claimed=claimed)
    request = _call_request(claimed=claimed, wiring=failure == "wiring")
    if failure == "wiring":
        original = invoker._apply_invocation_wiring  # noqa: SLF001
        # The first attempt resolves, the retry meets the failing resolver.
        monkeypatch.setattr(
            invoker,
            "_apply_invocation_wiring",
            lambda *, contract, request: original(contract=contract, request=request) if executor.calls else request,
        )
    _arrange_early_failure(failure, invoker, monkeypatch, from_attempt=2)

    result = _invoke(invoker, request)

    assert executor.calls == 1
    assert result.success is False
    assert result.effect_certainty is ToolEffectCertainty.UNCERTAIN
    if claimed:
        _assert_uncertain_and_refused(invoker, ledger, executor, request)
    invoker.close()


@pytest.mark.parametrize("with_boundary", [False, True], ids=["direct", "boundary"])
@pytest.mark.parametrize("claimed", [False, True], ids=["unclaimed", "claimed"])
def test_queued_call_that_never_ran_stays_uncertain(claimed: bool, with_boundary: bool) -> None:
    executor = _Executor()
    invoker, ledger = _invoker(
        executor, claimed=claimed, boundary=_boundary() if with_boundary else None, timeout_ms=50
    )
    invoker._execution_pool.shutdown(wait=True)  # noqa: SLF001
    invoker._execution_pool = ThreadPoolExecutor(max_workers=1)  # noqa: SLF001
    release = threading.Event()
    invoker._execution_pool.submit(release.wait, _WAIT_S)  # noqa: SLF001
    request = _call_request(claimed=claimed)
    try:
        result = _invoke(invoker, request)
    finally:
        release.set()

    assert result.success is False
    assert result.effect_certainty is ToolEffectCertainty.UNCERTAIN
    if claimed:
        _assert_uncertain_and_refused(invoker, ledger, executor, request)
    invoker.close()
    assert executor.calls == 0


@pytest.mark.parametrize("with_boundary", [False, True], ids=["direct", "boundary"])
@pytest.mark.parametrize("claimed", [False, True], ids=["unclaimed", "claimed"])
def test_submit_that_raises_on_an_open_pool_stays_uncertain(
    claimed: bool, with_boundary: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A pool may queue the work and then fail (thread start), so a raising submit proves nothing.
    executor = _Executor()
    invoker, _ledger = _invoker(executor, claimed=claimed, boundary=_boundary() if with_boundary else None)

    def _submit(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(invoker._execution_pool, "submit", _submit)  # noqa: SLF001

    result = _invoke(invoker, _call_request(claimed=claimed))

    assert result.success is False
    assert result.effect_certainty is ToolEffectCertainty.UNCERTAIN
    monkeypatch.undo()
    invoker.close()


@pytest.mark.parametrize("error", [TimeoutError("write timed out"), RuntimeError("write failed")], ids=repr)
def test_admission_write_in_doubt_is_uncertain(error: Exception, monkeypatch: pytest.MonkeyPatch) -> None:
    executor = _Executor()
    invoker, ledger = _invoker(executor, claimed=True)
    coordinator = invoker._pre_effect_coordinator  # noqa: SLF001

    def _admit(**kwargs: Any) -> None:
        raise error

    monkeypatch.setattr(coordinator, "admit_external_effect_may_have_started", _admit)
    request = _call_request(claimed=True)

    result = _invoke(invoker, request)

    assert executor.calls == 0
    assert result.effect_certainty is ToolEffectCertainty.UNCERTAIN
    _assert_uncertain_and_refused(invoker, ledger, executor, request)
    invoker.close()


def test_attempt_admitted_but_not_submitted_then_cancelled_is_uncertain(monkeypatch: pytest.MonkeyPatch) -> None:
    executor = _Executor()
    invoker, ledger = _invoker(executor, claimed=True)
    submits: list[int] = []

    def _submit(request: Any, *, timeout_s: float) -> Any:
        submits.append(1)
        raise RuntimeError("failed between admission and pool")

    monkeypatch.setattr(invoker, "_submit_physical_attempt", _submit)
    monkeypatch.setattr(invoker, "_cooperative_cancellation_requested", lambda state: bool(submits))
    request = _call_request(claimed=True)

    result = _invoke(invoker, request)

    assert result.effect_certainty is ToolEffectCertainty.UNCERTAIN
    monkeypatch.undo()
    _assert_uncertain_and_refused(invoker, ledger, executor, request)
    invoker.close()


@pytest.mark.parametrize("stop", ["cancel", "deadline", "start_suppressed", "concurrency_refusal"])
def test_stop_after_an_entered_attempt_leaves_the_claim_uncertain(stop: str, monkeypatch: pytest.MonkeyPatch) -> None:
    executor = _Executor(RuntimeError("retryable"))
    boundary = _boundary(admitted=1) if stop == "concurrency_refusal" else None
    invoker, ledger = _invoker(executor, claimed=True, boundary=boundary)
    if stop == "cancel":
        monkeypatch.setattr(invoker, "_cooperative_cancellation_requested", lambda state: bool(executor.calls))
    elif stop == "deadline":
        monkeypatch.setattr(invoker, "_remaining_parent_execution_seconds", lambda: 0.0 if executor.calls else None)
    elif stop == "start_suppressed":
        _fail_external_operation_build(
            invoker, monkeypatch, ExternalOperationStartSuppressedError("suppressed"), from_attempt=2
        )
    request = _call_request(claimed=True)

    result = _invoke(invoker, request)

    assert executor.calls == 1
    assert result.effect_certainty is ToolEffectCertainty.UNCERTAIN
    monkeypatch.undo()
    _assert_uncertain_and_refused(invoker, ledger, executor, request)
    invoker.close()
