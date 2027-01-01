# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42-TSG (TSD-4..7): a claim that provably had no effect is released; one in doubt stays UNCERTAIN."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from intergrax.contracts.idempotency_store import (
    ActiveInvocationClaimError,
    IdempotencyStore,
    InvocationStatus,
    InvocationUncertaintyError,
)
from intergrax.contracts.lease_claim import StaleClaimError
from intergrax.contracts.tool_execution_outcome import ToolEffectCertainty
from intergrax.runtime.agent_governance.errors import (
    ToolGovernanceApprovalRequiredError,
    ToolGovernanceDeniedError,
)
from intergrax.runtime.external_operations import (
    sanctioned_physical_redrive_dispatch_admission,
)
from intergrax.runtime.external_operations.external_operation_ownership import (
    ProcessLocalExternalOperationOwner,
)
from intergrax.runtime.external_operations.external_operation_state_store import (
    InMemoryExternalOperationStateStore,
)
from intergrax.runtime.external_operations.tool_external_operation_attempt import (
    ExternalOperationStartSuppressedError,
)
from intergrax.runtime.nexus.errors.declarative_policy_violation_error import (
    DeclarativePolicyHitlRequiredError,
    DeclarativePolicyViolationError,
)
from intergrax.runtime.nexus.errors.error_codes import RuntimeErrorCode
from intergrax.runtime.nexus.errors.tool_scope_violation_error import ToolScopeViolationError
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.runtime.policy.side_effect_authorization_errors import (
    MeaningfulSideEffectAuthorizationRequiredError,
    SideEffectAuthorizationFailureReason,
)
from intergrax.runtime.resilience.dependency_attempt_execution_boundary import (
    DependencyAttemptExecutionBoundary,
)
from intergrax.runtime.sandbox.isolation_errors import (
    SandboxIsolationFailureReason,
    SandboxIsolationRequiredError,
)
from intergrax.runtime.tools.idempotency_pre_effect_coordinator import (
    IdempotencyPreEffectCoordinator,
)
from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore
from intergrax.runtime.tools.sqlite_idempotency_store import SQLiteIdempotencyStore
from intergrax.tools.core.contracts import SideEffectRetrySafety, ToolRetryPolicy
from intergrax.tools.registry import ToolRegistry
from tests.unit.runtime.nexus.tools.test_ecs_s5_42_tsf_effect_certainty import (
    _KEY,
    _TENANT,
    _TOOL,
    _WAIT_S,
    _boundary,
    _call_request,
    _Executor,
    _fail_external_operation_build,
    _FailingResolver,
    _invoke,
)
from tests.unit.runtime.tools.test_tools_side_effect_safety import (
    _register_tool,
    _side_effect_safety_governed_scope,
    _state_with_enforce_allow,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_STORES = ["memory", "sqlite"]


def _store(kind: str, tmp_path: Path) -> IdempotencyStore:
    if kind == "sqlite":
        return SQLiteIdempotencyStore(str(tmp_path / "ledger.db"))
    return InMemoryIdempotencyStore()


def _invoker(
    executor: _Executor,
    ledger: IdempotencyStore | None,
    *,
    boundary: DependencyAttemptExecutionBoundary | None = None,
    retry_safe: bool = True,
    timeout_ms: int = 30_000,
    backoff_ms: int = 0,
) -> RuntimeToolInvoker:
    registry = ToolRegistry()
    _register_tool(
        registry,
        tool_id=_TOOL,
        side_effects=True,
        retry_policy=ToolRetryPolicy(max_attempts=2, backoff_ms=backoff_ms),
        side_effect_retry_safety=(
            SideEffectRetrySafety.EXPLICITLY_RETRY_SAFE if retry_safe else SideEffectRetrySafety.NOT_RETRY_SAFE
        ),
        timeout_ms=timeout_ms,
    )
    return RuntimeToolInvoker(
        registry=registry,
        executor=executor,
        pre_effect_coordinator=None if ledger is None else IdempotencyPreEffectCoordinator(idempotency_store=ledger),
        dependency_attempt_boundary=boundary,
        invocation_wiring_resolver=_FailingResolver(),
    )


def _status(ledger: IdempotencyStore) -> InvocationStatus | None:
    return ledger.get_status(_TENANT, _KEY)


def _assert_refused(invoker: RuntimeToolInvoker, ledger: IdempotencyStore, executor: _Executor) -> None:
    calls = executor.calls
    assert _status(ledger) == InvocationStatus.UNCERTAIN
    with pytest.raises(InvocationUncertaintyError):
        _invoke(invoker, _call_request(claimed=True))
    assert executor.calls == calls
    assert _status(ledger) == InvocationStatus.UNCERTAIN


def _fail_admission_write(
    invoker: RuntimeToolInvoker, monkeypatch: pytest.MonkeyPatch, error: BaseException, *, persist: bool = True
) -> None:
    coordinator = invoker._pre_effect_coordinator  # noqa: SLF001
    original = coordinator.admit_external_effect_may_have_started

    def _admit(**kwargs: Any) -> None:
        if persist:
            original(**kwargs)
        raise error

    monkeypatch.setattr(coordinator, "admit_external_effect_may_have_started", _admit)


# --- TSD-4: a failure before anything was admitted or submitted releases the claim ---------------


@pytest.mark.parametrize("with_boundary", [False, True], ids=["direct", "boundary"])
@pytest.mark.parametrize("store_kind", _STORES)
@pytest.mark.parametrize("failure", ["wiring", "external_operation", "external_operation_timeout"])
def test_early_failure_releases_and_the_same_key_runs_once(
    failure: str, store_kind: str, with_boundary: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = _Executor()
    ledger = _store(store_kind, tmp_path)
    invoker = _invoker(executor, ledger, boundary=_boundary() if with_boundary else None)
    if failure != "wiring":
        error = TimeoutError("store slow") if failure.endswith("timeout") else RuntimeError("store down")
        _fail_external_operation_build(invoker, monkeypatch, error)

    failed = _invoke(invoker, _call_request(claimed=True, wiring=failure == "wiring"))

    assert failed.success is False
    assert failed.effect_certainty is ToolEffectCertainty.NOT_STARTED
    assert executor.calls == 0
    assert _status(ledger) is None

    monkeypatch.undo()
    first = _invoke(invoker, _call_request(claimed=True))
    second = _invoke(invoker, _call_request(claimed=True))

    assert first.success is True
    assert second.success is True
    assert second.output == first.output
    assert executor.calls == 1
    assert _status(ledger) == InvocationStatus.COMPLETED
    invoker.close()


@pytest.mark.parametrize("store_kind", _STORES)
def test_early_timeout_of_a_not_retry_safe_claimed_write_releases(
    store_kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = _Executor()
    ledger = _store(store_kind, tmp_path)
    invoker = _invoker(executor, ledger, retry_safe=False)
    _fail_external_operation_build(invoker, monkeypatch, TimeoutError("store slow"))

    result = _invoke(invoker, _call_request(claimed=True))

    assert result.error.error_code == RuntimeErrorCode.TIMEOUT
    assert result.effect_certainty is ToolEffectCertainty.NOT_STARTED
    assert _status(ledger) is None
    invoker.close()


@pytest.mark.parametrize("store_kind", _STORES)
def test_escaping_error_before_admission_releases(
    store_kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = _Executor()
    ledger = _store(store_kind, tmp_path)
    invoker = _invoker(executor, ledger)

    def _explode(**kwargs: Any) -> None:
        raise LookupError("escapes")

    monkeypatch.setattr(invoker, "_emit_tool_invocation_start_non_blocking", _explode)

    with pytest.raises(LookupError, match="escapes"):
        _invoke(invoker, _call_request(claimed=True))

    assert _status(ledger) is None
    monkeypatch.undo()
    assert _invoke(invoker, _call_request(claimed=True)).success is True
    assert executor.calls == 1
    invoker.close()


@pytest.mark.parametrize("store_kind", _STORES)
def test_concurrent_callers_after_a_release_run_the_handler_once(
    store_kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered = threading.Event()
    release = threading.Event()

    class _BlockingExecutor(_Executor):
        def execute(self, request: Any) -> Any:
            entered.set()
            release.wait(_WAIT_S)
            return super().execute(request)

    executor = _BlockingExecutor()
    ledger = _store(store_kind, tmp_path)
    invoker = _invoker(executor, ledger)
    _fail_external_operation_build(invoker, monkeypatch, RuntimeError("store down"))
    assert _invoke(invoker, _call_request(claimed=True)).success is False
    monkeypatch.undo()

    with ThreadPoolExecutor(max_workers=1) as callers:
        running = callers.submit(_invoke, invoker, _call_request(claimed=True))
        try:
            assert entered.wait(_WAIT_S)
            with pytest.raises((ActiveInvocationClaimError, InvocationUncertaintyError)):
                _invoke(invoker, _call_request(claimed=True))
        finally:
            release.set()
        assert running.result(_WAIT_S).success is True

    assert executor.calls == 1
    invoker.close()


# --- never released once anything was admitted or submitted --------------------------------------


@pytest.mark.parametrize("store_kind", _STORES)
def test_early_failure_after_a_submitted_attempt_is_not_released(
    store_kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = _Executor(RuntimeError("retryable"))
    ledger = _store(store_kind, tmp_path)
    invoker = _invoker(executor, ledger)
    _fail_external_operation_build(invoker, monkeypatch, RuntimeError("store down"), from_attempt=2)

    result = _invoke(invoker, _call_request(claimed=True))

    assert result.effect_certainty is ToolEffectCertainty.UNCERTAIN
    monkeypatch.undo()
    _assert_refused(invoker, ledger, executor)
    invoker.close()


@pytest.mark.parametrize("persist", [True, False], ids=["persisted", "not_persisted"])
@pytest.mark.parametrize("store_kind", _STORES)
def test_failing_admission_write_is_not_released(
    store_kind: str, persist: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = _Executor()
    ledger = _store(store_kind, tmp_path)
    invoker = _invoker(executor, ledger)
    _fail_admission_write(invoker, monkeypatch, RuntimeError("write failed"), persist=persist)

    result = _invoke(invoker, _call_request(claimed=True))

    assert result.effect_certainty is ToolEffectCertainty.UNCERTAIN
    monkeypatch.undo()
    _assert_refused(invoker, ledger, executor)
    invoker.close()


@pytest.mark.parametrize("store_kind", _STORES)
def test_failing_submit_is_not_released(store_kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    executor = _Executor()
    ledger = _store(store_kind, tmp_path)
    invoker = _invoker(executor, ledger)

    def _submit(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(invoker._execution_pool, "submit", _submit)  # noqa: SLF001

    result = _invoke(invoker, _call_request(claimed=True))

    assert result.success is False
    monkeypatch.undo()
    _assert_refused(invoker, ledger, executor)
    invoker.close()


# --- TSD-7: the raise paths count an admission in doubt ------------------------------------------


@pytest.mark.parametrize("store_kind", _STORES)
def test_raise_after_a_persisted_and_raised_admission_stays_uncertain(
    store_kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = _Executor()
    ledger = _store(store_kind, tmp_path)
    invoker = _invoker(executor, ledger)
    _fail_admission_write(invoker, monkeypatch, RuntimeError("write failed"))

    authorize = invoker._require_current_attempt_authorization  # noqa: SLF001
    coordinator = invoker._pre_effect_coordinator  # noqa: SLF001
    admit = coordinator.admit_external_effect_may_have_started
    admissions: list[int] = []

    def _admit(**kwargs: Any) -> None:
        admissions.append(1)
        admit(**kwargs)

    def _refuse_the_retry(**kwargs: Any) -> None:
        if admissions:
            raise PermissionError("retry refused")
        authorize(**kwargs)

    monkeypatch.setattr(coordinator, "admit_external_effect_may_have_started", _admit)
    monkeypatch.setattr(invoker, "_require_current_attempt_authorization", _refuse_the_retry)

    with pytest.raises(PermissionError, match="retry refused"):
        _invoke(invoker, _call_request(claimed=True))

    monkeypatch.undo()
    _assert_refused(invoker, ledger, executor)
    invoker.close()


# --- deliberate refusals keep their settlement ---------------------------------------------------


def _stop_before_submit(invoker: RuntimeToolInvoker, stop: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if stop == "cancel":
        monkeypatch.setattr(invoker, "_cooperative_cancellation_requested", lambda state: True)
    elif stop == "deadline":
        monkeypatch.setattr(invoker, "_physical_attempt_timeout_after_admission_seconds", lambda contract: 0.0)
    else:
        name = "_tool_result_task_cancelled" if stop == "admission_cancel" else "_tool_result_deadline_exceeded"
        denial = getattr(invoker, name)

        def _deny(**kwargs: Any) -> Any:
            if "effect_certainty" not in kwargs:
                return None  # the check before the claim passes; the one inside the attempt loop refuses
            return denial(**kwargs)

        monkeypatch.setattr(invoker, "_protected_work_admission_tool_denial", _deny)


# --- cancel and deadline before the submit release the claim; after it they never do -------------


@pytest.mark.parametrize("with_boundary", [False, True], ids=["direct", "boundary"])
@pytest.mark.parametrize("stop", ["cancel", "deadline", "admission_cancel", "admission_deadline"])
@pytest.mark.parametrize("store_kind", _STORES)
def test_cancel_or_deadline_before_submit_releases_and_the_same_key_runs(
    store_kind: str, stop: str, with_boundary: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = _Executor()
    ledger = _store(store_kind, tmp_path)
    invoker = _invoker(executor, ledger, boundary=_boundary() if with_boundary else None)
    _stop_before_submit(invoker, stop, monkeypatch)

    result = _invoke(invoker, _call_request(claimed=True))

    assert result.success is False
    assert result.effect_certainty is ToolEffectCertainty.NOT_STARTED
    assert executor.calls == 0
    assert _status(ledger) is None
    monkeypatch.undo()
    assert _invoke(invoker, _call_request(claimed=True)).success is True
    assert executor.calls == 1
    invoker.close()


@pytest.mark.parametrize("stop", ["cancel", "deadline", "backoff_cancel"])
@pytest.mark.parametrize("store_kind", _STORES)
def test_cancel_or_deadline_after_a_submitted_attempt_is_not_released(
    store_kind: str, stop: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = _Executor(RuntimeError("retryable"))
    ledger = _store(store_kind, tmp_path)
    invoker = _invoker(executor, ledger, backoff_ms=10 if stop == "backoff_cancel" else 0)
    if stop == "cancel":
        monkeypatch.setattr(invoker, "_cooperative_cancellation_requested", lambda state: executor.calls > 0)
    elif stop == "deadline":
        monkeypatch.setattr(invoker, "_remaining_parent_execution_seconds", lambda: 0.0 if executor.calls > 0 else None)
    else:
        checks: list[None] = []

        def _cancelled_during_backoff(state: Any) -> bool:
            if executor.calls == 0:
                return False
            checks.append(None)
            return len(checks) > 1  # the check at the top of the attempt passes

        monkeypatch.setattr(invoker, "_cooperative_cancellation_requested", _cancelled_during_backoff)

    result = _invoke(invoker, _call_request(claimed=True))

    assert result.success is False
    assert result.effect_certainty is ToolEffectCertainty.UNCERTAIN
    assert executor.calls == 1
    monkeypatch.undo()
    _assert_refused(invoker, ledger, executor)
    invoker.close()


# --- deliberate refusals keep their settlement ---------------------------------------------------


@pytest.mark.parametrize("stop", ["start_suppressed", "concurrency_refusal"])
def test_deliberate_refusal_before_an_attempt_stays_completed(stop: str, monkeypatch: pytest.MonkeyPatch) -> None:
    executor = _Executor()
    ledger = InMemoryIdempotencyStore()
    boundary = _boundary(admitted=0) if stop == "concurrency_refusal" else None
    invoker = _invoker(executor, ledger, boundary=boundary)
    if stop == "start_suppressed":
        # A suppressed start can come from an operation of this step that is still in doubt: no release.
        _fail_external_operation_build(invoker, monkeypatch, ExternalOperationStartSuppressedError("suppressed"))

    result = _invoke(invoker, _call_request(claimed=True))

    assert result.success is False
    assert result.effect_certainty is ToolEffectCertainty.NOT_STARTED
    assert executor.calls == 0
    # An overload refusal is not deliberate: with nothing admitted or submitted its claim is released.
    assert _status(ledger) == (None if stop == "concurrency_refusal" else InvocationStatus.COMPLETED)
    invoker.close()


# --- TSD-5 / TSD-6: one certainty in the timeout branch ------------------------------------------


@pytest.mark.parametrize("claimed", [False, True], ids=["unclaimed", "claimed"])
def test_timeout_before_admission_and_submit_is_not_abandoned(claimed: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    executor = _Executor()
    invoker = _invoker(executor, InMemoryIdempotencyStore() if claimed else None, retry_safe=False)
    _fail_external_operation_build(invoker, monkeypatch, TimeoutError("store slow"))

    result = _invoke(invoker, _call_request(claimed=claimed))

    assert result.error.error_code == RuntimeErrorCode.TIMEOUT
    assert result.effect_certainty is ToolEffectCertainty.NOT_STARTED
    invoker.close()


def test_timeout_of_the_admission_write_is_abandoned(monkeypatch: pytest.MonkeyPatch) -> None:
    executor = _Executor()
    ledger = InMemoryIdempotencyStore()
    invoker = _invoker(executor, ledger, retry_safe=False)
    _fail_admission_write(invoker, monkeypatch, TimeoutError("write timed out"))

    result = _invoke(invoker, _call_request(claimed=True))

    assert result.effect_certainty is ToolEffectCertainty.UNCERTAIN
    assert result.error.error_code != RuntimeErrorCode.TIMEOUT  # the ABANDONED disposition
    monkeypatch.undo()
    _assert_refused(invoker, ledger, executor)
    invoker.close()


# --- a failing release ---------------------------------------------------------------------------


def _fail_release(invoker: RuntimeToolInvoker, monkeypatch: pytest.MonkeyPatch) -> None:
    def _abandon(**kwargs: Any) -> None:
        raise StaleClaimError("release failed")

    monkeypatch.setattr(invoker._pre_effect_coordinator, "abandon_pre_effect_with_claim", _abandon)  # noqa: SLF001


def test_failing_release_of_a_failed_result_raises_and_keeps_the_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = InMemoryIdempotencyStore()
    invoker = _invoker(_Executor(), ledger)
    _fail_external_operation_build(invoker, monkeypatch, RuntimeError("store down"))
    _fail_release(invoker, monkeypatch)

    with pytest.raises(StaleClaimError, match="release failed") as raised:
        _invoke(invoker, _call_request(claimed=True))

    assert any("store down" in note for note in raised.value.__notes__)
    assert _status(ledger) == InvocationStatus.STARTED
    invoker.close()


def test_failing_release_of_an_escaping_error_chains_it(monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = InMemoryIdempotencyStore()
    invoker = _invoker(_Executor(), ledger)

    def _explode(**kwargs: Any) -> None:
        raise LookupError("escapes")

    monkeypatch.setattr(invoker, "_emit_tool_invocation_start_non_blocking", _explode)
    _fail_release(invoker, monkeypatch)

    with pytest.raises(StaleClaimError, match="release failed") as raised:
        _invoke(invoker, _call_request(claimed=True))

    assert isinstance(raised.value.__context__, LookupError)
    assert _status(ledger) == InvocationStatus.STARTED
    invoker.close()


# --- deliberate refusals that escape as exceptions keep their settlement -------------------------

_IDS: dict[str, Any] = {"run_id": "run1", "agent_id": "agent", "tool_id": _TOOL}
_REFUSALS: list[Exception] = [
    ToolScopeViolationError(**_IDS),
    ToolGovernanceDeniedError(**_IDS, capability="c", reason="no", policy_results=()),
    ToolGovernanceApprovalRequiredError(**_IDS, capability="c", approval_id="a", reason="ask", policy_results=()),
    DeclarativePolicyViolationError(**_IDS, matched_rule_ids=(), reasons=()),
    DeclarativePolicyHitlRequiredError(**_IDS, matched_rule_ids=(), reasons=()),
    MeaningfulSideEffectAuthorizationRequiredError(**_IDS, reason=next(iter(SideEffectAuthorizationFailureReason))),
    SandboxIsolationRequiredError(**_IDS, reason=next(iter(SandboxIsolationFailureReason))),
]


def _refuse_from_the_second_check(
    invoker: RuntimeToolInvoker, monkeypatch: pytest.MonkeyPatch, error: Exception, *, passing: int = 1
) -> None:
    authorize = invoker._require_current_attempt_authorization  # noqa: SLF001
    checks: list[int] = []

    def _authorize(**kwargs: Any) -> None:
        checks.append(1)
        if len(checks) > passing:
            raise error
        authorize(**kwargs)

    monkeypatch.setattr(invoker, "_require_current_attempt_authorization", _authorize)


@pytest.mark.parametrize("error", _REFUSALS, ids=lambda error: type(error).__name__)
def test_escaping_authorization_refusal_keeps_the_claim(error: Exception, monkeypatch: pytest.MonkeyPatch) -> None:
    # Attempt 1 fails before admission; the authorization of the retry refuses and escapes.
    executor = _Executor()
    ledger = InMemoryIdempotencyStore()
    invoker = _invoker(executor, ledger)
    _fail_external_operation_build(invoker, monkeypatch, RuntimeError("store down"))
    _refuse_from_the_second_check(invoker, monkeypatch, error)

    with pytest.raises(type(error)):
        _invoke(invoker, _call_request(claimed=True))

    assert _status(ledger) == InvocationStatus.COMPLETED
    assert executor.calls == 0
    invoker.close()


def test_escaping_authorization_infrastructure_error_releases(monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = InMemoryIdempotencyStore()
    invoker = _invoker(_Executor(), ledger)
    _fail_external_operation_build(invoker, monkeypatch, RuntimeError("store down"))
    _refuse_from_the_second_check(invoker, monkeypatch, ConnectionError("governance store down"))

    with pytest.raises(ConnectionError):
        _invoke(invoker, _call_request(claimed=True))

    assert _status(ledger) is None
    invoker.close()


def test_authorization_refusal_returned_by_the_tail_keeps_the_claim(monkeypatch: pytest.MonkeyPatch) -> None:
    # With a dependency boundary the refusal is raised inside the attempt and ends as a returned failure.
    executor = _Executor()
    ledger = InMemoryIdempotencyStore()
    invoker = _invoker(executor, ledger, boundary=_boundary())
    authorize = invoker._require_current_attempt_authorization  # noqa: SLF001
    acquired = invoker._dependency_attempt_boundary  # noqa: SLF001

    def _authorize(**kwargs: Any) -> None:
        if acquired.acquired >= 2:
            raise ToolScopeViolationError(**_IDS)
        authorize(**kwargs)

    monkeypatch.setattr(invoker, "_require_current_attempt_authorization", _authorize)
    build = invoker._build_tool_external_operation_attempt  # noqa: SLF001

    def _build(*args: Any, **kwargs: Any) -> Any:
        if kwargs["physical_attempt_sequence"] == 1:
            acquired.acquired += 1
            raise RuntimeError("store down")
        return build(*args, **kwargs)

    monkeypatch.setattr(invoker, "_build_tool_external_operation_attempt", _build)

    result = _invoke(invoker, _call_request(claimed=True))

    assert result.success is False
    assert "ToolScopeViolationError" in result.error.error_message
    assert executor.calls == 0
    assert _status(ledger) == InvocationStatus.COMPLETED
    invoker.close()


@pytest.mark.parametrize("store_kind", _STORES)
def test_lease_refusal_of_the_admission_is_not_released(
    store_kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = _Executor()
    ledger = _store(store_kind, tmp_path)
    invoker = _invoker(executor, ledger)
    released: list[int] = []
    _fail_admission_write(invoker, monkeypatch, StaleClaimError("fenced out"), persist=False)
    monkeypatch.setattr(
        invoker._pre_effect_coordinator,  # noqa: SLF001
        "abandon_pre_effect_with_claim",
        lambda **kwargs: released.append(1),
    )

    result = _invoke(invoker, _call_request(claimed=True))

    assert result.success is False
    assert released == []
    assert _status(ledger) == InvocationStatus.UNCERTAIN
    assert executor.calls == 0
    invoker.close()


def test_closed_dependency_boundary_returns_a_result_and_releases() -> None:
    # A closed invoker does not escape as an exception: the refused acquire ends in the returned failure.
    executor = _Executor()
    ledger = InMemoryIdempotencyStore()
    boundary = _boundary()
    invoker = _invoker(executor, ledger, boundary=boundary)
    boundary.begin_shutdown()

    result = _invoke(invoker, _call_request(claimed=True))

    assert result.success is False
    assert "DependencyAttemptExecutionBoundaryClosedError" in result.error.error_message
    assert result.effect_certainty is ToolEffectCertainty.NOT_STARTED
    assert _status(ledger) is None
    invoker.close()


def test_closed_pool_after_admission_returns_a_result_and_stays_uncertain() -> None:
    executor = _Executor()
    ledger = InMemoryIdempotencyStore()
    invoker = _invoker(executor, ledger)
    invoker.close()

    result = _invoke(invoker, _call_request(claimed=True))

    assert result.success is False
    assert executor.calls == 0
    assert _status(ledger) == InvocationStatus.UNCERTAIN


# --- the sanctioned redrive never releases -------------------------------------------------------


def _redrivable(
    executor: _Executor, ledger: InMemoryIdempotencyStore, monkeypatch: pytest.MonkeyPatch
) -> RuntimeToolInvoker:
    invoker = _invoker(executor, ledger)
    invoker._external_operation_store = InMemoryExternalOperationStateStore()  # noqa: SLF001
    invoker._external_operation_owner = ProcessLocalExternalOperationOwner.mint()  # noqa: SLF001
    monkeypatch.setattr(
        sanctioned_physical_redrive_dispatch_admission,
        "assert_sanctioned_physical_redrive_dispatch_admitted",
        lambda *a, **k: type("Rec", (), {"worker_instance_id": "w", "ownership_epoch_fence": 1})(),
    )
    return invoker


def _redrive(invoker: RuntimeToolInvoker) -> Any:
    with _side_effect_safety_governed_scope():
        return invoker.invoke_sanctioned_physical_redrive(
            state=_state_with_enforce_allow(),
            agent_id="agent",
            request=_call_request(claimed=True),
            physical_attempt_sequence=2,
            durable_operation_id="op-tsg",
        )


def test_escaping_early_error_in_the_redrive_releases_no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    executor = _Executor()
    ledger = InMemoryIdempotencyStore()
    invoker = _redrivable(executor, ledger, monkeypatch)
    _fail_external_operation_build(invoker, monkeypatch, RuntimeError("store down"))

    with pytest.raises(RuntimeError, match="store down"):
        _redrive(invoker)

    monkeypatch.undo()
    _assert_refused(invoker, ledger, executor)
    invoker.close()


def test_redrive_persisted_and_raised_admission_stays_uncertain(monkeypatch: pytest.MonkeyPatch) -> None:
    executor = _Executor()
    ledger = InMemoryIdempotencyStore()
    invoker = _redrivable(executor, ledger, monkeypatch)
    _fail_admission_write(invoker, monkeypatch, RuntimeError("write failed"))

    with pytest.raises(RuntimeError, match="write failed"):
        _redrive(invoker)

    monkeypatch.undo()
    _assert_refused(invoker, ledger, executor)
    invoker.close()
