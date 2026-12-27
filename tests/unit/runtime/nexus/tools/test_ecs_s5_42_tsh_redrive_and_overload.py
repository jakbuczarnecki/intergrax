# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42-TSH (D2, D1): a failed redrive keeps UNCERTAIN; an overload refusal before any effect releases."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from intergrax.contracts.dependency_concurrency_admission import (
    DependencyConcurrencyAdmissionTimeoutError,
    DependencyConcurrencyExceededError,
)
from intergrax.contracts.external_operation_cancellation import ExternalOperationPhysicalState
from intergrax.contracts.idempotency_store import (
    ActiveInvocationClaimError,
    IdempotencyStore,
    InvocationStatus,
    InvocationUncertaintyError,
)
from intergrax.contracts.tool_execution_outcome import ToolEffectCertainty
from intergrax.runtime.external_operations import (
    sanctioned_physical_redrive_dispatch_admission,
)
from intergrax.runtime.external_operations.certified_owner_loss_composition import (
    reset_certified_owner_loss_composition_for_tests,
)
from intergrax.runtime.external_operations.external_operation_ownership import (
    ProcessLocalExternalOperationOwner,
)
from intergrax.runtime.external_operations.external_operation_state_store import (
    InMemoryExternalOperationStateStore,
)
from intergrax.runtime.external_operations.sqlite_tool_life_durable_stores import (
    SqliteToolLifeDurableStoresBundle,
)
from intergrax.runtime.external_operations.tool_external_operation_attempt import (
    ExternalOperationStartSuppressedError,
)
from intergrax.runtime.nexus.errors.error_codes import RuntimeErrorCode
from intergrax.runtime.nexus.errors.tool_scope_violation_error import ToolScopeViolationError
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.runtime.resilience.dependency_attempt_execution_boundary import (
    DependencyAttemptExecutionBoundary,
)
from intergrax.runtime.tools.idempotency_pre_effect_coordinator import (
    IdempotencyPreEffectCoordinator,
)
from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore
from intergrax.runtime.tools.sqlite_idempotency_store import SQLiteIdempotencyStore
from intergrax.tools.core.contracts import SideEffectRetrySafety, ToolRetryPolicy
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.providers.http.idempotent_post_qual import HTTP_IDEMPOTENT_POST_QUAL_TOOL_ID
from intergrax.tools.registry import ToolRegistry
from testing_support.builder import canonical_governed_execution_scope
from tests.unit.runtime.external_operations.test_tool_life_x_l3_r8_sqlite_durable_revocation_shared_store import (
    _TENANT as _REAL_TENANT,
)
from tests.unit.runtime.external_operations.test_tool_life_x_r4_f8_redrive_dispatch_adversarial import (
    _HTTP_INPUT,
    _IDEM,
    _bind_class_b_and_transfer,
)
from tests.unit.runtime.nexus.tools.test_ecs_s5_42_d6_real_redrive_admission import (
    _MAC_ENV,
    _OP,
    _RUN_ID,
    _Rig,
    _TenantState,
)
from tests.unit.runtime.nexus.tools.test_ecs_s5_42_p38_tool_outlives_invoker import _BlockingTool
from tests.unit.runtime.nexus.tools.test_ecs_s5_42_tsf_effect_certainty import (
    _KEY,
    _TENANT,
    _TOOL,
    _WAIT_S,
    _boundary,
    _call_request,
    _Executor,
    _fail_external_operation_build,
    _invoke,
)
from tests.unit.runtime.tools.test_tools_side_effect_safety import (
    _register_tool,
    _side_effect_safety_governed_scope,
    _state_with_enforce_allow,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_STORES = ["memory", "sqlite"]
_OVERLOADS = [DependencyConcurrencyExceededError, DependencyConcurrencyAdmissionTimeoutError]


def _store(kind: str, tmp_path: Path) -> IdempotencyStore:
    if kind == "sqlite":
        return SQLiteIdempotencyStore(str(tmp_path / "ledger.db"))
    return InMemoryIdempotencyStore()


def _invoker(
    executor: _Executor,
    ledger: IdempotencyStore,
    *,
    boundary: DependencyAttemptExecutionBoundary | None = None,
    retry_safe: bool = False,
    external_operations: bool = False,
) -> RuntimeToolInvoker:
    registry = ToolRegistry()
    _register_tool(
        registry,
        tool_id=_TOOL,
        side_effects=True,
        retry_policy=ToolRetryPolicy(max_attempts=2),
        side_effect_retry_safety=(
            SideEffectRetrySafety.EXPLICITLY_RETRY_SAFE if retry_safe else SideEffectRetrySafety.NOT_RETRY_SAFE
        ),
    )
    return RuntimeToolInvoker(
        registry=registry,
        executor=executor,
        pre_effect_coordinator=IdempotencyPreEffectCoordinator(idempotency_store=ledger),
        dependency_attempt_boundary=boundary,
        external_operation_store=InMemoryExternalOperationStateStore() if external_operations else None,
        external_operation_owner=ProcessLocalExternalOperationOwner.mint() if external_operations else None,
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


def _refuse_acquire(
    boundary: DependencyAttemptExecutionBoundary,
    monkeypatch: pytest.MonkeyPatch,
    overload: type[Exception],
    *,
    passing: int = 0,
) -> None:
    acquire = boundary.acquire
    calls: list[int] = []

    def _acquire(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        if len(calls) > passing:
            raise overload("overloaded")
        return acquire(*args, **kwargs)

    monkeypatch.setattr(boundary, "acquire", _acquire)


# --- D2: a redrive that fails keeps the row UNCERTAIN ---------------------------------------------


def _redrive(invoker: RuntimeToolInvoker) -> Any:
    with _side_effect_safety_governed_scope():
        return invoker.invoke_sanctioned_physical_redrive(
            state=_state_with_enforce_allow(),
            agent_id="agent",
            request=_call_request(claimed=True),
            physical_attempt_sequence=2,
            durable_operation_id="op-tsh",
        )


@pytest.fixture
def stubbed_admission(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sanctioned_physical_redrive_dispatch_admission,
        "assert_sanctioned_physical_redrive_dispatch_admitted",
        lambda *a, **k: type("Rec", (), {"worker_instance_id": "w", "ownership_epoch_fence": 1})(),
    )


_REDRIVE_FAILURES: dict[str, Exception] = {
    "infrastructure": RuntimeError("store down"),
    "timeout": TimeoutError("store slow"),
    "start_suppressed": ExternalOperationStartSuppressedError("suppressed"),
    "authorization_refusal": ToolScopeViolationError(run_id="run1", agent_id="agent", tool_id=_TOOL),
}


@pytest.mark.parametrize("failure", list(_REDRIVE_FAILURES))
@pytest.mark.parametrize("store_kind", _STORES)
def test_failed_redrive_keeps_uncertain_and_a_later_redrive_is_possible(
    store_kind: str, failure: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stubbed_admission: None
) -> None:
    executor = _Executor(RuntimeError("handler failed"))
    ledger = _store(store_kind, tmp_path)
    invoker = _invoker(executor, ledger, boundary=_boundary(), external_operations=True)
    _invoke(invoker, _call_request(claimed=True))
    assert executor.calls == 1
    assert _status(ledger) == InvocationStatus.UNCERTAIN

    error = _REDRIVE_FAILURES[failure]
    with monkeypatch.context() as broken:
        if failure == "authorization_refusal":
            # The check before the claim passes; the one inside the claimed attempt refuses.
            authorize = invoker._require_current_attempt_authorization  # noqa: SLF001
            checks: list[int] = []

            def _refuse(**kwargs: Any) -> None:
                checks.append(1)
                if len(checks) > 1:
                    raise error
                authorize(**kwargs)

            broken.setattr(invoker, "_require_current_attempt_authorization", _refuse)
        else:
            _fail_external_operation_build(invoker, broken, error)
        with pytest.raises(type(error)):
            _redrive(invoker)

    assert executor.calls == 1
    _assert_refused(invoker, ledger, executor)

    assert _redrive(invoker).success is True
    assert executor.calls == 2
    assert _status(ledger) == InvocationStatus.COMPLETED
    invoker.close()


@pytest.fixture
def real_admission(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv(_MAC_ENV, "test-mac-key-tsh-real-redrive")
    reset_certified_owner_loss_composition_for_tests()
    with canonical_governed_execution_scope(
        _RUN_ID,
        governance_tenant_id=_REAL_TENANT,
        governance_principal_id="principal-tsh-real",
    ):
        with patch("intergrax.runtime.nexus.tools.invoker.require_meaningful_side_effect_authorization"):
            yield
    reset_certified_owner_loss_composition_for_tests()


@pytest.mark.parametrize("failure", ["build", "overload"])
@pytest.mark.parametrize("store_kind", _STORES)
def test_real_admission_failed_redrive_keeps_uncertain_and_is_admitted_again(
    store_kind: str, failure: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, real_admission: None
) -> None:
    ledger = _store(store_kind, tmp_path)
    durable = SqliteToolLifeDurableStoresBundle(db_path=tmp_path / "redrive-real.db")
    rig = _Rig(ledger, durable, prepared=False)
    request = ToolExecutionRequest(
        run_id=_RUN_ID,
        step_id="step-d6-real",
        tool_id=HTTP_IDEMPOTENT_POST_QUAL_TOOL_ID,
        input=_HTTP_INPUT,
        idempotency_key=_IDEM,
    )
    try:
        first = _BlockingTool(rig.release, ("raise",))
        rig.invoker(first).invoke(state=_TenantState(), agent_id="d6-real-agent", request=request)
        assert first.calls == 1
        assert ledger.get_status(_REAL_TENANT, _IDEM) == InvocationStatus.UNCERTAIN

        _bind_class_b_and_transfer(durable, op_id=_OP)
        second = _BlockingTool(rig.release, ("raise",))
        invoker = rig.invoker(second)
        with monkeypatch.context() as broken:
            if failure == "build":
                _fail_external_operation_build(invoker, broken, RuntimeError("store down"))
            else:
                # Overload is refused after the external operation was prepared, before anything was submitted.
                boundary = _boundary()
                _refuse_acquire(boundary, broken, DependencyConcurrencyExceededError)
                broken.setattr(invoker, "_dependency_attempt_boundary", boundary)
            with pytest.raises((RuntimeError, DependencyConcurrencyExceededError)):
                rig.redrive(invoker)

        assert second.calls == 0
        assert rig.record().physical_state is ExternalOperationPhysicalState.NOT_STARTED
        assert ledger.get_status(_REAL_TENANT, _IDEM) == InvocationStatus.UNCERTAIN
        with pytest.raises(InvocationUncertaintyError):
            rig.invoker(second).invoke(state=_TenantState(), agent_id="d6-real-agent", request=request)
        assert second.calls == 0

        # The real admission and reconcile accept the next redrive; it reaches the handler.
        with pytest.raises(RuntimeError, match="transient backend failure"):
            rig.redrive(invoker)
        assert second.calls == 1
        assert ledger.get_status(_REAL_TENANT, _IDEM) == InvocationStatus.UNCERTAIN
    finally:
        rig.teardown()


# --- D1: an overload refusal with nothing admitted or submitted releases the claim ----------------


@pytest.mark.parametrize("external_operations", [False, True], ids=["no_op_store", "op_store"])
@pytest.mark.parametrize("overload", _OVERLOADS, ids=lambda error: error.__name__)
@pytest.mark.parametrize("store_kind", _STORES)
def test_overload_refusal_releases_and_the_same_key_runs_once(
    store_kind: str,
    overload: type[Exception],
    external_operations: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor = _Executor()
    ledger = _store(store_kind, tmp_path)
    boundary = _boundary()
    invoker = _invoker(executor, ledger, boundary=boundary, external_operations=external_operations)

    with monkeypatch.context() as overloaded:
        _refuse_acquire(boundary, overloaded, overload)
        refused = _invoke(invoker, _call_request(claimed=True))

    assert refused.success is False
    assert refused.error.error_code == RuntimeErrorCode.DEPENDENCY_ERROR
    assert refused.effect_certainty is ToolEffectCertainty.NOT_STARTED
    assert executor.calls == 0
    assert _status(ledger) is None

    first = _invoke(invoker, _call_request(claimed=True))
    second = _invoke(invoker, _call_request(claimed=True))

    assert first.success is True
    assert second.output == first.output
    assert executor.calls == 1
    assert _status(ledger) == InvocationStatus.COMPLETED
    invoker.close()


@pytest.mark.parametrize("overload", _OVERLOADS, ids=lambda error: error.__name__)
@pytest.mark.parametrize("store_kind", _STORES)
def test_concurrent_callers_after_an_overload_release_run_the_handler_once(
    store_kind: str, overload: type[Exception], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered = threading.Event()
    release = threading.Event()

    class _Blocking(_Executor):
        def execute(self, request: Any) -> Any:
            entered.set()
            release.wait(_WAIT_S)
            return super().execute(request)

    executor = _Blocking()
    ledger = _store(store_kind, tmp_path)
    boundary = _boundary()
    invoker = _invoker(executor, ledger, boundary=boundary)
    with monkeypatch.context() as overloaded:
        _refuse_acquire(boundary, overloaded, overload)
        assert _invoke(invoker, _call_request(claimed=True)).success is False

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


@pytest.mark.parametrize("overload", _OVERLOADS, ids=lambda error: error.__name__)
@pytest.mark.parametrize("store_kind", _STORES)
def test_overload_refusal_after_a_submitted_attempt_is_not_released(
    store_kind: str, overload: type[Exception], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = _Executor(RuntimeError("retryable"))
    ledger = _store(store_kind, tmp_path)
    boundary = _boundary()
    invoker = _invoker(executor, ledger, boundary=boundary, retry_safe=True)

    with monkeypatch.context() as overloaded:
        _refuse_acquire(boundary, overloaded, overload, passing=1)
        result = _invoke(invoker, _call_request(claimed=True))

    assert result.effect_certainty is ToolEffectCertainty.UNCERTAIN
    assert executor.calls == 1
    _assert_refused(invoker, ledger, executor)
    invoker.close()


@pytest.mark.parametrize("overload", _OVERLOADS, ids=lambda error: error.__name__)
@pytest.mark.parametrize("store_kind", _STORES)
def test_overload_refusal_after_an_admission_in_doubt_is_not_released(
    store_kind: str, overload: type[Exception], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = _Executor()
    ledger = _store(store_kind, tmp_path)
    boundary = _boundary()
    invoker = _invoker(executor, ledger, boundary=boundary, retry_safe=True)
    coordinator = invoker._pre_effect_coordinator  # noqa: SLF001
    admit = coordinator.admit_external_effect_may_have_started

    def _persist_and_raise(**kwargs: Any) -> None:
        admit(**kwargs)
        raise RuntimeError("write failed")

    with monkeypatch.context() as broken:
        broken.setattr(coordinator, "admit_external_effect_may_have_started", _persist_and_raise)
        _refuse_acquire(boundary, broken, overload, passing=1)
        result = _invoke(invoker, _call_request(claimed=True))

    assert result.effect_certainty is ToolEffectCertainty.UNCERTAIN
    assert executor.calls == 0
    _assert_refused(invoker, ledger, executor)
    invoker.close()
