# © Artur Czarnecki. All rights reserved.
"""ECS-S5-42-P38: a tool thread that keeps running after the invoker returned on a timeout cannot run twice.

Traced paths (``intergrax/runtime/nexus/tools/invoker.py``):

* timeout: ``_execute_once`` raises ``FuturesTimeoutError``; ``_execute_with_policy`` answers ``UNCERTAIN``
  (``NOT_STARTED`` only when the effect boundary was never marked); ``invoke`` then calls
  ``after_external_effect``, which settles a failed ``UNCERTAIN`` result with ``mark_uncertain_with_claim``.
* a timeout is never retried inside the same call (it returns), a plain failure before it may be.
* a ``BaseException`` while waiting (cancellation, interrupt) stops the beat and settles nothing: the row stays
  ``STARTED`` with a durable effect admission. It can never be claimed again for execution: a live lease answers
  ``BLOCKED_ACTIVE`` (reported as uncertain because the effect was admitted), an expired lease turns the row
  ``UNCERTAIN`` on the next claim.

ECS-S5-42-D6 repeats both cases for ``invoke_sanctioned_physical_redrive`` (last section of this file) at the LEDGER
layer only. That path has no retry loop and no ``_execute_with_policy``: the ``FuturesTimeoutError`` of
``_execute_once`` reaches ``on_post_claim_exception(effect_may_have_started=True)``, which settles the row
``UNCERTAIN``, and propagates. The redrive admission check and the suspended-work reconcile are REPLACED here (as in
the P37 redrive tests), so these tests show only what the ledger does with a claim on an ``UNCERTAIN`` or ``STARTED``
row. They do NOT show that a second redrive cannot run: the real reconcile deletes an ``UNCERTAIN`` row. The real
admission, coordinator and reconcile are exercised in ``test_ecs_s5_42_d6_real_redrive_admission.py``.

The tool is blocked on an event, so the timeout does not depend on timing; every test releases the thread.
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from collections.abc import Iterator
from concurrent.futures import TimeoutError as FuturesTimeoutError
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from intergrax.applications._shared.policy_wiring import wire_policy_bundle
from intergrax.applications.contracts.environment_profile import (
    ApplicationEnvironmentProfile,
    PolicyRulesProfile,
)
from intergrax.contracts.dependency_concurrency_admission import (
    DependencyConcurrencyIdentity,
    DependencyConcurrencyKind,
    DependencyConcurrencyOverloadMode,
    DependencyConcurrencyPolicy,
)
from intergrax.contracts.idempotency_store import (
    ClaimOutcome,
    IdempotencyStore,
    InvocationStatus,
    InvocationUncertaintyError,
)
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
from intergrax.runtime.resilience.dependency_attempt_execution_boundary import (
    DependencyAttemptExecutionBoundary,
)
from intergrax.runtime.resilience.local_dependency_concurrency_admission import (
    LocalDependencyConcurrencyAdmission,
)
from intergrax.runtime.tools import in_memory_idempotency_store as in_memory_module
from intergrax.runtime.tools import sqlite_idempotency_store as sqlite_module
from intergrax.runtime.tools.idempotency_pre_effect_coordinator import (
    IdempotencyPreEffectCoordinator,
    PreEffectCoordinationResult,
)
from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore
from intergrax.runtime.tools.sqlite_idempotency_store import SQLiteIdempotencyStore
from intergrax.tools.core.contracts import (
    SideEffectRetrySafety,
    ToolContract,
    ToolRetryPolicy,
)
from intergrax.tools.execution_models import ToolEffectCertainty, ToolExecutionRequest, ToolExecutionResult
from pydantic import BaseModel
from testing_support.builder import (
    canonical_governed_execution_scope,
    canonical_run_id_for_tests,
)
from tests.unit.runtime.nexus.tools.conftest import FakeRegistry

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_RUN_ID = canonical_run_id_for_tests("ecs-s5-42-p38")
_TENANT = "tenant_test"
_KEY = "p38-key"
_TOOL_ID = "p38.blocked"
_LEASE = 10
_TIMEOUT_MS = 150
_BEAT_THREAD = "intergrax-ledger-claim-heartbeat"
_SAFETY_WAIT_S = 30.0


class _In(BaseModel):
    value: int


class _Out(BaseModel):
    result: int


@contextmanager
def _scope() -> Iterator[None]:
    with canonical_governed_execution_scope(
        _RUN_ID,
        governance_tenant_id=_TENANT,
        governance_principal_id="principal-p38",
    ):
        with patch("intergrax.runtime.nexus.tools.invoker.require_meaningful_side_effect_authorization"):
            yield


@pytest.fixture(autouse=True)
def _governed() -> Iterator[None]:
    with _scope():
        yield


def _bundle() -> object:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="p38.allow")
    env.policy_rules = PolicyRulesProfile(
        inline_rules=[
            {
                "rule_id": "test.allow.all",
                "handler_id": "deny_tool",
                "resource_kind": "tool",
                "resource_id": "*",
                "action": "allow",
            }
        ],
        policy_enforcement_mode="enforce",
    )
    return wire_policy_bundle(env)


class _State:
    def __init__(self) -> None:
        self.run_id = _RUN_ID
        self.tenant_id = _TENANT
        self.declarative_hitl_grant = None
        self.request = type("Req", (), {"metadata": {}})()
        self._context = type(
            "Ctx",
            (),
            {"config": type("Cfg", (), {"policy_bundle": _bundle(), "production_mode": False})()},
        )()

    @property
    def context(self) -> object:
        return self._context

    @property
    def task_id(self) -> str | None:
        return None

    def trace_event(self, *args: object, **kwargs: object) -> None:
        del args, kwargs


def _contract(
    *,
    max_attempts: int = 1,
    safety: SideEffectRetrySafety = SideEffectRetrySafety.IDEMPOTENT,
) -> ToolContract:
    return ToolContract(
        tool_id=_TOOL_ID,
        name="blocked",
        description="",
        input_schema=_In,
        output_schema=_Out,
        error_mapping={},
        side_effects=True,
        timeout_ms=_TIMEOUT_MS,
        retry_policy=ToolRetryPolicy(max_attempts=max_attempts, backoff_ms=0),
        side_effect_retry_safety=safety,
    )


def _request() -> ToolExecutionRequest[_In]:
    return ToolExecutionRequest(
        run_id=_RUN_ID,
        step_id="step1",
        tool_id=_TOOL_ID,
        input=_In(value=1),
        idempotency_key=_KEY,
    )


# --------------------------------------------------------------------------- clock and ledger view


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

    for module in (in_memory_module, sqlite_module):
        monkeypatch.setattr(module, "datetime", _FakeDatetime)
    return fake


@pytest.fixture(params=["in_memory", "sqlite"])
def store(request: pytest.FixtureRequest, tmp_path: Path, clock: _Clock) -> IdempotencyStore:
    del clock
    if request.param == "in_memory":
        return InMemoryIdempotencyStore()
    return SQLiteIdempotencyStore(str(tmp_path / "ledger.sqlite3"))


def _rows(store: IdempotencyStore) -> list[object]:
    """Every ledger row, complete, so that any later write is visible."""
    if isinstance(store, InMemoryIdempotencyStore):
        return [
            (
                key,
                entry.status,
                entry.result,
                entry.claim,
                entry.operation_identity,
                entry.external_effect_may_have_started,
            )
            for key, entry in sorted(store._store.items())  # noqa: SLF001
        ]
    assert isinstance(store, SQLiteIdempotencyStore)
    conn = sqlite3.connect(store._db_path)  # noqa: SLF001
    try:
        return list(conn.execute("SELECT * FROM idempotency_ledger ORDER BY 1, 2").fetchall())
    finally:
        conn.close()


def _status(store: IdempotencyStore) -> InvocationStatus | None:
    return store.get_status(_TENANT, _KEY)


def _beats() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == _BEAT_THREAD and t.is_alive()]


# --------------------------------------------------------------------------- blocking tool


class _BlockingTool:
    """Executor whose chosen calls block on ``release`` after ``entered``; the others raise."""

    def __init__(self, release: threading.Event, plan: tuple[str, ...] = ("block",)) -> None:
        self.release = release
        self._plan = plan
        self._lock = threading.Lock()
        self.calls = 0
        self.in_flight = 0
        self.completed = 0
        self.entered = threading.Event()
        self.finished = threading.Event()

    def execute(self, request: ToolExecutionRequest[_In]) -> _Out:
        del request
        with self._lock:
            index = self.calls
            self.calls += 1
        if self._plan[min(index, len(self._plan) - 1)] == "raise":
            raise RuntimeError("transient backend failure")
        with self._lock:
            self.in_flight += 1
        self.entered.set()
        try:
            if not self.release.wait(_SAFETY_WAIT_S):
                raise TimeoutError("test teardown did not release the tool thread")
            return _Out(result=1)
        finally:
            with self._lock:
                self.in_flight -= 1
                self.completed += 1
            self.finished.set()


class _Rig:
    """One invoker over a shared store; every invoker is closed and every tool thread released at the end."""

    def __init__(self, store: IdempotencyStore) -> None:
        self.store = store
        self.release = threading.Event()
        self._invokers: list[RuntimeToolInvoker] = []
        self._boundaries: list[DependencyAttemptExecutionBoundary] = []

    def boundary(self) -> DependencyAttemptExecutionBoundary:
        identity = DependencyConcurrencyIdentity(kind=DependencyConcurrencyKind.TOOL, value=_TOOL_ID)
        dep = DependencyAttemptExecutionBoundary(
            LocalDependencyConcurrencyAdmission(
                {
                    identity: DependencyConcurrencyPolicy(
                        max_concurrent_calls=4,
                        overload_mode=DependencyConcurrencyOverloadMode.REJECT,
                    )
                }
            )
        )
        self._boundaries.append(dep)
        return dep

    def invoker(
        self,
        tool: _BlockingTool,
        *,
        contract: ToolContract | None = None,
        boundary: bool = False,
    ) -> RuntimeToolInvoker:
        dep = self.boundary() if boundary else None
        invoker = RuntimeToolInvoker(
            registry=FakeRegistry(contract or _contract()),
            executor=tool,
            pre_effect_coordinator=IdempotencyPreEffectCoordinator(idempotency_store=self.store, lease_seconds=_LEASE),
            dependency_attempt_boundary=dep,
        )
        self._invokers.append(invoker)
        return invoker

    def teardown(self) -> None:
        self.release.set()
        for invoker in self._invokers:
            invoker.close()
        for boundary in self._boundaries:
            boundary.close()


@pytest.fixture
def rig(store: IdempotencyStore) -> Iterator[_Rig]:
    value = _Rig(store)
    try:
        yield value
    finally:
        value.teardown()


def _invoke(invoker: RuntimeToolInvoker) -> ToolExecutionResult[BaseModel]:
    return invoker.invoke(state=_State(), agent_id="p38-agent", request=_request())


def _assert_second_call_executes_nothing(rig: _Rig) -> None:
    second_tool = _BlockingTool(rig.release, ("raise",))
    with pytest.raises(InvocationUncertaintyError):
        _invoke(rig.invoker(second_tool))
    assert second_tool.calls == 0


# --------------------------------------------------------------------------- timeout paths


@pytest.mark.parametrize("boundary", [False, True], ids=["no_boundary", "dependency_boundary"])
def test_a_tool_outliving_the_call_leaves_an_uncertain_claim_that_nothing_can_re_execute(
    rig: _Rig, store: IdempotencyStore, clock: _Clock, boundary: bool
) -> None:
    tool = _BlockingTool(rig.release)

    result = _invoke(rig.invoker(tool, boundary=boundary))

    # The call returned while the tool thread is still inside the effect.
    assert tool.entered.is_set() and tool.in_flight == 1 and tool.completed == 0
    assert result.success is False
    assert result.effect_certainty is ToolEffectCertainty.UNCERTAIN
    assert result.error is not None and result.error.error_code == RuntimeErrorCode.TIMEOUT
    assert _status(store) is InvocationStatus.UNCERTAIN
    # (The in-memory ledger drops the admission flag when the row turns UNCERTAIN; the status alone fences it.)
    assert _beats() == []
    before_lease_end = _rows(store)

    # Past the lease (injected clock): a second call with the same key executes nothing.
    clock.advance(_LEASE * 3)
    assert _rows(store) == before_lease_end
    _assert_second_call_executes_nothing(rig)
    assert store.claim(_TENANT, _KEY, "other-owner", _LEASE).outcome is ClaimOutcome.UNCERTAIN
    assert _status(store) is InvocationStatus.UNCERTAIN
    assert _rows(store) == before_lease_end

    # The late completion of the thread writes nothing.
    rig.release.set()
    assert tool.finished.wait(_SAFETY_WAIT_S)
    assert tool.completed == 1 and tool.calls == 1
    assert _rows(store) == before_lease_end
    assert store.get_completed_result(_TENANT, _KEY) is None
    assert _status(store) is InvocationStatus.UNCERTAIN


def test_a_non_retry_safe_tool_outliving_the_call_is_abandoned_and_stays_uncertain(
    rig: _Rig, store: IdempotencyStore, clock: _Clock
) -> None:
    tool = _BlockingTool(rig.release)
    contract = _contract(safety=SideEffectRetrySafety.NOT_RETRY_SAFE)

    result = _invoke(rig.invoker(tool, contract=contract))

    assert tool.in_flight == 1
    assert result.success is False
    assert result.effect_certainty is ToolEffectCertainty.UNCERTAIN
    assert result.error is not None and result.error.error_code == RuntimeErrorCode.ABANDONED
    assert _status(store) is InvocationStatus.UNCERTAIN
    snapshot = _rows(store)

    clock.advance(_LEASE * 3)
    _assert_second_call_executes_nothing(rig)
    rig.release.set()
    assert tool.finished.wait(_SAFETY_WAIT_S)
    assert tool.calls == 1
    assert _rows(store) == snapshot


@pytest.mark.parametrize("plan", [("block",), ("raise", "block"), ("raise", "raise", "block")])
def test_a_retry_inside_the_same_call_never_follows_a_timeout(
    rig: _Rig, store: IdempotencyStore, clock: _Clock, plan: tuple[str, ...]
) -> None:
    tool = _BlockingTool(rig.release, plan)

    result = _invoke(rig.invoker(tool, contract=_contract(max_attempts=3)))

    # Failures before the blocking attempt are retried; the timed out attempt is the last one.
    assert tool.calls == len(plan)
    assert tool.in_flight == 1
    assert result.effect_certainty is ToolEffectCertainty.UNCERTAIN
    assert _status(store) is InvocationStatus.UNCERTAIN
    snapshot = _rows(store)

    clock.advance(_LEASE * 3)
    _assert_second_call_executes_nothing(rig)
    rig.release.set()
    assert tool.finished.wait(_SAFETY_WAIT_S)
    assert tool.calls == len(plan)
    assert _rows(store) == snapshot


# --------------------------------------------------------------------------- shutdown


def test_a_shutdown_while_the_tool_thread_runs_changes_no_row(
    rig: _Rig, store: IdempotencyStore, clock: _Clock
) -> None:
    tool = _BlockingTool(rig.release)
    invoker = rig.invoker(tool)
    _invoke(invoker)
    snapshot = _rows(store)
    assert tool.in_flight == 1

    invoker._close_drain_timeout_seconds = 0.05  # noqa: SLF001
    with pytest.raises(RuntimeToolInvokerShutdownTimeoutError):
        invoker.close()
    assert _rows(store) == snapshot

    clock.advance(_LEASE * 3)
    rig.release.set()
    assert tool.finished.wait(_SAFETY_WAIT_S)
    invoker.close()
    assert _rows(store) == snapshot
    assert _status(store) is InvocationStatus.UNCERTAIN
    assert tool.calls == 1


# --------------------------------------------------------------------------- cancellation / interrupt


class _InterruptedWait:
    """Stands in for the caller's wait on a still running tool thread: the wait is interrupted."""

    def __init__(self, real: Any, exc: type[BaseException]) -> None:
        self._real = real
        self._exc = exc

    def result(self, timeout: float | None = None) -> object:
        del timeout
        raise self._exc()

    def cancel(self) -> bool:
        return False

    def done(self) -> bool:
        return self._real.done()


@pytest.mark.parametrize("exc", [asyncio.CancelledError, KeyboardInterrupt])
def test_an_interrupted_wait_leaves_a_started_row_that_is_never_executed_again(
    rig: _Rig, store: IdempotencyStore, clock: _Clock, monkeypatch: pytest.MonkeyPatch, exc: type[BaseException]
) -> None:
    tool = _BlockingTool(rig.release)
    invoker = rig.invoker(tool)
    original = invoker._submit_physical_attempt  # noqa: SLF001
    monkeypatch.setattr(
        invoker,
        "_submit_physical_attempt",
        lambda request, *, timeout_s: _InterruptedWait(original(request, timeout_s=timeout_s), exc),
    )

    with pytest.raises(exc):
        _invoke(invoker)

    # No settlement for a BaseException: the row is STARTED with the effect admission durable, no beat remains.
    assert tool.entered.wait(_SAFETY_WAIT_S) and tool.in_flight == 1
    assert _beats() == []
    assert _status(store) is InvocationStatus.STARTED
    assert store.external_effect_may_have_started(_TENANT, _KEY) is True
    snapshot = _rows(store)

    # Live lease: refused as uncertain, nothing executes.
    _assert_second_call_executes_nothing(rig)
    assert _rows(store) == snapshot

    # Expired lease: the next claim turns the row UNCERTAIN (never ACQUIRED), nothing executes.
    clock.advance(_LEASE * 3)
    _assert_second_call_executes_nothing(rig)
    assert _status(store) is InvocationStatus.UNCERTAIN
    expired = _rows(store)

    rig.release.set()
    assert tool.finished.wait(_SAFETY_WAIT_S)
    assert tool.calls == 1
    assert _rows(store) == expired
    assert store.get_completed_result(_TENANT, _KEY) is None


# --------------------------------------------------------------------------- redrive path, ledger layer only (D6)


class _RedriveCoordinator(IdempotencyPreEffectCoordinator):
    """The suspended-work reconcile needs a suspended row; the claim itself is the real ``before_external_effect``."""

    def before_external_effect_sanctioned_physical_redrive(self, **kwargs: Any) -> PreEffectCoordinationResult:
        kwargs.pop("recovery_authority", None)
        return self.before_external_effect(**kwargs)


@pytest.fixture
def admitted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sanctioned_physical_redrive_dispatch_admission,
        "assert_sanctioned_physical_redrive_dispatch_admitted",
        lambda *a, **k: type("Rec", (), {"worker_instance_id": "w", "ownership_epoch_fence": 1})(),
    )


def _redrive_invoker(rig: _Rig, tool: _BlockingTool, *, boundary: bool = False) -> RuntimeToolInvoker:
    invoker = RuntimeToolInvoker(
        registry=FakeRegistry(_contract()),
        executor=tool,
        pre_effect_coordinator=_RedriveCoordinator(idempotency_store=rig.store, lease_seconds=_LEASE),
        external_operation_store=InMemoryExternalOperationStateStore(),
        external_operation_owner=ProcessLocalExternalOperationOwner.mint(),
        dependency_attempt_boundary=rig.boundary() if boundary else None,
    )
    rig._invokers.append(invoker)  # noqa: SLF001
    return invoker


def _call_redrive(invoker: RuntimeToolInvoker) -> ToolExecutionResult[BaseModel]:
    return invoker.invoke_sanctioned_physical_redrive(
        state=_State(),
        agent_id="d6-agent",
        request=_request(),
        physical_attempt_sequence=2,
        durable_operation_id="op-d6",
    )


def _assert_second_redrive_and_invoke_execute_nothing(rig: _Rig) -> None:
    again = _BlockingTool(rig.release, ("raise",))
    with pytest.raises(InvocationUncertaintyError):
        _call_redrive(_redrive_invoker(rig, again))
    assert again.calls == 0
    _assert_second_call_executes_nothing(rig)


@pytest.mark.parametrize("boundary", [False, True], ids=["no_boundary", "dependency_boundary"])
def test_stubbed_redrive_gates_timeout_settles_the_ledger_row_uncertain_and_a_claim_on_it_is_refused(
    rig: _Rig, store: IdempotencyStore, clock: _Clock, admitted: None, boundary: bool
) -> None:
    del admitted
    tool = _BlockingTool(rig.release)

    # Unlike ``invoke`` the redrive path does not translate the timeout into a result: it propagates.
    with pytest.raises(FuturesTimeoutError):
        _call_redrive(_redrive_invoker(rig, tool, boundary=boundary))

    assert tool.entered.is_set() and tool.in_flight == 1 and tool.completed == 0
    assert _status(store) is InvocationStatus.UNCERTAIN
    assert _beats() == []
    settled = _rows(store)

    clock.advance(_LEASE * 3)
    assert _rows(store) == settled
    _assert_second_redrive_and_invoke_execute_nothing(rig)
    assert store.claim(_TENANT, _KEY, "other-owner", _LEASE).outcome is ClaimOutcome.UNCERTAIN
    assert _rows(store) == settled

    # The late completion of the tool thread writes nothing to the ledger.
    rig.release.set()
    assert tool.finished.wait(_SAFETY_WAIT_S)
    assert tool.completed == 1 and tool.calls == 1
    assert _rows(store) == settled
    assert store.get_completed_result(_TENANT, _KEY) is None
    assert _status(store) is InvocationStatus.UNCERTAIN


@pytest.mark.parametrize("exc", [asyncio.CancelledError, KeyboardInterrupt])
def test_stubbed_redrive_gates_interrupted_wait_leaves_a_started_row_and_a_claim_on_it_is_refused(
    rig: _Rig,
    store: IdempotencyStore,
    clock: _Clock,
    admitted: None,
    monkeypatch: pytest.MonkeyPatch,
    exc: type[BaseException],
) -> None:
    del admitted
    tool = _BlockingTool(rig.release)
    invoker = _redrive_invoker(rig, tool)
    original = invoker._submit_physical_attempt  # noqa: SLF001
    monkeypatch.setattr(
        invoker,
        "_submit_physical_attempt",
        lambda request, *, timeout_s: _InterruptedWait(original(request, timeout_s=timeout_s), exc),
    )

    with pytest.raises(exc):
        _call_redrive(invoker)

    # No settlement for a BaseException: STARTED with the effect admission durable, the beat stopped.
    assert tool.entered.wait(_SAFETY_WAIT_S) and tool.in_flight == 1
    assert _beats() == []
    assert _status(store) is InvocationStatus.STARTED
    assert store.external_effect_may_have_started(_TENANT, _KEY) is True
    snapshot = _rows(store)

    # Live lease: refused as uncertain; nothing executes.
    _assert_second_redrive_and_invoke_execute_nothing(rig)
    assert _rows(store) == snapshot

    # Expired lease: the next claim turns the row UNCERTAIN (never ACQUIRED); nothing executes.
    clock.advance(_LEASE * 3)
    _assert_second_redrive_and_invoke_execute_nothing(rig)
    assert _status(store) is InvocationStatus.UNCERTAIN
    expired = _rows(store)

    rig.release.set()
    assert tool.finished.wait(_SAFETY_WAIT_S)
    assert tool.calls == 1
    assert _rows(store) == expired
    assert store.get_completed_result(_TENANT, _KEY) is None
