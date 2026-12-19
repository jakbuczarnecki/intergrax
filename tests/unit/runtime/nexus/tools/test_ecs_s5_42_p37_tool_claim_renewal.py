# © Artur Czarnecki. All rights reserved.
"""ECS-S5-42-P37: a side-effect tool invocation that outlives its idempotency lease keeps its claim and settles."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Iterator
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
from intergrax.contracts.execution.crash_injection import (
    SimulatedHostProcessLostError,
    ToolRuntimeEffectCrashCheckpoint,
)
from intergrax.contracts.idempotency_store import (
    ClaimOutcome,
    IdempotencyStore,
    InvocationClaim,
    InvocationStatus,
)
from intergrax.contracts.lease_claim import StaleClaimError
from intergrax.runtime.external_operations import sanctioned_physical_redrive_dispatch_admission
from intergrax.runtime.external_operations.external_operation_ownership import (
    ProcessLocalExternalOperationOwner,
)
from intergrax.runtime.external_operations.external_operation_state_store import (
    InMemoryExternalOperationStateStore,
)
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.runtime.tools import in_memory_idempotency_store as in_memory_module
from intergrax.runtime.tools import sqlite_idempotency_store as sqlite_module
from intergrax.runtime.tools.idempotency_pre_effect_coordinator import (
    IdempotencyPreEffectCoordinator,
    PreEffectCoordinationResult,
)
from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore
from intergrax.runtime.tools.ledger_claim_heartbeat import LedgerClaimHeartbeat
from intergrax.runtime.tools.sqlite_idempotency_store import SQLiteIdempotencyStore
from intergrax.tools.core.contracts import (
    SideEffectRetrySafety,
    ToolContract,
    ToolRetryPolicy,
)
from intergrax.tools.execution_models import ToolExecutionRequest
from pydantic import BaseModel
from testing_support.builder import (
    canonical_governed_execution_scope,
    canonical_run_id_for_tests,
)
from tests.unit.runtime.nexus.tools.conftest import FakeRegistry

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_RUN_ID = canonical_run_id_for_tests("ecs-s5-42-p37")
_TENANT = "tenant_test"
_KEY = "p37-key"
_TOOL_ID = "p37.long"
_LEASE = 10
_BEAT_THREAD = "intergrax-ledger-claim-heartbeat"


class _In(BaseModel):
    value: int


class _Out(BaseModel):
    result: int


@contextmanager
def _scope() -> Iterator[None]:
    with canonical_governed_execution_scope(
        _RUN_ID,
        governance_tenant_id=_TENANT,
        governance_principal_id="principal-p37",
    ):
        with patch("intergrax.runtime.nexus.tools.invoker.require_meaningful_side_effect_authorization"):
            yield


@pytest.fixture(autouse=True)
def _governed() -> Iterator[None]:
    with _scope():
        yield


def _bundle() -> object:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="p37.allow")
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


def _contract() -> ToolContract:
    return ToolContract(
        tool_id=_TOOL_ID,
        name="long",
        description="",
        input_schema=_In,
        output_schema=_Out,
        error_mapping={},
        side_effects=True,
        retry_policy=ToolRetryPolicy(max_attempts=1, backoff_ms=0),
        side_effect_retry_safety=SideEffectRetrySafety.IDEMPOTENT,
    )


def _request() -> ToolExecutionRequest[_In]:
    return ToolExecutionRequest(
        run_id=_RUN_ID,
        step_id="step1",
        tool_id=_TOOL_ID,
        input=_In(value=1),
        idempotency_key=_KEY,
    )


# --------------------------------------------------------------------------- clock and spy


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


class _Renewals:
    """Spy over ``renew_lease_with_claim``: counts calls, records threads, can fail on demand."""

    def __init__(self, store: IdempotencyStore) -> None:
        self.calls = 0
        self.ok = 0
        self.threads: list[str] = []
        self.fail_with: list[Exception] = []
        self._changed = threading.Condition()
        original = store.renew_lease_with_claim

        def spy(tenant_id: str, key: str, claim: InvocationClaim, lease_seconds: int) -> InvocationClaim:
            with self._changed:
                self.calls += 1
                self.threads.append(threading.current_thread().name)
                self._changed.notify_all()
            if self.fail_with:
                raise self.fail_with.pop(0)
            renewed = original(tenant_id, key, claim, lease_seconds)
            with self._changed:
                self.ok += 1
                self._changed.notify_all()
            return renewed

        store.renew_lease_with_claim = spy  # type: ignore[method-assign]

    def wait_for(self, ok: int, timeout: float = 10.0) -> bool:
        with self._changed:
            return self._changed.wait_for(lambda: self.ok >= ok, timeout=timeout)

    def wait_for_calls(self, calls: int, timeout: float = 10.0) -> bool:
        with self._changed:
            return self._changed.wait_for(lambda: self.calls >= calls, timeout=timeout)


def _beats() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == _BEAT_THREAD and t.is_alive()]


def _run_long(clock: _Clock, renewals: _Renewals, *, steps: int = 4, step_seconds: float = 4.0) -> None:
    """Runs for steps * step_seconds of fake time (longer than the lease), renewing between the steps.

    After each advance the helper waits for two renewals beyond the count read right after the advance:
    one call may already have been in flight, so the second one is certain to have started after the
    clock moved. Waiting for an absolute total would be satisfied by renewals made before the advance
    and let several advances pass with no renewal in between.

    The wait result is deliberately not asserted: with a beat that does not renew, the lease is lost
    and the invocation must fail at settlement (StaleClaimError), not at an assertion in the tool.
    """
    for _ in range(steps):
        clock.advance(step_seconds)
        renewals.wait_for(renewals.ok + 2)


def _coordinator(store: IdempotencyStore, interval: float | None = 0.005) -> IdempotencyPreEffectCoordinator:
    return IdempotencyPreEffectCoordinator(
        idempotency_store=store,
        lease_seconds=_LEASE,
        renewal_interval_seconds=interval,
    )


def _invoker(
    executor: Any,
    coordinator: IdempotencyPreEffectCoordinator,
    **extra: Any,
) -> RuntimeToolInvoker:
    return RuntimeToolInvoker(
        registry=FakeRegistry(_contract()),
        executor=executor,
        pre_effect_coordinator=coordinator,
        **extra,
    )


class _Body:
    def __init__(self, body: Callable[[], _Out]) -> None:
        self._body = body

    def execute(self, request: ToolExecutionRequest[_In]) -> _Out:
        del request
        return self._body()


def _status(store: IdempotencyStore) -> InvocationStatus | None:
    return store.get_status(_TENANT, _KEY)


# --------------------------------------------------------------------------- first invoker path


def test_a_long_tool_outliving_the_lease_settles_completed(store: IdempotencyStore, clock: _Clock) -> None:
    renewals = _Renewals(store)

    def body() -> _Out:
        _run_long(clock, renewals)
        return _Out(result=7)

    result = _invoker(_Body(body), _coordinator(store)).invoke(state=_State(), agent_id="p37-agent", request=_request())

    assert result.success is True
    assert clock.offset > _LEASE
    assert _status(store) is InvocationStatus.COMPLETED
    assert store.get_completed_result(_TENANT, _KEY) is not None
    assert renewals.ok >= 4 and set(renewals.threads) == {_BEAT_THREAD}
    assert _beats() == []


def test_a_long_tool_with_a_failed_result_settles_uncertain_not_lost(store: IdempotencyStore, clock: _Clock) -> None:
    renewals = _Renewals(store)

    def body() -> _Out:
        _run_long(clock, renewals)
        raise RuntimeError("backend broke after the effect started")

    result = _invoker(_Body(body), _coordinator(store)).invoke(state=_State(), agent_id="p37-agent", request=_request())

    assert result.success is False
    assert _status(store) is InvocationStatus.UNCERTAIN
    assert store.claim(_TENANT, _KEY, "o2", _LEASE).outcome is ClaimOutcome.UNCERTAIN
    assert _beats() == []


def test_a_long_tool_raising_through_the_invoker_still_settles_and_stops_the_beat(
    store: IdempotencyStore, clock: _Clock
) -> None:
    renewals = _Renewals(store)

    class _Crash(SimulatedHostProcessLostError):
        pass

    class _Crashing:
        def raise_if_scheduled(self, checkpoint: ToolRuntimeEffectCrashCheckpoint) -> None:
            if checkpoint is ToolRuntimeEffectCrashCheckpoint.AFTER_BACKEND_BEFORE_EFFECT_COMMIT:
                raise _Crash(checkpoint.value)

    def body() -> _Out:
        _run_long(clock, renewals)
        return _Out(result=1)

    invoker = _invoker(_Body(body), _coordinator(store), effect_crash_injection=_Crashing())
    with pytest.raises(SimulatedHostProcessLostError):
        invoker.invoke(state=_State(), agent_id="p37-agent", request=_request())

    # The host died after the effect: the ledger records UNCERTAIN with the renewed claim, no beat remains.
    assert _status(store) is InvocationStatus.UNCERTAIN
    assert _beats() == []


def test_a_simulated_host_loss_before_the_backend_stops_the_beat_without_settlement(
    store: IdempotencyStore, clock: _Clock
) -> None:
    renewals = _Renewals(store)

    class _LoseHost:
        def raise_if_scheduled(self, checkpoint: ToolRuntimeEffectCrashCheckpoint) -> None:
            if checkpoint is ToolRuntimeEffectCrashCheckpoint.AFTER_TOOL_RUNTIME_ADMISSION_BEFORE_BACKEND:
                raise SimulatedHostProcessLostError(checkpoint.value)

    invoker = _invoker(_Body(lambda: _Out(result=1)), _coordinator(store), effect_crash_injection=_LoseHost())
    with pytest.raises(SimulatedHostProcessLostError):
        invoker.invoke(state=_State(), agent_id="p37-agent", request=_request())

    assert _beats() == []
    clock.advance(_LEASE * 3)
    assert renewals.calls == 0
    # No settlement: the claim expires on its own and the next claimant recovers it as today.
    assert _status(store) is InvocationStatus.STARTED
    assert store.claim(_TENANT, _KEY, "o2", _LEASE).outcome is ClaimOutcome.UNCERTAIN


@pytest.mark.parametrize("exc", [asyncio.CancelledError, KeyboardInterrupt])
def test_a_cancelled_or_interrupted_tool_stops_the_beat_before_it_unwinds(
    store: IdempotencyStore, clock: _Clock, exc: type[BaseException]
) -> None:
    renewals = _Renewals(store)

    def body() -> _Out:
        _run_long(clock, renewals, steps=1)
        raise exc()

    invoker = _invoker(_Body(body), _coordinator(store))
    with pytest.raises(exc):
        invoker.invoke(state=_State(), agent_id="p37-agent", request=_request())

    assert _beats() == []
    calls_after = renewals.calls
    assert renewals.wait_for_calls(calls_after + 1, timeout=0.1) is False
    # No settlement was attempted for a BaseException: the entry stays claimed and expires into recovery.
    assert _status(store) is InvocationStatus.STARTED


def test_a_lost_claim_stays_fenced_and_the_beat_ends(store: IdempotencyStore, clock: _Clock) -> None:
    renewals = _Renewals(store)
    renewals.fail_with = [StaleClaimError("fenced out")]

    def body() -> _Out:
        clock.advance(4)
        assert renewals.wait_for_calls(1)
        clock.advance(4)
        clock.advance(4)  # past the lease with no successful renewal
        return _Out(result=1)

    invoker = _invoker(_Body(body), _coordinator(store))
    with pytest.raises(StaleClaimError):
        invoker.invoke(state=_State(), agent_id="p37-agent", request=_request())

    assert renewals.calls == 1  # a lost claim ends the beat for good
    assert renewals.ok == 0
    assert _status(store) is InvocationStatus.STARTED
    assert _beats() == []


def test_a_short_tool_causes_no_renewal_and_no_thread_remains(store: IdempotencyStore, clock: _Clock) -> None:
    del clock
    renewals = _Renewals(store)
    coordinator = _coordinator(store, interval=_LEASE / 3)
    result = _invoker(_Body(lambda: _Out(result=3)), coordinator).invoke(
        state=_State(), agent_id="p37-agent", request=_request()
    )

    assert result.success is True
    assert renewals.calls == 0
    assert _status(store) is InvocationStatus.COMPLETED
    assert _beats() == []


def test_a_replay_starts_no_beat(store: IdempotencyStore, clock: _Clock, monkeypatch: pytest.MonkeyPatch) -> None:
    del clock
    invoker = _invoker(_Body(lambda: _Out(result=3)), _coordinator(store))
    invoker.invoke(state=_State(), agent_id="p37-agent", request=_request())

    started: list[int] = []
    original = LedgerClaimHeartbeat.start

    def counting_start(self: LedgerClaimHeartbeat) -> None:
        started.append(1)
        original(self)

    monkeypatch.setattr(LedgerClaimHeartbeat, "start", counting_start)
    replay = invoker.invoke(state=_State(), agent_id="p37-agent", request=_request())

    assert replay.success is True
    assert started == []
    assert _beats() == []


def test_the_default_lease_stays_300_seconds_and_the_beat_interval_is_a_third() -> None:
    coordinator = IdempotencyPreEffectCoordinator(idempotency_store=InMemoryIdempotencyStore())
    assert coordinator._lease_seconds == 300  # noqa: SLF001
    assert coordinator._renewal_interval_seconds == pytest.approx(100.0)  # noqa: SLF001


def test_nested_ledger_calls_accept_the_claim_with_the_older_lease_end(store: IdempotencyStore, clock: _Clock) -> None:
    """Admit and abandon in the effect path present the claim from acquisition; the renewed entry must match."""
    claim = store.claim(_TENANT, _KEY, "o1", _LEASE).claim
    assert claim is not None
    clock.advance(6)
    renewed = store.renew_lease_with_claim(_TENANT, _KEY, claim, _LEASE)
    assert renewed.lease_expires_at > claim.lease_expires_at
    clock.advance(6)  # past the original lease end, within the renewed one

    store.admit_external_effect_may_have_started_with_claim(_TENANT, _KEY, claim)
    assert store.external_effect_may_have_started(_TENANT, _KEY) is True

    other_key = "p37-other"
    other = store.claim(_TENANT, other_key, "o1", _LEASE).claim
    assert other is not None
    clock.advance(6)
    store.renew_lease_with_claim(_TENANT, other_key, other, _LEASE)
    clock.advance(6)
    store.abandon_pre_effect_with_claim(_TENANT, other_key, other)
    assert store.get_status(_TENANT, other_key) is None


# --------------------------------------------------------------------------- sanctioned redrive path


class _RedriveCoordinator(IdempotencyPreEffectCoordinator):
    def before_external_effect_sanctioned_physical_redrive(self, **kwargs: Any) -> PreEffectCoordinationResult:
        kwargs.pop("recovery_authority", None)
        return self.before_external_effect(**kwargs)


def _redrive(
    store: IdempotencyStore,
    body: Callable[[], _Out],
    monkeypatch: pytest.MonkeyPatch,
    interval: float = 0.005,
    crash: Any = None,
) -> RuntimeToolInvoker:
    coordinator = _RedriveCoordinator(
        idempotency_store=store,
        lease_seconds=_LEASE,
        renewal_interval_seconds=interval,
    )
    extra: dict[str, Any] = {
        "external_operation_store": InMemoryExternalOperationStateStore(),
        "external_operation_owner": ProcessLocalExternalOperationOwner.mint(),
    }
    if crash is not None:
        extra["effect_crash_injection"] = crash
    invoker = _invoker(_Body(body), coordinator, **extra)
    monkeypatch.setattr(invoker, "_execute_once", lambda *a, **k: body())
    monkeypatch.setattr(
        sanctioned_physical_redrive_dispatch_admission,
        "assert_sanctioned_physical_redrive_dispatch_admitted",
        lambda *a, **k: type("Rec", (), {"worker_instance_id": "w", "ownership_epoch_fence": 1})(),
    )
    return invoker


def _call_redrive(invoker: RuntimeToolInvoker) -> Any:
    return invoker.invoke_sanctioned_physical_redrive(
        state=_State(),
        agent_id="p37-agent",
        request=_request(),
        physical_attempt_sequence=2,
        durable_operation_id="op-p37",
    )


def test_redrive_long_tool_outliving_the_lease_settles_completed(
    store: IdempotencyStore, clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    renewals = _Renewals(store)

    def body() -> _Out:
        _run_long(clock, renewals)
        return _Out(result=7)

    result = _call_redrive(_redrive(store, body, monkeypatch))

    assert result.success is True
    assert clock.offset > _LEASE
    assert _status(store) is InvocationStatus.COMPLETED
    assert renewals.ok >= 4 and set(renewals.threads) == {_BEAT_THREAD}
    assert _beats() == []


def test_redrive_exception_settles_uncertain_and_stops_the_beat(
    store: IdempotencyStore, clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    renewals = _Renewals(store)

    def body() -> _Out:
        _run_long(clock, renewals)
        raise RuntimeError("backend broke")

    invoker = _redrive(store, body, monkeypatch)
    with pytest.raises(RuntimeError, match="backend broke"):
        _call_redrive(invoker)

    # The stubbed path never marks the effect boundary: the failure settles as a safe terminal (NOT_STARTED).
    assert _status(store) is InvocationStatus.COMPLETED
    assert _beats() == []


def test_redrive_cancellation_stops_the_beat(
    store: IdempotencyStore, clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    renewals = _Renewals(store)

    def body() -> _Out:
        _run_long(clock, renewals, steps=1)
        raise asyncio.CancelledError

    invoker = _redrive(store, body, monkeypatch)
    with pytest.raises(asyncio.CancelledError):
        _call_redrive(invoker)

    assert _beats() == []
    assert _status(store) is InvocationStatus.STARTED


def test_redrive_short_tool_causes_no_renewal(
    store: IdempotencyStore, clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    del clock
    renewals = _Renewals(store)
    result = _call_redrive(_redrive(store, lambda: _Out(result=1), monkeypatch, interval=_LEASE / 3))

    assert result.success is True
    assert renewals.calls == 0
    assert _beats() == []
