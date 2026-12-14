# © Artur Czarnecki. All rights reserved.
"""ECS-S5-42-P25 F2: the durable effect admission precedes EVERY physical submit, never a stale claim retry."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from intergrax.applications._shared.policy_wiring import wire_policy_bundle
from intergrax.applications.contracts.environment_profile import (
    ApplicationEnvironmentProfile,
    PolicyRulesProfile,
)
from intergrax.contracts.idempotency_store import PreEffectSuspendedWorkRecoveryAuthority
from intergrax.contracts.lease_claim import StaleClaimError
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.runtime.tools.idempotency_pre_effect_coordinator import (
    IdempotencyPreEffectCoordinator,
)
from intergrax.runtime.tools.operation_identity import compute_invocation_operation_identity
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

_RUN_ID = canonical_run_id_for_tests("ecs-s5-42-p25")
_TENANT = "tenant_test"
_KEY = "p25-key"


class _In(BaseModel):
    value: int


class _Out(BaseModel):
    result: int


@contextmanager
def _scope():
    with canonical_governed_execution_scope(
        _RUN_ID,
        governance_tenant_id=_TENANT,
        governance_principal_id="principal-p25",
    ):
        with patch("intergrax.runtime.nexus.tools.invoker.require_meaningful_side_effect_authorization"):
            yield


@pytest.fixture(autouse=True)
def _governed() -> Any:
    with _scope():
        yield


def _bundle() -> object:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="p25.allow")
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
        tool_id="p25.idem",
        name="idem",
        description="",
        input_schema=_In,
        output_schema=_Out,
        error_mapping={},
        side_effects=True,
        retry_policy=ToolRetryPolicy(max_attempts=2, backoff_ms=0),
        side_effect_retry_safety=SideEffectRetrySafety.IDEMPOTENT,
    )


def _request() -> ToolExecutionRequest[_In]:
    return ToolExecutionRequest(
        run_id=_RUN_ID,
        step_id="step1",
        tool_id="p25.idem",
        input=_In(value=1),
        idempotency_key=_KEY,
    )


class _FailFirstAdmission(IdempotencyPreEffectCoordinator):
    def __init__(self, *, store: SQLiteIdempotencyStore, error: Exception) -> None:
        super().__init__(idempotency_store=store)
        self.error = error
        self.admit_calls = 0

    def admit_external_effect_may_have_started(self, *, claim_context: Any) -> None:
        self.admit_calls += 1
        if self.admit_calls == 1:
            raise self.error
        super().admit_external_effect_may_have_started(claim_context=claim_context)


def test_f2_attempt_two_is_admitted_durably_and_survives_abandoned_reconcile(tmp_path: Path) -> None:
    store = SQLiteIdempotencyStore(str(tmp_path / "ledger.sqlite3"))
    coordinator = _FailFirstAdmission(store=store, error=sqlite3.OperationalError("database is locked"))
    seen: dict[str, Any] = {"calls": 0, "flag_in_handler": None}

    class _Executor:
        def execute(self, request: ToolExecutionRequest[_In]) -> _Out:
            del request
            seen["calls"] += 1
            seen["flag_in_handler"] = store.external_effect_may_have_started(_TENANT, _KEY)
            # The host dies inside the handler: the row must not be treated as "not started".
            raise RuntimeError("host lost")

    invoker = RuntimeToolInvoker(
        registry=FakeRegistry(_contract()),
        executor=_Executor(),
        pre_effect_coordinator=coordinator,
    )
    invoker.invoke(state=_State(), agent_id="p25-agent", request=_request())

    assert coordinator.admit_calls == 2
    assert seen["calls"] == 1
    assert seen["flag_in_handler"] is True


def test_f2_stale_row_after_failed_first_admission_is_not_deleted_as_not_started(tmp_path: Path) -> None:
    store = SQLiteIdempotencyStore(str(tmp_path / "ledger.sqlite3"))
    coordinator = _FailFirstAdmission(store=store, error=sqlite3.OperationalError("database is locked"))
    identity = compute_invocation_operation_identity("p25.idem", _In(value=1))
    outcome: dict[str, Any] = {}

    class _Executor:
        def execute(self, request: ToolExecutionRequest[_In]) -> _Out:
            del request
            outcome["reconciled"] = store.reconcile_abandoned_pre_effect_not_started(
                _TENANT,
                _KEY,
                identity,
                recovery_authority=PreEffectSuspendedWorkRecoveryAuthority(owner_id="w", fence=1),
            )
            outcome["status_in_handler"] = store.get_status(_TENANT, _KEY)
            return _Out(result=1)

    invoker = RuntimeToolInvoker(
        registry=FakeRegistry(_contract()),
        executor=_Executor(),
        pre_effect_coordinator=coordinator,
    )
    invoker.invoke(state=_State(), agent_id="p25-agent", request=_request())

    assert outcome["reconciled"] is False
    assert outcome["status_in_handler"] is not None


def test_f2_stale_claim_error_is_never_retried(tmp_path: Path) -> None:
    store = SQLiteIdempotencyStore(str(tmp_path / "ledger.sqlite3"))
    coordinator = _FailFirstAdmission(store=store, error=StaleClaimError("fenced out"))
    calls = {"n": 0}

    class _Executor:
        def execute(self, request: ToolExecutionRequest[_In]) -> _Out:
            del request
            calls["n"] += 1
            return _Out(result=1)

    invoker = RuntimeToolInvoker(
        registry=FakeRegistry(_contract()),
        executor=_Executor(),
        pre_effect_coordinator=coordinator,
    )
    result = invoker.invoke(state=_State(), agent_id="p25-agent", request=_request())

    assert result.success is False
    assert coordinator.admit_calls == 1
    assert calls["n"] == 0
