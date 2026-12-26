# © Artur Czarnecki. All rights reserved.

"""TOOLS-SIDE-EFFECT-SAFETY — idempotency identity, retry safety, outcome states."""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from unittest.mock import patch

import pytest
from intergrax.applications._shared.policy_wiring import wire_policy_bundle
from intergrax.applications.contracts.environment_profile import (
    ApplicationEnvironmentProfile,
    PolicyRulesProfile,
)
from intergrax.contracts.declarative_hitl import DeclarativeHitlApprovalGrant
from intergrax.contracts.execution_identity import mint_run_id, mint_task_id
from intergrax.contracts.idempotency_store import (
    ActiveInvocationClaimError,
    ClaimOutcome,
    IdempotencyOperationConflictError,
    InvocationClaim,
    InvocationStatus,
    InvocationUncertaintyError,
)
from intergrax.contracts.lease_claim import StaleClaimError
from intergrax.runtime.nexus.errors.declarative_policy_violation_error import (
    DeclarativePolicyHitlRequiredError,
    DeclarativePolicyViolationError,
)
from intergrax.runtime.nexus.errors.error_codes import RuntimeErrorCode
from intergrax.runtime.nexus.errors.tool_scope_violation_error import ToolScopeViolationError
from intergrax.runtime.nexus.tools.declarative_policy_hitl_bridge import (
    DeclarativeHitlScopeAssignmentState,
    UniqueDeclarativeHitlCandidate,
    maybe_assign_declarative_hitl_scope,
)
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.runtime.tools.idempotency_pre_effect_coordinator import (
    IdempotencyPreEffectCoordinator,
    PreEffectClaimContext,
)
from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore
from intergrax.runtime.tools.operation_identity import compute_invocation_operation_identity
from intergrax.runtime.tools.scope_policy import StaticToolScopePolicy
from intergrax.tools.core.contracts import (
    SideEffectRetrySafety,
    ToolContract,
    ToolRetryPolicy,
)
from intergrax.tools.execution_models import (
    ToolEffectCertainty,
    ToolExecutionRequest,
    ToolExecutionResult,
)
from intergrax.tools.registry import ToolRegistry
from pydantic import BaseModel
from testing_support.builder import (
    canonical_governed_execution_scope,
    canonical_run_id_for_tests,
)
from tests.unit.runtime.nexus.tools.conftest import FakeRegistry

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_HITL_TASK_ID = mint_task_id()
_HITL_RUN_ID = mint_run_id()
_HITL_TOOL_ID = "governance.hitl.tool"
_HITL_RULE_ID = "governance.hitl.rule"
_SIDE_EFFECT_SAFETY_RUN_ID = canonical_run_id_for_tests("tools-side-effect-safety")


@contextmanager
def _side_effect_safety_governed_scope(*, governance_tenant_id: str = "tenant_test"):
    with canonical_governed_execution_scope(
        _SIDE_EFFECT_SAFETY_RUN_ID,
        governance_tenant_id=governance_tenant_id,
        governance_principal_id="principal-tools-side-effect-safety",
    ):
        with patch(
            "intergrax.runtime.nexus.tools.invoker.require_meaningful_side_effect_authorization",
        ):
            yield


@contextmanager
def _enforce_allow_side_effect_invoke_scope(
    *,
    governance_tenant_id: str = "tenant_test",
):
    with _side_effect_safety_governed_scope(governance_tenant_id=governance_tenant_id):
        with patch(
            "intergrax.runtime.nexus.tools.invoker.require_meaningful_side_effect_authorization",
        ):
            yield


@pytest.fixture(autouse=True)
def _side_effect_safety_active_execution_governance_identity() -> None:
    with _side_effect_safety_governed_scope():
        yield


class ValueInput(BaseModel):
    value: int


class ValueOutput(BaseModel):
    result: int


class CountingExecutor:
    def __init__(self) -> None:
        self.calls = 0

    def execute(self, request: ToolExecutionRequest[ValueInput]) -> ValueOutput:
        self.calls += 1
        return ValueOutput(result=request.input.value * 2)


class DummyHandler:
    def execute(self, request: ToolExecutionRequest[ValueInput]) -> ValueOutput:
        return ValueOutput(result=request.input.value * 2)


def _enforce_allow_bundle() -> object:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="tools.se.allow")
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


class DummyState:
    def __init__(
        self,
        tenant_id: str = "tenant_test",
        *,
        policy_bundle: object | None = None,
    ) -> None:
        self._tenant_id = tenant_id
        self.run_id = "run1"
        self.request = type("Req", (), {"metadata": {}})()
        self.declarative_hitl_grant: DeclarativeHitlApprovalGrant | None = None
        self._context = type(
            "Ctx",
            (),
            {
                "config": type(
                    "Cfg",
                    (),
                    {"policy_bundle": policy_bundle, "production_mode": False},
                )()
            },
        )()

    @property
    def tenant_id(self) -> str:
        return self._tenant_id

    @property
    def task_id(self) -> str | None:
        return None

    @property
    def context(self):
        return self._context

    def trace_event(self, *args, **kwargs) -> None:
        del args, kwargs


def _state_with_enforce_allow() -> DummyState:
    return DummyState(policy_bundle=_enforce_allow_bundle())


class TraceFailBeforeExecutorState(DummyState):
    def __init__(self) -> None:
        super().__init__(policy_bundle=_enforce_allow_bundle())

    def trace_event(self, *args, **kwargs) -> None:
        if kwargs.get("step") == "tool_invocation_start":
            raise RuntimeError("trace failed before executor")
        DummyState.trace_event(self, *args, **kwargs)


class TraceFailAfterExecutorState(DummyState):
    def __init__(self) -> None:
        super().__init__(policy_bundle=_enforce_allow_bundle())

    def trace_event(self, *args, **kwargs) -> None:
        if kwargs.get("step") == "tool_invocation_end":
            raise RuntimeError("trace failed after effect")
        DummyState.trace_event(self, *args, **kwargs)


class EscapeAfterEffectBoundaryInvoker(RuntimeToolInvoker):
    def _execute_external_effect(self, *, boundary=None, **kwargs):
        if boundary is not None:
            boundary.may_have_started = True
        raise RuntimeError("unexpected escape after effect boundary")


class PreSubmitFailureInvoker(RuntimeToolInvoker):
    def _execute_with_policy(self, **kwargs):
        raise RuntimeError("unexpected pre-submit failure")


class SubmitBoundaryProbeInvoker(RuntimeToolInvoker):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.boundary_before_submit: bool | None = None

    def _execute_once(
        self,
        state,
        agent_id,
        contract,
        request,
        *,
        effect_boundary=None,
        physical_attempt_sequence: int = 1,
        pre_effect_claim=None,
    ):
        if effect_boundary is not None:
            self.boundary_before_submit = effect_boundary.may_have_started
        return super()._execute_once(
            state,
            agent_id,
            contract,
            request,
            effect_boundary=effect_boundary,
            physical_attempt_sequence=physical_attempt_sequence,
            pre_effect_claim=pre_effect_claim,
        )


class SlowCountingExecutor:
    def __init__(self, *, delay_s: float = 0.15) -> None:
        self.calls = 0
        self.concurrent = 0
        self.max_concurrent = 0
        self._lock = threading.Lock()
        self._delay_s = delay_s

    def execute(self, request: ToolExecutionRequest[ValueInput]) -> ValueOutput:
        with self._lock:
            self.calls += 1
            self.concurrent += 1
            self.max_concurrent = max(self.max_concurrent, self.concurrent)
        try:
            time.sleep(self._delay_s)
            return ValueOutput(result=request.input.value * 2)
        finally:
            with self._lock:
                self.concurrent -= 1


class FailingExecutor:
    def execute(self, request: ToolExecutionRequest[ValueInput]) -> ValueOutput:
        del request
        raise RuntimeError("executor side-effect failed")


class GovernanceDummyState(DummyState):
    def __init__(
        self,
        *,
        tenant_id: str = "tenant_test",
        run_id: str = _HITL_RUN_ID,
        task_id: str = _HITL_TASK_ID,
    ) -> None:
        DummyState.__init__(self, tenant_id=tenant_id, policy_bundle=None)
        self.run_id = run_id
        self.request = type("Req", (), {"task_id": task_id, "metadata": {}})()
        self.declarative_hitl_grant: DeclarativeHitlApprovalGrant | None = None

    @property
    def task_id(self) -> str:
        return self.request.task_id


class AllowAllScopePolicy:
    def is_allowed(self, *args, **kwargs) -> bool:
        return True


def _register_tool(
    registry: ToolRegistry,
    *,
    tool_id: str,
    side_effects: bool,
    retry_policy: ToolRetryPolicy = ToolRetryPolicy(),
    side_effect_retry_safety: SideEffectRetrySafety = SideEffectRetrySafety.NOT_RETRY_SAFE,
    timeout_ms: int = 30_000,
) -> None:
    registry.register(
        contract=ToolContract(
            tool_id=tool_id,
            name=tool_id,
            description=tool_id,
            input_schema=ValueInput,
            output_schema=ValueOutput,
            error_mapping={},
            side_effects=side_effects,
            retry_policy=retry_policy,
            side_effect_retry_safety=side_effect_retry_safety,
            timeout_ms=timeout_ms,
        ),
        handler=DummyHandler(),
    )


def _idempotent_invoker(
    executor: CountingExecutor,
    *,
    tools: tuple[str, ...] = ("tool_a",),
    side_effects: bool = True,
    store: InMemoryIdempotencyStore | None = None,
) -> tuple[RuntimeToolInvoker, InMemoryIdempotencyStore]:
    ledger = store or InMemoryIdempotencyStore()
    registry = ToolRegistry()
    for tool_id in tools:
        _register_tool(registry, tool_id=tool_id, side_effects=side_effects)
    coordinator = IdempotencyPreEffectCoordinator(idempotency_store=ledger)
    invoker = RuntimeToolInvoker(
        registry=registry,
        executor=executor,
        pre_effect_coordinator=coordinator,
    )
    return invoker, ledger


def _request(
    *,
    tool_id: str = "tool_a",
    value: int = 5,
    key: str = "key-x",
) -> ToolExecutionRequest[ValueInput]:
    return ToolExecutionRequest(
        run_id="run1",
        step_id="step1",
        tool_id=tool_id,
        input=ValueInput(value=value),
        idempotency_key=key,
    )


def test_cross_tool_same_key_fails_closed() -> None:
    executor = CountingExecutor()
    invoker, _ = _idempotent_invoker(executor, tools=("tool_a", "tool_b"))
    state = _state_with_enforce_allow()

    invoker.invoke(state=state, agent_id="agent", request=_request(tool_id="tool_a"))
    with pytest.raises(IdempotencyOperationConflictError):
        invoker.invoke(state=state, agent_id="agent", request=_request(tool_id="tool_b"))
    assert executor.calls == 1


def test_cross_input_same_tool_key_fails_closed() -> None:
    executor = CountingExecutor()
    invoker, _ = _idempotent_invoker(executor)
    state = _state_with_enforce_allow()

    invoker.invoke(state=state, agent_id="agent", request=_request(value=5))
    with pytest.raises(IdempotencyOperationConflictError):
        invoker.invoke(state=state, agent_id="agent", request=_request(value=9))
    assert executor.calls == 1


def test_same_canonical_input_replays() -> None:
    executor = CountingExecutor()
    invoker, _ = _idempotent_invoker(executor)
    state = _state_with_enforce_allow()
    request = _request(value=5)

    r1 = invoker.invoke(state=state, agent_id="agent", request=request)
    r2 = invoker.invoke(state=state, agent_id="agent", request=request)
    assert r1.success and r2.success
    assert r1.output == r2.output
    assert executor.calls == 1


def test_read_only_tool_retries_per_policy() -> None:
    contract = ToolContract(
        tool_id="read_tool",
        name="read_tool",
        description="read",
        input_schema=ValueInput,
        output_schema=ValueOutput,
        error_mapping={},
        side_effects=False,
        retry_policy=ToolRetryPolicy(max_attempts=3, backoff_ms=0),
    )
    calls = {"n": 0}

    class FlakyExecutor:
        def execute(self, request: ToolExecutionRequest[BaseModel]) -> BaseModel:
            calls["n"] += 1
            if calls["n"] < 3:
                raise RuntimeError("transient")
            return ValueOutput(result=42)

    invoker = RuntimeToolInvoker(
        registry=FakeRegistry(contract),
        executor=FlakyExecutor(),
        scope_policy=AllowAllScopePolicy(),
    )
    state = DummyState()
    request = ToolExecutionRequest(
        run_id="run_retry",
        tool_id="read_tool",
        step_id="1",
        input=ValueInput(value=1),
    )
    result = invoker.invoke(state=state, agent_id="agent", request=request)
    assert result.success
    assert calls["n"] == 3


def test_side_effect_tool_without_retry_proof_executes_once() -> None:
    contract = ToolContract(
        tool_id="mutate_tool",
        name="mutate_tool",
        description="mutate",
        input_schema=ValueInput,
        output_schema=ValueOutput,
        error_mapping={},
        side_effects=True,
        retry_policy=ToolRetryPolicy(max_attempts=3, backoff_ms=0),
    )
    calls = {"n": 0}

    class FlakyExecutor:
        def execute(self, request: ToolExecutionRequest[BaseModel]) -> BaseModel:
            calls["n"] += 1
            raise RuntimeError("transient")

    invoker = RuntimeToolInvoker(
        registry=FakeRegistry(contract),
        executor=FlakyExecutor(),
        scope_policy=AllowAllScopePolicy(),
    )
    state = _state_with_enforce_allow()
    request = ToolExecutionRequest(
        run_id="run_mutate",
        tool_id="mutate_tool",
        step_id="1",
        input=ValueInput(value=1),
    )
    result = invoker.invoke(state=state, agent_id="agent", request=request)
    assert result.success is False
    assert calls["n"] == 1


def test_side_effect_tool_explicit_retry_safe_retries() -> None:
    contract = ToolContract(
        tool_id="retry_safe_tool",
        name="retry_safe_tool",
        description="retry safe",
        input_schema=ValueInput,
        output_schema=ValueOutput,
        error_mapping={},
        side_effects=True,
        retry_policy=ToolRetryPolicy(max_attempts=3, backoff_ms=0),
        side_effect_retry_safety=SideEffectRetrySafety.EXPLICITLY_RETRY_SAFE,
    )
    calls = {"n": 0}

    class FlakyExecutor:
        def execute(self, request: ToolExecutionRequest[BaseModel]) -> BaseModel:
            calls["n"] += 1
            if calls["n"] < 3:
                raise RuntimeError("transient")
            return ValueOutput(result=7)

    invoker = RuntimeToolInvoker(
        registry=FakeRegistry(contract),
        executor=FlakyExecutor(),
        scope_policy=AllowAllScopePolicy(),
    )
    state = _state_with_enforce_allow()
    request = ToolExecutionRequest(
        run_id="run_safe_retry",
        tool_id="retry_safe_tool",
        step_id="1",
        input=ValueInput(value=1),
    )
    result = invoker.invoke(state=state, agent_id="agent", request=request)
    assert result.success
    assert calls["n"] == 3


def test_side_effect_timeout_marks_uncertain_and_blocks_replay() -> None:
    class SlowExecutor:
        def execute(self, request: ToolExecutionRequest[BaseModel]) -> BaseModel:
            time.sleep(0.2)
            return ValueOutput(result=1)

    store = InMemoryIdempotencyStore()
    registry = ToolRegistry()
    _register_tool(registry, tool_id="slow_tool", side_effects=True, timeout_ms=50)
    coordinator = IdempotencyPreEffectCoordinator(idempotency_store=store)
    invoker = RuntimeToolInvoker(
        registry=registry,
        executor=SlowExecutor(),
        pre_effect_coordinator=coordinator,
    )
    state = _state_with_enforce_allow()
    request = _request(tool_id="slow_tool", key="timeout-key")

    result = invoker.invoke(state=state, agent_id="agent", request=request)
    assert result.success is False
    assert result.error is not None
    # T-IGX-023-A / OD-TLX-A: admitted side-effecting call that times out -> sanctioned ABANDONED
    # (roadmap section 3.0.5 "Abandonment"; Batch C a5f813a2c), superseding TIMEOUT.
    assert result.error.error_code == RuntimeErrorCode.ABANDONED
    assert result.error.error_message == "abandoned"
    assert store.get_status("tenant_test", "timeout-key") == InvocationStatus.UNCERTAIN

    with pytest.raises(InvocationUncertaintyError):
        invoker.invoke(state=state, agent_id="agent", request=request)


def test_validation_failure_before_claim_has_no_ledger_state() -> None:
    executor = CountingExecutor()
    store = InMemoryIdempotencyStore()
    registry = ToolRegistry()
    _register_tool(registry, tool_id="tool_a", side_effects=True)
    coordinator = IdempotencyPreEffectCoordinator(idempotency_store=store)
    invoker = RuntimeToolInvoker(
        registry=registry,
        executor=executor,
        pre_effect_coordinator=coordinator,
    )
    state = _state_with_enforce_allow()
    bad_request = ToolExecutionRequest(
        run_id="run1",
        step_id="step1",
        tool_id="tool_a",
        input=ValueOutput(result=1),
        idempotency_key="validation-key",
    )
    r1 = invoker.invoke(state=state, agent_id="agent", request=bad_request)
    r2 = invoker.invoke(state=state, agent_id="agent", request=bad_request)
    assert r1.success is False
    assert r2.success is False
    assert executor.calls == 0
    assert store.get_status("tenant_test", "validation-key") is None


def test_scope_denial_before_claim_leaves_ledger_untouched() -> None:
    executor = CountingExecutor()
    store = InMemoryIdempotencyStore()
    registry = ToolRegistry()
    _register_tool(registry, tool_id="tool_a", side_effects=True)
    coordinator = IdempotencyPreEffectCoordinator(idempotency_store=store)
    invoker = RuntimeToolInvoker(
        registry=registry,
        executor=executor,
        scope_policy=StaticToolScopePolicy(allowed_tools=set()),
        pre_effect_coordinator=coordinator,
    )
    state = DummyState()
    request = _request(key="scope-deny-key")

    with pytest.raises(ToolScopeViolationError):
        invoker.invoke(state=state, agent_id="agent", request=request)

    assert executor.calls == 0
    assert store.get_status("tenant_test", "scope-deny-key") is None

    with pytest.raises(ToolScopeViolationError):
        invoker.invoke(state=state, agent_id="agent", request=request)
    assert executor.calls == 0


def test_output_validation_failure_after_executor_marks_uncertain() -> None:
    external_effects = {"n": 0}

    class BadOutputExecutor:
        def execute(self, request: ToolExecutionRequest[ValueInput]) -> BaseModel:
            external_effects["n"] += 1
            return ValueInput(value=999)

    store = InMemoryIdempotencyStore()
    registry = ToolRegistry()
    _register_tool(registry, tool_id="tool_a", side_effects=True)
    coordinator = IdempotencyPreEffectCoordinator(idempotency_store=store)
    invoker = RuntimeToolInvoker(
        registry=registry,
        executor=BadOutputExecutor(),
        pre_effect_coordinator=coordinator,
    )
    state = _state_with_enforce_allow()
    request = _request(key="bad-output-key")

    result = invoker.invoke(state=state, agent_id="agent", request=request)
    assert result.success is False
    assert external_effects["n"] == 1
    assert store.get_status("tenant_test", "bad-output-key") == InvocationStatus.UNCERTAIN

    with pytest.raises(InvocationUncertaintyError):
        invoker.invoke(state=state, agent_id="agent", request=request)
    assert external_effects["n"] == 1


def test_mapped_validation_error_after_executor_marks_uncertain() -> None:
    external_effects = {"n": 0}

    class MutatingFailExecutor:
        def execute(self, request: ToolExecutionRequest[ValueInput]) -> ValueOutput:
            external_effects["n"] += 1
            raise ValueError("mutation already applied")

    store = InMemoryIdempotencyStore()
    registry = ToolRegistry()
    registry.register(
        contract=ToolContract(
            tool_id="tool_a",
            name="tool_a",
            description="tool_a",
            input_schema=ValueInput,
            output_schema=ValueOutput,
            error_mapping={ValueError: RuntimeErrorCode.VALIDATION_ERROR},
            side_effects=True,
        ),
        handler=DummyHandler(),
    )
    coordinator = IdempotencyPreEffectCoordinator(idempotency_store=store)
    invoker = RuntimeToolInvoker(
        registry=registry,
        executor=MutatingFailExecutor(),
        pre_effect_coordinator=coordinator,
    )
    state = _state_with_enforce_allow()
    request = _request(key="mapped-validation-key")

    result = invoker.invoke(state=state, agent_id="agent", request=request)
    assert result.success is False
    assert result.error is not None
    # T-IGX-023-A / OD-TLX-A: executor raised after effect admission -> sanctioned ABANDONED;
    # contract error_mapping (VALIDATION_ERROR) is intentionally not surfaced for such calls.
    assert result.error.error_code == RuntimeErrorCode.ABANDONED
    assert external_effects["n"] == 1
    assert store.get_status("tenant_test", "mapped-validation-key") == InvocationStatus.UNCERTAIN

    with pytest.raises(InvocationUncertaintyError):
        invoker.invoke(state=state, agent_id="agent", request=request)
    assert external_effects["n"] == 1


def test_unknown_executor_failure_marks_uncertain() -> None:
    calls = {"n": 0}

    class FailExecutor:
        def execute(self, request: ToolExecutionRequest[ValueInput]) -> ValueOutput:
            calls["n"] += 1
            raise RuntimeError("boom")

    store = InMemoryIdempotencyStore()
    registry = ToolRegistry()
    _register_tool(registry, tool_id="tool_a", side_effects=True)
    coordinator = IdempotencyPreEffectCoordinator(idempotency_store=store)
    invoker = RuntimeToolInvoker(
        registry=registry,
        executor=FailExecutor(),
        pre_effect_coordinator=coordinator,
    )
    state = _state_with_enforce_allow()
    request = _request(key="fail-key")

    result = invoker.invoke(state=state, agent_id="agent", request=request)
    assert result.success is False
    assert store.get_status("tenant_test", "fail-key") == InvocationStatus.UNCERTAIN

    with pytest.raises(InvocationUncertaintyError):
        invoker.invoke(state=state, agent_id="agent", request=request)
    assert calls["n"] == 1


def test_stale_owner_cannot_mark_uncertain() -> None:
    store = InMemoryIdempotencyStore()
    acquired = store.claim(
        "tenant-a",
        "uncertain-key",
        "owner-a",
        lease_seconds=30,
        operation_identity=None,
    )
    assert acquired.claim is not None
    stale_claim = InvocationClaim(
        tenant_id="tenant-a",
        key="uncertain-key",
        owner_id="owner-a",
        lease_expires_at=acquired.claim.lease_expires_at,
        fence=1,
    )
    entry = store._store[("tenant-a", "uncertain-key")]  # noqa: SLF001
    entry.claim = acquired.claim.model_copy(update={"fence": 2, "owner_id": "owner-b"})
    with pytest.raises(StaleClaimError):
        store.mark_uncertain_with_claim("tenant-a", "uncertain-key", stale_claim)


def test_active_claim_blocks_concurrent_owner() -> None:
    store = InMemoryIdempotencyStore()
    executor = CountingExecutor()
    invoker, _ = _idempotent_invoker(executor, store=store)
    state = _state_with_enforce_allow()
    request = _request()

    store.claim(
        "tenant_test",
        "key-x",
        "owner-a",
        lease_seconds=30,
        operation_identity=compute_invocation_operation_identity(request.tool_id, request.input),
    )
    with pytest.raises(ActiveInvocationClaimError):
        invoker.invoke(state=state, agent_id="agent", request=request)
    assert executor.calls == 0


def test_holder_without_operation_identity_fails_closed_with_conflict() -> None:
    store = InMemoryIdempotencyStore()
    executor = CountingExecutor()
    invoker, _ = _idempotent_invoker(executor, store=store)
    state = _state_with_enforce_allow()
    request = _request()

    store.claim("tenant_test", "key-x", "owner-a", lease_seconds=30)
    with pytest.raises(IdempotencyOperationConflictError):
        invoker.invoke(state=state, agent_id="agent", request=request)
    assert executor.calls == 0


def test_completed_replays_with_matching_operation_identity() -> None:
    store = InMemoryIdempotencyStore()
    executor = CountingExecutor()
    invoker, ledger = _idempotent_invoker(executor, store=store)
    state = _state_with_enforce_allow()
    request = _request()
    operation_identity = compute_invocation_operation_identity(
        request.tool_id,
        request.input,
    )

    invoker.invoke(state=state, agent_id="agent", request=request)
    outcome = ledger.claim(
        "tenant_test",
        "key-x",
        "owner-b",
        lease_seconds=30,
        operation_identity=operation_identity,
    )
    assert outcome.outcome == ClaimOutcome.REPLAY_COMPLETED


def _policy_bundle(*, action: str, tool_id: str, rule_id: str) -> object:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id=f"governance.{action}")
    env.policy_rules = PolicyRulesProfile(
        inline_rules=[
            {
                "rule_id": rule_id,
                "handler_id": "deny_tool",
                "resource_kind": "tool",
                "resource_id": tool_id,
                "action": action,
            }
        ],
        policy_enforcement_mode="enforce",
    )
    return wire_policy_bundle(env)


def _hitl_grant(*, bundle: object, key: str) -> DeclarativeHitlApprovalGrant:
    provenance = bundle.declarative_policy_runtime.provenance.rules_digest_sha256
    return DeclarativeHitlApprovalGrant(
        grant_id="grant-governance-first",
        invocation_scope_id="dhr_scope",
        task_id=_HITL_TASK_ID,
        run_id=_HITL_RUN_ID,
        step_id="step1",
        tool_id=_HITL_TOOL_ID,
        agent_id="agent",
        idempotency_key=key,
        matched_rule_ids=(_HITL_RULE_ID,),
        human_request_id="hr-governance-first",
        policy_provenance_digest=provenance,
        pause_id="pause-governance-first",
        approved_at="2026-08-30T00:00:00+00:00",
    )


def _governance_idempotent_invoker(
    executor: CountingExecutor,
    *,
    store: InMemoryIdempotencyStore | None = None,
) -> tuple[RuntimeToolInvoker, InMemoryIdempotencyStore]:
    ledger = store or InMemoryIdempotencyStore()
    registry = ToolRegistry()
    _register_tool(registry, tool_id=_HITL_TOOL_ID, side_effects=True)
    coordinator = IdempotencyPreEffectCoordinator(idempotency_store=ledger)
    invoker = RuntimeToolInvoker(
        registry=registry,
        executor=executor,
        pre_effect_coordinator=coordinator,
    )
    return invoker, ledger


def test_concurrent_governance_allow_executes_once() -> None:
    state = _state_with_enforce_allow()
    request = ToolExecutionRequest(
        run_id="run1",
        step_id="step1",
        tool_id=_HITL_TOOL_ID,
        input=ValueInput(value=3),
        idempotency_key="concurrency-key",
    )
    # Deterministic overlap: the owner stays inside the effect until the other caller
    # has been refused. All waits are bounded; a timeout fails the test, never hangs it.
    wait_s = 60.0
    barrier = threading.Barrier(2, timeout=wait_s)
    refused = threading.Event()
    errors: list[Exception] = []
    results: list[ToolExecutionResult[ValueOutput]] = []

    class _HoldingExecutor(CountingExecutor):
        def execute(self, request: ToolExecutionRequest[ValueInput]) -> ValueOutput:
            if not refused.wait(timeout=wait_s):
                raise AssertionError("second caller was not refused while owner held the effect")
            return super().execute(request)

    executor = _HoldingExecutor()
    invoker, _ = _governance_idempotent_invoker(executor)

    def worker() -> None:
        try:
            with _side_effect_safety_governed_scope():
                barrier.wait()
                results.append(
                    invoker.invoke(state=state, agent_id="agent", request=request),
                )
        except Exception as exc:
            errors.append(exc)
            if isinstance(exc, (ActiveInvocationClaimError, InvocationUncertaintyError)):
                refused.set()

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t1.start()
    t2.start()
    t1.join(timeout=wait_s * 2)
    t2.join(timeout=wait_s * 2)
    refused.set()  # release any straggler so a failure cannot leave threads blocked
    assert not t1.is_alive()
    assert not t2.is_alive()

    assert executor.calls == 1
    assert len(results) == 1
    assert len(errors) == 1
    assert isinstance(
        errors[0],
        (ActiveInvocationClaimError, InvocationUncertaintyError),
    )


def test_deny_then_allow_executes_once_without_cached_denial() -> None:
    executor = CountingExecutor()
    invoker, store = _governance_idempotent_invoker(executor)
    state = GovernanceDummyState()
    deny_bundle = _policy_bundle(
        action="deny",
        tool_id=_HITL_TOOL_ID,
        rule_id=_HITL_RULE_ID,
    )
    state.context.config.policy_bundle = deny_bundle
    request = ToolExecutionRequest(
        run_id=_HITL_RUN_ID,
        step_id="step1",
        tool_id=_HITL_TOOL_ID,
        input=ValueInput(value=4),
        idempotency_key="deny-then-allow-key",
    )

    with pytest.raises(DeclarativePolicyViolationError):
        invoker.invoke(state=state, agent_id="agent", request=request)
    assert executor.calls == 0
    assert store.get_status(state.tenant_id, "deny-then-allow-key") is None

    allow_env = ApplicationEnvironmentProfile.lab_defaults(profile_id="governance.allow")
    allow_env.policy_rules = PolicyRulesProfile(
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
    state.context.config.policy_bundle = wire_policy_bundle(allow_env)

    result = invoker.invoke(state=state, agent_id="agent", request=request)
    assert result.success
    assert executor.calls == 1
    assert store.get_status(state.tenant_id, "deny-then-allow-key") == InvocationStatus.COMPLETED


def test_hitl_resume_claims_and_executes_once() -> None:
    executor = CountingExecutor()
    invoker, store = _governance_idempotent_invoker(executor)
    state = GovernanceDummyState()
    bundle = _policy_bundle(
        action="require_hitl",
        tool_id=_HITL_TOOL_ID,
        rule_id=_HITL_RULE_ID,
    )
    state.context.config.policy_bundle = bundle
    base_request = ToolExecutionRequest(
        run_id=_HITL_RUN_ID,
        step_id="step1",
        tool_id=_HITL_TOOL_ID,
        input=ValueInput(value=7),
        idempotency_key="hitl-resume-key",
    )

    with pytest.raises(DeclarativePolicyHitlRequiredError):
        invoker.invoke(state=state, agent_id="agent", request=base_request)
    assert executor.calls == 0
    assert store.get_status(state.tenant_id, "hitl-resume-key") is None

    state.declarative_hitl_grant = _hitl_grant(
        bundle=bundle,
        key="hitl-resume-key",
    )
    request = maybe_assign_declarative_hitl_scope(
        base_request,
        state=state,
        assignment_state=DeclarativeHitlScopeAssignmentState(),
        unique_candidate=UniqueDeclarativeHitlCandidate(candidate_index=0),
        request_index=0,
    )
    first = invoker.invoke(state=state, agent_id="agent", request=request)
    assert first.success
    assert executor.calls == 1
    assert store.get_status(state.tenant_id, "hitl-resume-key") == InvocationStatus.COMPLETED

    replay = invoker.invoke(state=state, agent_id="agent", request=request)
    assert replay.success
    assert executor.calls == 1


def _deny_governance_bundle() -> object:
    return _policy_bundle(
        action="deny",
        tool_id=_HITL_TOOL_ID,
        rule_id=_HITL_RULE_ID,
    )


def _governance_request(
    *,
    value: int = 5,
    key: str = "admission-key",
    run_id: str = _HITL_RUN_ID,
) -> ToolExecutionRequest[ValueInput]:
    return ToolExecutionRequest(
        run_id=run_id,
        step_id="step1",
        tool_id=_HITL_TOOL_ID,
        input=ValueInput(value=value),
        idempotency_key=key,
    )


def test_invoke_is_canonical_execution_path() -> None:
    executor = CountingExecutor()
    invoker, _ = _governance_idempotent_invoker(executor)
    assert callable(invoker.invoke)
    assert not hasattr(invoker, "admit")
    assert not hasattr(invoker, "_execute_after_admission")


def test_governance_deny_cannot_bypass_via_invoke() -> None:
    executor = CountingExecutor()
    invoker, store = _governance_idempotent_invoker(executor)
    state = GovernanceDummyState()
    state.context.config.policy_bundle = _deny_governance_bundle()
    request = _governance_request()

    with pytest.raises(DeclarativePolicyViolationError):
        invoker.invoke(state=state, agent_id="agent", request=request)
    assert executor.calls == 0
    assert store.get_status(state.tenant_id, "admission-key") is None


def test_cross_operation_same_key_conflicts_on_invoke() -> None:
    executor = CountingExecutor()
    invoker, _ = _governance_idempotent_invoker(executor)
    state = GovernanceDummyState()
    allow_env = ApplicationEnvironmentProfile.lab_defaults(profile_id="governance.allow")
    allow_env.policy_rules = PolicyRulesProfile(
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
    state.context.config.policy_bundle = wire_policy_bundle(allow_env)
    request_x = _governance_request(value=3, key="cross-op-key")
    invoker.invoke(state=state, agent_id="agent", request=request_x)

    request_y = _governance_request(value=9, key="cross-op-key")
    with pytest.raises(IdempotencyOperationConflictError):
        invoker.invoke(state=state, agent_id="agent", request=request_y)
    assert executor.calls == 1


def test_replay_after_success_does_not_execute_again() -> None:
    executor = CountingExecutor()
    invoker, _ = _governance_idempotent_invoker(executor)
    state = GovernanceDummyState()
    allow_env = ApplicationEnvironmentProfile.lab_defaults(profile_id="governance.allow")
    allow_env.policy_rules = PolicyRulesProfile(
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
    state.context.config.policy_bundle = wire_policy_bundle(allow_env)
    request = _governance_request(key="replay-single-path-key")

    first = invoker.invoke(state=state, agent_id="agent", request=request)
    replay = invoker.invoke(state=state, agent_id="agent", request=request)
    assert first.success and replay.success
    assert first.output == replay.output
    assert executor.calls == 1


def test_post_claim_trace_failure_before_executor_still_executes_and_replays() -> None:
    executor = CountingExecutor()
    invoker, store = _idempotent_invoker(executor)
    state = TraceFailBeforeExecutorState()
    request = _request(key="r6-trace-before-executor")

    result = invoker.invoke(state=state, agent_id="agent", request=request)
    assert result.success
    assert executor.calls == 1
    assert store.get_status("tenant_test", "r6-trace-before-executor") == InvocationStatus.COMPLETED

    replay = invoker.invoke(state=state, agent_id="agent", request=request)
    assert replay.success
    assert executor.calls == 1


def test_post_claim_trace_failure_with_executor_failure_marks_uncertain() -> None:
    executor = FailingExecutor()
    invoker, store = _idempotent_invoker(executor)
    state = TraceFailBeforeExecutorState()
    request = _request(key="r6-trace-before-executor-fail")

    result = invoker.invoke(state=state, agent_id="agent", request=request)
    assert result.success is False
    assert store.get_status("tenant_test", "r6-trace-before-executor-fail") == InvocationStatus.UNCERTAIN

    with pytest.raises(InvocationUncertaintyError):
        invoker.invoke(state=state, agent_id="agent", request=request)


def test_submit_boundary_set_only_after_successful_submit() -> None:
    executor = CountingExecutor()
    store = InMemoryIdempotencyStore()
    registry = ToolRegistry()
    _register_tool(registry, tool_id="tool_a", side_effects=True)
    coordinator = IdempotencyPreEffectCoordinator(idempotency_store=store)
    invoker = SubmitBoundaryProbeInvoker(
        registry=registry,
        executor=executor,
        pre_effect_coordinator=coordinator,
    )
    state = _state_with_enforce_allow()
    request = _request(key="r6-submit-boundary")

    result = invoker.invoke(state=state, agent_id="agent", request=request)
    assert result.success
    assert invoker.boundary_before_submit is False
    assert executor.calls == 1


def test_defensive_pre_submit_failure_releases_the_claim() -> None:
    executor = CountingExecutor()
    store = InMemoryIdempotencyStore()
    registry = ToolRegistry()
    _register_tool(registry, tool_id="tool_a", side_effects=True)
    coordinator = IdempotencyPreEffectCoordinator(idempotency_store=store)
    invoker = PreSubmitFailureInvoker(
        registry=registry,
        executor=executor,
        pre_effect_coordinator=coordinator,
    )
    state = _state_with_enforce_allow()
    request = _request(key="r6-defensive-pre-submit")

    with pytest.raises(RuntimeError, match="unexpected pre-submit failure"):
        invoker.invoke(state=state, agent_id="agent", request=request)

    assert executor.calls == 0
    assert store.get_status("tenant_test", "r6-defensive-pre-submit") is None

    normal = RuntimeToolInvoker(registry=registry, executor=executor, pre_effect_coordinator=coordinator)
    first = normal.invoke(state=state, agent_id="agent", request=request)
    second = normal.invoke(state=state, agent_id="agent", request=request)

    assert first.success is True
    assert second.success is True
    assert executor.calls == 1


def test_independent_keys_execute_concurrently() -> None:
    executor = SlowCountingExecutor()
    invoker, store = _idempotent_invoker(executor)
    state = _state_with_enforce_allow()
    request_a = _request(key="r6-concurrent-a", value=2)
    request_b = _request(key="r6-concurrent-b", value=3)
    results: list[ToolExecutionResult[ValueOutput]] = []
    errors: list[Exception] = []

    def worker(request: ToolExecutionRequest[ValueInput]) -> None:
        try:
            with _side_effect_safety_governed_scope():
                results.append(
                    invoker.invoke(state=state, agent_id="agent", request=request),
                )
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=worker, args=(request_a,))
    t2 = threading.Thread(target=worker, args=(request_b,))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert not errors
    assert len(results) == 2
    assert all(result.success for result in results)
    assert executor.calls == 2
    assert executor.max_concurrent == 2
    assert store.get_status("tenant_test", "r6-concurrent-a") == InvocationStatus.COMPLETED
    assert store.get_status("tenant_test", "r6-concurrent-b") == InvocationStatus.COMPLETED


def test_post_claim_trace_failure_after_executor_marks_uncertain() -> None:
    executor = CountingExecutor()
    invoker, store = _idempotent_invoker(executor)
    state = TraceFailAfterExecutorState()
    request = _request(key="r5-trace-after-executor")

    result = invoker.invoke(state=state, agent_id="agent", request=request)
    assert result.success is False
    assert executor.calls == 1
    assert store.get_status("tenant_test", "r5-trace-after-executor") == InvocationStatus.UNCERTAIN

    with pytest.raises(InvocationUncertaintyError):
        invoker.invoke(state=state, agent_id="agent", request=request)
    assert executor.calls == 1


def test_on_post_claim_exception_before_effect_completes_not_started() -> None:
    store = InMemoryIdempotencyStore()
    coordinator = IdempotencyPreEffectCoordinator(idempotency_store=store)
    acquired = store.claim(
        "tenant_test",
        "r5-coordinator-not-started",
        "owner-r5",
        lease_seconds=30,
        operation_identity=compute_invocation_operation_identity("tool_a", ValueInput(value=1)),
    )
    assert acquired.claim is not None
    claim_context = PreEffectClaimContext(
        tenant_id="tenant_test",
        key="r5-coordinator-not-started",
        claim=acquired.claim,
    )
    contract = ToolContract(
        tool_id="tool_a",
        name="tool_a",
        description="tool_a",
        input_schema=ValueInput,
        output_schema=ValueOutput,
        error_mapping={},
        side_effects=True,
    )

    coordinator.on_post_claim_exception(
        claim_context=claim_context,
        contract=contract,
        effect_may_have_started=False,
    )
    assert store.get_status("tenant_test", "r5-coordinator-not-started") == InvocationStatus.COMPLETED
    cached = store.get_completed_result("tenant_test", "r5-coordinator-not-started")
    assert cached is not None
    assert cached.success is False
    assert cached.effect_certainty == ToolEffectCertainty.NOT_STARTED


def test_post_claim_escape_after_effect_boundary_marks_uncertain() -> None:
    executor = CountingExecutor()
    store = InMemoryIdempotencyStore()
    registry = ToolRegistry()
    _register_tool(registry, tool_id="tool_a", side_effects=True)
    coordinator = IdempotencyPreEffectCoordinator(idempotency_store=store)
    invoker = EscapeAfterEffectBoundaryInvoker(
        registry=registry,
        executor=executor,
        pre_effect_coordinator=coordinator,
    )
    state = _state_with_enforce_allow()
    request = _request(key="r5-escape-after-boundary")

    with pytest.raises(RuntimeError, match="unexpected escape after effect boundary"):
        invoker.invoke(state=state, agent_id="agent", request=request)

    assert executor.calls == 0
    assert store.get_status("tenant_test", "r5-escape-after-boundary") == InvocationStatus.UNCERTAIN

    with pytest.raises(InvocationUncertaintyError):
        invoker.invoke(state=state, agent_id="agent", request=request)
    assert executor.calls == 0


def test_on_post_claim_exception_after_effect_marks_uncertain() -> None:
    store = InMemoryIdempotencyStore()
    coordinator = IdempotencyPreEffectCoordinator(idempotency_store=store)
    acquired = store.claim(
        "tenant_test",
        "r5-coordinator-uncertain",
        "owner-r5",
        lease_seconds=30,
        operation_identity=compute_invocation_operation_identity("tool_a", ValueInput(value=1)),
    )
    assert acquired.claim is not None
    claim_context = PreEffectClaimContext(
        tenant_id="tenant_test",
        key="r5-coordinator-uncertain",
        claim=acquired.claim,
    )
    contract = ToolContract(
        tool_id="tool_a",
        name="tool_a",
        description="tool_a",
        input_schema=ValueInput,
        output_schema=ValueOutput,
        error_mapping={},
        side_effects=True,
    )

    coordinator.on_post_claim_exception(
        claim_context=claim_context,
        contract=contract,
        effect_may_have_started=True,
    )
    assert store.get_status("tenant_test", "r5-coordinator-uncertain") == InvocationStatus.UNCERTAIN


def test_post_claim_success_finalizes_completed_once() -> None:
    executor = CountingExecutor()
    invoker, store = _idempotent_invoker(executor)
    state = _state_with_enforce_allow()
    request = _request(key="r5-success-once")

    result = invoker.invoke(state=state, agent_id="agent", request=request)
    assert result.success
    assert executor.calls == 1
    assert store.get_status("tenant_test", "r5-success-once") == InvocationStatus.COMPLETED

    replay = invoker.invoke(state=state, agent_id="agent", request=request)
    assert replay.success
    assert executor.calls == 1


def test_close_shuts_down_execution_pool() -> None:
    executor = CountingExecutor()
    invoker, store = _idempotent_invoker(executor)
    state = _state_with_enforce_allow()
    request = _request(key="r6a-close-pool")

    result = invoker.invoke(state=state, agent_id="agent", request=request)
    assert result.success
    assert executor.calls == 1

    invoker.close()
    after_close = invoker.invoke(
        state=state,
        agent_id="agent",
        request=_request(key="r6a-close-pool-new"),
    )
    assert not after_close.success
    assert after_close.error is not None
    # T-IGX-023-A / OD-TLX-C Option A: current conservative fail-closed behaviour for a NEW call
    # after close() is ABANDONED ("abandoned"), executor never started, key UNCERTAIN (no blind
    # replay). The ThreadPoolExecutor message ("cannot schedule new futures after shutdown") is an
    # implementation detail and is intentionally not asserted.
    assert after_close.error.error_code == RuntimeErrorCode.ABANDONED
    assert after_close.error.error_message == "abandoned"
    assert executor.calls == 1
    assert store.get_status("tenant_test", "r6a-close-pool-new") == InvocationStatus.UNCERTAIN


def test_active_call_completes_during_close() -> None:
    executor = SlowCountingExecutor(delay_s=0.25)
    invoker, store = _idempotent_invoker(executor)
    state = _state_with_enforce_allow()
    request = _request(key="r6a-active-close")
    result_holder: dict[str, ToolExecutionResult[ValueOutput]] = {}
    errors: list[Exception] = []

    def invoke_worker() -> None:
        try:
            with _side_effect_safety_governed_scope():
                result_holder["result"] = invoker.invoke(
                    state=state,
                    agent_id="agent",
                    request=request,
                )
        except Exception as exc:
            errors.append(exc)

    worker = threading.Thread(target=invoke_worker)
    worker.start()
    time.sleep(0.05)
    invoker.close()
    worker.join(timeout=5.0)

    assert not errors
    assert worker.is_alive() is False
    assert result_holder["result"].success
    assert executor.calls == 1
    assert store.get_status("tenant_test", "r6a-active-close") == InvocationStatus.COMPLETED


def test_close_is_idempotent() -> None:
    invoker, _ = _idempotent_invoker(CountingExecutor())
    invoker.close()
    invoker.close()


def test_replay_before_close_preserves_exactly_once() -> None:
    executor = CountingExecutor()
    invoker, store = _idempotent_invoker(executor)
    state = _state_with_enforce_allow()
    request = _request(key="r6a-replay-before-close", value=7)

    first = invoker.invoke(state=state, agent_id="agent", request=request)
    replay = invoker.invoke(state=state, agent_id="agent", request=request)
    assert first.success and replay.success
    assert executor.calls == 1
    assert store.get_status("tenant_test", "r6a-replay-before-close") == InvocationStatus.COMPLETED

    invoker.close()
    replay_after_close = invoker.invoke(state=state, agent_id="agent", request=request)
    assert replay_after_close.success
    assert executor.calls == 1
    after_close = invoker.invoke(
        state=state,
        agent_id="agent",
        request=_request(key="r6a-replay-before-close-new", value=7),
    )
    assert not after_close.success
    assert after_close.error is not None
    # T-IGX-023-A / OD-TLX-C Option A: see test_close_shuts_down_execution_pool; the
    # ThreadPoolExecutor message substring is intentionally not asserted.
    assert after_close.error.error_code == RuntimeErrorCode.ABANDONED
    assert after_close.error.error_message == "abandoned"
    assert executor.calls == 1
    assert store.get_status("tenant_test", "r6a-replay-before-close-new") == InvocationStatus.UNCERTAIN


def test_post_close_uncertain_key_replay_is_blocked_without_executor_call() -> None:
    # T-IGX-023-A plan N2 (OD-TLX-C Option A): a key left UNCERTAIN by a post-close() call must
    # not be blindly replayed, also after close(); the executor is never invoked for it.
    executor = CountingExecutor()
    invoker, store = _idempotent_invoker(executor)
    state = _state_with_enforce_allow()
    request = _request(key="n2-post-close-poisoned")

    invoker.close()
    first = invoker.invoke(state=state, agent_id="agent", request=request)
    assert not first.success
    assert first.error is not None
    assert first.error.error_code == RuntimeErrorCode.ABANDONED
    assert store.get_status("tenant_test", "n2-post-close-poisoned") == InvocationStatus.UNCERTAIN
    assert executor.calls == 0

    with pytest.raises(InvocationUncertaintyError):
        invoker.invoke(state=state, agent_id="agent", request=request)
    assert executor.calls == 0
    assert store.get_status("tenant_test", "n2-post-close-poisoned") == InvocationStatus.UNCERTAIN
