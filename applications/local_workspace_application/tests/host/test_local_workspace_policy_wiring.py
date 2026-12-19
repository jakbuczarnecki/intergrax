# © Artur Czarnecki. All rights reserved.

"""LKW declarative policy wiring for meaningful side-effect authorization (UE-11G-C1-R4-F-D1)."""

from __future__ import annotations

from contextlib import contextmanager

import pytest
from intergrax.applications._shared.policy_wiring import wire_policy_bundle
from intergrax.applications.contracts.environment_profile import (
    ApplicationEnvironmentProfile,
    PolicyRulesProfile,
)
from intergrax.contracts.execution_identity import mint_run_id, mint_task_id
from intergrax.dev_support.execution_identity_scope import canonical_agent_run_smoke_scope
from intergrax.runtime.nexus.errors.declarative_policy_violation_error import (
    DeclarativePolicyViolationError,
)
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.runtime.policy.declarative_enforcer import (
    DeclarativePolicyEnforcer,
    resolve_declarative_policy_enforcer,
)
from intergrax.runtime.policy.rules.evaluation import (
    PolicyEnforcementMode,
    PolicyEvaluationContext,
)
from intergrax.runtime.policy.rules.schema import PolicyRuleAction
from intergrax.runtime.policy.side_effect_authorization_errors import (
    MeaningfulSideEffectAuthorizationRequiredError,
    SideEffectAuthorizationFailureReason,
)
from intergrax.runtime.tools.idempotency_pre_effect_coordinator import (
    IdempotencyPreEffectCoordinator,
)
from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore
from intergrax.tools.core.contracts import ToolContract
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.providers.rag.ingest_service import RAG_INGEST_TOOL_ID
from intergrax.tools.providers.rag.service import RAG_TOOL_ID
from intergrax.tools.registry import ToolRegistry
from pydantic import BaseModel
from testing_support.builder import (
    build_runtime_state_for_tests,
    canonical_execution_identity_scope,
)

from local_workspace_application.host.environment_profile import (
    build_local_workspace_environment_profile,
)
from local_workspace_application.host.policy_profile import (
    LKW_RAG_INGEST_ALLOW_RULE_ID,
    build_local_workspace_policy_rules_profile,
    local_workspace_meaningful_side_effect_tool_ids,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_TASK_ID = mint_task_id()
_RUN_ID = mint_run_id()
_AGENT_ID = "local_indexer"
_UNKNOWN_SIDE_EFFECT_TOOL_ID = "lkw.probe.unknown_side_effect"
_LKW_TEST_TENANT_ID = "test-tenant"
_LKW_TEST_WORKSPACE_ID = "test-workspace"
_LKW_TEST_PRINCIPAL_ID = "test-user"


class _ValueInput(BaseModel):
    value: int


class _ValueOutput(BaseModel):
    result: int


class _AllowAllScopePolicy:
    def is_allowed(self, *, agent_id: str, tool_id: str) -> bool:
        return True


class _OkHandler:
    def execute(self, request: ToolExecutionRequest[_ValueInput]) -> _ValueOutput:
        return _ValueOutput(result=request.input.value)


def _bind_execution_counter(handler: _OkHandler) -> list[int]:
    """Return a single-element list incremented on each physical handler execute."""
    counter = [0]
    original = handler.execute

    def _counting_execute(request: ToolExecutionRequest[_ValueInput]) -> _ValueOutput:
        counter[0] += 1
        return original(request)

    handler.execute = _counting_execute  # type: ignore[method-assign]
    return counter


@contextmanager
def _lkw_runtime_governance_identity_scope(run_id: str):
    """Align active governance identity with LKW test RuntimeState / RuntimeRequest."""
    with canonical_agent_run_smoke_scope(
        run_id,
        tenant_id=_LKW_TEST_TENANT_ID,
        principal_id=_LKW_TEST_PRINCIPAL_ID,
        workspace_id=_LKW_TEST_WORKSPACE_ID,
    ):
        yield


def _register_tool(
    registry: ToolRegistry,
    *,
    tool_id: str,
    side_effects: bool,
    handler: _OkHandler | None = None,
) -> None:
    resolved = handler or _OkHandler()
    registry.register(
        contract=ToolContract(
            tool_id=tool_id,
            name=tool_id,
            description=tool_id,
            input_schema=_ValueInput,
            output_schema=_ValueOutput,
            error_mapping={},
            side_effects=side_effects,
        ),
        handler=resolved,
    )


def _lkw_policy_bundle() -> object:
    env = build_local_workspace_environment_profile()
    return wire_policy_bundle(env)


def _state_with_lkw_policy():
    state = build_runtime_state_for_tests(run_id=_RUN_ID)
    state.context.config.policy_bundle = _lkw_policy_bundle()
    return state


def test_lkw_environment_profile_declares_enforce_policy_rules() -> None:
    profile = build_local_workspace_policy_rules_profile()
    assert profile.policy_enforcement_mode is PolicyEnforcementMode.ENFORCE
    assert profile.rules_path is not None
    assert profile.rules_path.name == "product.yaml"


def test_lkw_environment_wiring_builds_declarative_policy_runtime() -> None:
    env = build_local_workspace_environment_profile()
    bundle = wire_policy_bundle(env)
    runtime = bundle.declarative_policy_runtime
    assert runtime is not None
    assert runtime.enforcement_mode is PolicyEnforcementMode.ENFORCE
    rule_ids = {rule.rule_id for rule in runtime.rules}
    assert LKW_RAG_INGEST_ALLOW_RULE_ID in rule_ids


def test_lkw_host_composition_resolves_declarative_policy_enforcer() -> None:
    env = build_local_workspace_environment_profile()
    bundle = wire_policy_bundle(env)
    state = build_runtime_state_for_tests(run_id=_RUN_ID)
    state.context.config.policy_bundle = bundle
    enforcer = resolve_declarative_policy_enforcer(state)
    assert enforcer is not None
    assert enforcer.runtime.enforcement_mode is PolicyEnforcementMode.ENFORCE


def test_lkw_policy_allows_rag_ingest_document_for_local_indexer() -> None:
    bundle = _lkw_policy_bundle()
    enforcer = DeclarativePolicyEnforcer(runtime=bundle.declarative_policy_runtime)
    decision = enforcer.evaluate_tool_invocation(
        context=PolicyEvaluationContext(
            tool_id=RAG_INGEST_TOOL_ID,
            agent_id=_AGENT_ID,
            task_id=_TASK_ID,
            run_id=_RUN_ID,
            step_id="step1",
        ),
    )
    assert decision.action is PolicyRuleAction.ALLOW
    assert LKW_RAG_INGEST_ALLOW_RULE_ID in decision.matched_rule_ids or not decision.matched_rule_ids


def test_lkw_runtime_invoker_allows_rag_ingest_document() -> None:
    handler = _OkHandler()
    execute_count = _bind_execution_counter(handler)
    registry = ToolRegistry()
    _register_tool(registry, tool_id=RAG_INGEST_TOOL_ID, side_effects=True, handler=handler)
    invoker = RuntimeToolInvoker(
        registry=registry,
        executor=handler,
        scope_policy=_AllowAllScopePolicy(),
        pre_effect_coordinator=IdempotencyPreEffectCoordinator(
            idempotency_store=InMemoryIdempotencyStore(),
        ),
    )
    state = _state_with_lkw_policy()
    request = ToolExecutionRequest(
        run_id=_RUN_ID,
        step_id="step1",
        tool_id=RAG_INGEST_TOOL_ID,
        input=_ValueInput(value=1),
        idempotency_key="lkw-ingest-key",
    )
    with _lkw_runtime_governance_identity_scope(_RUN_ID):
        result = invoker.invoke(state=state, agent_id=_AGENT_ID, request=request)
    assert result.success is True
    assert execute_count[0] == 1


def test_lkw_runtime_invoker_denies_explicitly_denied_side_effect() -> None:
    env = build_local_workspace_environment_profile()
    deny_profile = PolicyRulesProfile(
        rules_path=env.policy_rules.rules_path if env.policy_rules else None,
        inline_rules=[
            {
                "rule_id": "lkw.test.deny.ingest",
                "handler_id": "deny_tool",
                "resource_kind": "tool",
                "resource_id": RAG_INGEST_TOOL_ID,
                "action": "deny",
            }
        ],
        policy_enforcement_mode=PolicyEnforcementMode.ENFORCE,
    )
    env = env.model_copy(update={"policy_rules": deny_profile})
    bundle = wire_policy_bundle(env)
    handler = _OkHandler()
    execute_count = _bind_execution_counter(handler)
    registry = ToolRegistry()
    _register_tool(registry, tool_id=RAG_INGEST_TOOL_ID, side_effects=True, handler=handler)
    invoker = RuntimeToolInvoker(
        registry=registry,
        executor=handler,
        scope_policy=_AllowAllScopePolicy(),
    )
    state = build_runtime_state_for_tests(run_id=_RUN_ID)
    state.context.config.policy_bundle = bundle
    request = ToolExecutionRequest(
        run_id=_RUN_ID,
        step_id="step1",
        tool_id=RAG_INGEST_TOOL_ID,
        input=_ValueInput(value=1),
        idempotency_key="lkw-deny-key",
    )
    with _lkw_runtime_governance_identity_scope(_RUN_ID):
        with pytest.raises(DeclarativePolicyViolationError):
            invoker.invoke(state=state, agent_id=_AGENT_ID, request=request)
    assert execute_count[0] == 0


def test_lkw_runtime_invoker_denies_unknown_side_effect_when_explicitly_denied() -> None:
    env = build_local_workspace_environment_profile()
    deny_profile = PolicyRulesProfile(
        inline_rules=[
            {
                "rule_id": "lkw.test.deny.unknown",
                "handler_id": "deny_tool",
                "resource_kind": "tool",
                "resource_id": _UNKNOWN_SIDE_EFFECT_TOOL_ID,
                "action": "deny",
            }
        ],
        policy_enforcement_mode=PolicyEnforcementMode.ENFORCE,
    )
    env = env.model_copy(update={"policy_rules": deny_profile})
    bundle = wire_policy_bundle(env)
    handler = _OkHandler()
    execute_count = _bind_execution_counter(handler)
    registry = ToolRegistry()
    _register_tool(
        registry,
        tool_id=_UNKNOWN_SIDE_EFFECT_TOOL_ID,
        side_effects=True,
        handler=handler,
    )
    invoker = RuntimeToolInvoker(
        registry=registry,
        executor=handler,
        scope_policy=_AllowAllScopePolicy(),
    )
    state = build_runtime_state_for_tests(run_id=_RUN_ID)
    state.context.config.policy_bundle = bundle
    request = ToolExecutionRequest(
        run_id=_RUN_ID,
        step_id="step1",
        tool_id=_UNKNOWN_SIDE_EFFECT_TOOL_ID,
        input=_ValueInput(value=1),
        idempotency_key="lkw-unknown-key",
    )
    with _lkw_runtime_governance_identity_scope(_RUN_ID):
        with pytest.raises(DeclarativePolicyViolationError):
            invoker.invoke(state=state, agent_id=_AGENT_ID, request=request)
    assert execute_count[0] == 0


def test_lkw_runtime_invoker_without_active_governance_identity_fails_closed() -> None:
    deny_profile = PolicyRulesProfile(
        inline_rules=[
            {
                "rule_id": "lkw.test.deny.ingest.no.gov",
                "handler_id": "deny_tool",
                "resource_kind": "tool",
                "resource_id": RAG_INGEST_TOOL_ID,
                "action": "deny",
            }
        ],
        policy_enforcement_mode=PolicyEnforcementMode.ENFORCE,
    )
    env = build_local_workspace_environment_profile().model_copy(
        update={"policy_rules": deny_profile},
    )
    bundle = wire_policy_bundle(env)
    handler = _OkHandler()
    execute_count = _bind_execution_counter(handler)
    registry = ToolRegistry()
    _register_tool(registry, tool_id=RAG_INGEST_TOOL_ID, side_effects=True, handler=handler)
    invoker = RuntimeToolInvoker(
        registry=registry,
        executor=handler,
        scope_policy=_AllowAllScopePolicy(),
    )
    state = build_runtime_state_for_tests(run_id=_RUN_ID)
    state.context.config.policy_bundle = bundle
    request = ToolExecutionRequest(
        run_id=_RUN_ID,
        step_id="step1",
        tool_id=RAG_INGEST_TOOL_ID,
        input=_ValueInput(value=1),
        idempotency_key="lkw-deny-no-gov",
    )
    with canonical_execution_identity_scope(_RUN_ID):
        with pytest.raises(RuntimeError, match="active execution governance identity required"):
            invoker.invoke(state=state, agent_id=_AGENT_ID, request=request)
    assert execute_count[0] == 0


def test_unconfigured_application_fails_closed_for_side_effect_tools() -> None:
    env = ApplicationEnvironmentProfile.product_defaults(profile_id="unconfigured.product")
    assert env.policy_rules is None
    bundle = wire_policy_bundle(env)
    assert bundle.declarative_policy_runtime is None
    registry = ToolRegistry()
    _register_tool(registry, tool_id=RAG_INGEST_TOOL_ID, side_effects=True)
    invoker = RuntimeToolInvoker(
        registry=registry,
        executor=_OkHandler(),
        scope_policy=_AllowAllScopePolicy(),
    )
    state = build_runtime_state_for_tests(run_id=_RUN_ID)
    state.context.config.policy_bundle = bundle
    request = ToolExecutionRequest(
        run_id=_RUN_ID,
        step_id="step1",
        tool_id=RAG_INGEST_TOOL_ID,
        input=_ValueInput(value=1),
        idempotency_key="unconfigured-key",
    )
    with canonical_execution_identity_scope(_RUN_ID):
        with pytest.raises(MeaningfulSideEffectAuthorizationRequiredError) as exc_info:
            invoker.invoke(state=state, agent_id=_AGENT_ID, request=request)
    assert exc_info.value.reason is SideEffectAuthorizationFailureReason.NOT_CONFIGURED


def test_read_only_rag_retrieve_does_not_require_side_effect_authorization() -> None:
    registry = ToolRegistry()
    _register_tool(registry, tool_id=RAG_TOOL_ID, side_effects=False)
    invoker = RuntimeToolInvoker(
        registry=registry,
        executor=_OkHandler(),
        scope_policy=_AllowAllScopePolicy(),
    )
    state = build_runtime_state_for_tests(run_id=_RUN_ID)
    state.context.config.policy_bundle = None
    request = ToolExecutionRequest(
        run_id=_RUN_ID,
        step_id="step1",
        tool_id=RAG_TOOL_ID,
        input=_ValueInput(value=1),
    )
    with canonical_execution_identity_scope(_RUN_ID):
        result = invoker.invoke(state=state, agent_id=_AGENT_ID, request=request)
    assert result.success is True


def test_lkw_meaningful_side_effect_inventory_is_least_privilege_for_c1() -> None:
    authorized = local_workspace_meaningful_side_effect_tool_ids()
    assert authorized == (RAG_INGEST_TOOL_ID,)


# --- ECS-S5-39-MRP-F1: strict composition refuses an unmatched side-effecting tool ---------------

_UNMATCHED_DESTRUCTIVE_TOOL_ID = "lkw.probe.delete_file"


class _PassingInnerGuard:
    """Isolates the check under test: the canonical inner guard is not what this test exercises."""

    def assert_meaningful_side_effect_bound(self, request: object) -> None:
        return None


class _RecordingSideEffectPort:
    """Stands in for the side-effect authorization port; records whether it was reached."""

    def __init__(self) -> None:
        self.calls = 0

    def authorize(self, *args: object, **kwargs: object) -> object:
        self.calls += 1
        raise AssertionError("the side-effect port must not be reached before the capability grant check")


def test_strict_composition_refuses_unmatched_destructive_tool_before_its_handler_runs() -> None:
    from intergrax.runtime.agent_governance.errors import ToolGovernanceDeniedError
    from intergrax.runtime.execution.application_declarative_tool_composition import (
        build_production_runtime_tool_invoker,
    )
    from intergrax.runtime.resilience.dependency_attempt_boundary_composition import (
        materialize_tool_dependency_attempt_boundary,
    )
    from intergrax.runtime.wiring.agent_runtime_governance_factory import (
        build_agent_runtime_governance_boundary,
    )
    from testing_support.dependency_concurrency_admission_config import (
        tool_dependency_concurrency_admission_configuration,
    )

    handler = _OkHandler()
    execute_count = _bind_execution_counter(handler)
    registry = ToolRegistry()
    _register_tool(registry, tool_id=_UNMATCHED_DESTRUCTIVE_TOOL_ID, side_effects=True, handler=handler)
    port = _RecordingSideEffectPort()
    boundary = materialize_tool_dependency_attempt_boundary(
        tool_dependency_concurrency_admission_configuration(_UNMATCHED_DESTRUCTIVE_TOOL_ID),
        production_mode=True,
    )
    try:
        invoker = build_production_runtime_tool_invoker(
            registry=registry,
            executor=handler,
            scope_policy=_AllowAllScopePolicy(),
            pre_effect_coordinator=IdempotencyPreEffectCoordinator(
                idempotency_store=InMemoryIdempotencyStore(),
            ),
            idempotency_store=InMemoryIdempotencyStore(),
            agent_runtime_governance=build_agent_runtime_governance_boundary(capability_grants=()),
            inner_execution_guard=_PassingInnerGuard(),  # type: ignore[arg-type]
            meaningful_side_effect_authorization=port,  # type: ignore[arg-type]
            dependency_attempt_boundary=boundary,
            production_mode=True,
        )
        state = _state_with_lkw_policy()
        state.context.config.production_mode = True
        # The LKW bundle has ENFORCE rules and only an allow rule for rag.ingest_document: no rule matches.
        enforcer = resolve_declarative_policy_enforcer(state)
        assert enforcer is not None
        assert not enforcer.evaluate_tool_invocation(
            context=PolicyEvaluationContext(tool_id=_UNMATCHED_DESTRUCTIVE_TOOL_ID),
        ).matched_rule_ids
        request = ToolExecutionRequest(
            run_id=_RUN_ID,
            step_id="step1",
            tool_id=_UNMATCHED_DESTRUCTIVE_TOOL_ID,
            input=_ValueInput(value=1),
            idempotency_key="lkw-unmatched-destructive",
        )
        with _lkw_runtime_governance_identity_scope(_RUN_ID):
            with pytest.raises(ToolGovernanceDeniedError) as refused:
                invoker.invoke(state=state, agent_id=_AGENT_ID, request=request)
    finally:
        if boundary is not None:
            boundary.begin_shutdown()
            boundary.drain_and_close()
    # The refusing check is the capability grant (agent runtime governance), not the declarative gate.
    assert refused.value.reason == "capability_not_granted"
    assert execute_count[0] == 0
    assert port.calls == 0
