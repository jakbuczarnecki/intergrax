# © Artur Czarnecki. All rights reserved.

import pytest
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
    reset_active_execution_identity,
)
from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter
from intergrax.runtime.execution.active_execution_budget import (
    bind_root_execution_budget,
    reset_active_execution_budget,
)
from intergrax.runtime.execution.budget.ledger import create_execution_budget_ledger
from intergrax.runtime.nexus.agents.catalog_declarative_invoker import (
    CatalogDeclarativeToolInvoker,
)
from intergrax.runtime.nexus.budget.budget_models import RunBudget
from intergrax.runtime.nexus.session.session_manager import SessionManager
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.registry import ToolRegistry
from intergrax.tools.tool_executor import ToolHandler
from pydantic import BaseModel
from testing_support.builder import tools_agent_make_contract
from testing_support.catalog_declarative_invoker import (
    build_catalog_declarative_invoker_from_registry,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]


class _In(BaseModel):
    value: int = 1


class _Out(BaseModel):
    result: int


class _EchoHandler(ToolHandler[_In, _Out]):
    def execute(self, request: ToolExecutionRequest[_In]) -> _Out:
        return _Out(result=request.input.value + 1)


TOOL_ID = "acp.echo_tool"


def _bind_catalog_execution(run_id: str) -> tuple[object, object]:
    execution_id = mint_execution_id()
    identity_token = bind_active_execution_identity(
        run_id=run_id,
        attempt_id=mint_attempt_id(),
        execution_id=execution_id,
    )
    budget_token = bind_root_execution_budget(
        execution_id=execution_id,
        ledger=create_execution_budget_ledger(RunBudget()),
    )
    return identity_token, budget_token


def _registry_with_tool() -> ToolRegistry:
    registry = ToolRegistry()
    contract = tools_agent_make_contract(TOOL_ID, _In, _Out)
    registry.register(contract, _EchoHandler())
    return registry


@pytest.mark.asyncio
async def test_catalog_declarative_invoker_routes_through_catalog() -> None:
    registry = _registry_with_tool()
    invoker = build_catalog_declarative_invoker_from_registry(registry)
    run_id = mint_run_id()
    identity_token, budget_token = _bind_catalog_execution(run_id)
    try:
        result = await invoker.invoke(
            tenant_id="tenant-1",
            run_id=str(run_id),
            task_id=str(mint_task_id()),
            agent_id="agent-a",
            tool_id=TOOL_ID,
            args={"value": 4},
            idempotency_key="key-1",
        )
    finally:
        reset_active_execution_budget(budget_token)
        reset_active_execution_identity(identity_token)
    assert result.status == "success"
    assert result.output == {"result": 5}


def test_catalog_declarative_invoker_builds_real_runtime_context() -> None:
    registry = _registry_with_tool()
    invoker = build_catalog_declarative_invoker_from_registry(registry)
    run_id = mint_run_id()
    task_id = mint_task_id()
    state = invoker._runtime_state(  # noqa: SLF001 — wiring verification
        tenant_id="tenant-1",
        run_id=str(run_id),
        task_id=str(task_id),
        agent_id="agent-a",
        user_id="",
    )
    assert isinstance(state.context.session_manager, SessionManager)
    assert isinstance(state.context.config.llm_adapter, LLMAdapter)


@pytest.mark.asyncio
async def test_catalog_declarative_invoker_bind_run_sets_session_user_id() -> None:
    registry = _registry_with_tool()
    invoker = CatalogDeclarativeToolInvoker(
        tool_invoker=build_catalog_declarative_invoker_from_registry(registry).tool_invoker,
    )
    invoker.bind_run(user_id="user-session-1")
    assert invoker.binding.user_id == "user-session-1"


# --- ECS-S5-39-MRP-F1: the host policy bundle reaches the run config of the invoker ----------


def _side_effect_contract(tool_id: str):  # noqa: ANN202
    import dataclasses

    return dataclasses.replace(tools_agent_make_contract(tool_id, _In, _Out), side_effects=True)


def _bundle_with_rule(tmp_path, *, tool_id: str, action: str):  # noqa: ANN001, ANN202
    from intergrax.applications._shared.policy_wiring import build_runtime_policy_bundle
    from intergrax.applications.contracts.environment_profile import PolicyRulesProfile
    from intergrax.runtime.policy.rules.evaluation import PolicyEnforcementMode

    rules = tmp_path / "rules.yaml"
    rules.write_text(
        f"- rule_id: test.{action}\n  handler_id: deny_tool\n  resource_kind: tool\n"
        f"  resource_id: {tool_id}\n  action: {action}\n",
        encoding="utf-8",
    )
    return build_runtime_policy_bundle(
        policy_rules=PolicyRulesProfile(
            rules_path=rules,
            policy_enforcement_mode=PolicyEnforcementMode.ENFORCE,
        ),
        discover_entry_points=False,
    )


def _state_for(invoker: CatalogDeclarativeToolInvoker):  # noqa: ANN202
    return invoker._runtime_state(  # noqa: SLF001 — wiring verification
        tenant_id="tenant-1",
        run_id=str(mint_run_id()),
        task_id=str(mint_task_id()),
        agent_id="agent-a",
        user_id="",
    )


def _gate(state, tool_id: str) -> None:  # noqa: ANN001
    from intergrax.runtime.policy.declarative_enforcer import resolve_declarative_policy_enforcer
    from intergrax.runtime.policy.declarative_tool_authorization_gate import (
        require_meaningful_side_effect_authorization,
    )

    require_meaningful_side_effect_authorization(
        contract=_side_effect_contract(tool_id),
        enforcer=resolve_declarative_policy_enforcer(state),
        run_id=state.run_id,
        agent_id="agent-a",
    )


def test_invoker_policy_bundle_reaches_run_config_and_authorizes_allowed_tool(tmp_path) -> None:  # noqa: ANN001
    from intergrax.runtime.policy.declarative_enforcer import resolve_declarative_policy_enforcer
    from intergrax.runtime.policy.rules.evaluation import PolicyEvaluationContext
    from intergrax.runtime.policy.rules.schema import PolicyRuleAction

    bundle = _bundle_with_rule(tmp_path, tool_id=TOOL_ID, action="allow")
    invoker = CatalogDeclarativeToolInvoker(
        tool_invoker=build_catalog_declarative_invoker_from_registry(_registry_with_tool()).tool_invoker,
        policy_bundle=bundle,
    )
    state = _state_for(invoker)
    assert state.context.config.policy_bundle is bundle
    _gate(state, TOOL_ID)  # authorized: no MeaningfulSideEffectAuthorizationRequiredError
    enforcer = resolve_declarative_policy_enforcer(state)
    assert enforcer is not None
    decision = enforcer.evaluate_tool_invocation(context=PolicyEvaluationContext(tool_id=TOOL_ID))
    assert decision.action is PolicyRuleAction.ALLOW


def test_invoker_without_policy_bundle_stays_not_configured() -> None:
    from intergrax.runtime.policy.side_effect_authorization_errors import (
        MeaningfulSideEffectAuthorizationRequiredError,
        SideEffectAuthorizationFailureReason,
    )

    invoker = build_catalog_declarative_invoker_from_registry(_registry_with_tool())
    assert invoker.policy_bundle is None
    state = _state_for(invoker)
    assert state.context.config.policy_bundle is None
    with pytest.raises(MeaningfulSideEffectAuthorizationRequiredError) as raised:
        _gate(state, TOOL_ID)
    assert raised.value.reason is SideEffectAuthorizationFailureReason.NOT_CONFIGURED


def test_invoker_policy_bundle_denies_tool_its_rules_deny(tmp_path) -> None:  # noqa: ANN001
    from intergrax.runtime.policy.declarative_enforcer import resolve_declarative_policy_enforcer
    from intergrax.runtime.policy.rules.evaluation import PolicyEvaluationContext
    from intergrax.runtime.policy.rules.schema import PolicyRuleAction

    bundle = _bundle_with_rule(tmp_path, tool_id=TOOL_ID, action="deny")
    invoker = CatalogDeclarativeToolInvoker(
        tool_invoker=build_catalog_declarative_invoker_from_registry(_registry_with_tool()).tool_invoker,
        policy_bundle=bundle,
    )
    enforcer = resolve_declarative_policy_enforcer(_state_for(invoker))
    assert enforcer is not None
    decision = enforcer.evaluate_tool_invocation(context=PolicyEvaluationContext(tool_id=TOOL_ID))
    assert decision.action is PolicyRuleAction.DENY
    assert decision.enforced is True
    # A rule is scoped to its own tool: it does not match another tool.
    other = enforcer.evaluate_tool_invocation(context=PolicyEvaluationContext(tool_id="other.tool"))
    assert other.matched_rule_ids == ()


def test_declarative_gate_alone_passes_side_effect_tool_without_matching_rule(tmp_path) -> None:  # noqa: ANN001
    """Proves ONLY the declarative gate; other fail-closed checks (grant, side-effect port) are not covered.

    Pins EXISTING engine semantics, not an accepted default.

    ``DeclarativePolicyEnforcer.evaluate_tool_invocation`` returns ALLOW when no rule applies
    (declarative_enforcer.py) and ``require_meaningful_side_effect_authorization`` only requires an
    ENFORCE-mode enforcer. So once a bundle is carried, a side-effecting tool with NO matching rule
    passes the gate. Deciding whether that default is acceptable is reserved to the Operator; if the
    engine or the gate is changed, this test must change with that decision.
    """
    from intergrax.runtime.policy.declarative_enforcer import resolve_declarative_policy_enforcer
    from intergrax.runtime.policy.rules.evaluation import PolicyEvaluationContext
    from intergrax.runtime.policy.rules.schema import PolicyRuleAction

    bundle = _bundle_with_rule(tmp_path, tool_id="some.other.tool", action="allow")
    invoker = CatalogDeclarativeToolInvoker(
        tool_invoker=build_catalog_declarative_invoker_from_registry(_registry_with_tool()).tool_invoker,
        policy_bundle=bundle,
    )
    state = _state_for(invoker)
    _gate(state, TOOL_ID)  # no rule names TOOL_ID, and the gate does not raise
    enforcer = resolve_declarative_policy_enforcer(state)
    assert enforcer is not None
    decision = enforcer.evaluate_tool_invocation(context=PolicyEvaluationContext(tool_id=TOOL_ID))
    assert decision.action is PolicyRuleAction.ALLOW
    assert decision.matched_rule_ids == ()


# --- TLXV3-NV-3: a rule that names a side-effect tool decides whether the tool runs --------------


class _CountingEchoHandler(ToolHandler[_In, _Out]):
    def __init__(self) -> None:
        self.calls = 0

    def execute(self, request: ToolExecutionRequest[_In]) -> _Out:
        self.calls += 1
        return _Out(result=request.input.value + 1)


async def _invoke_side_effect_tool(tmp_path, *, action: str):  # noqa: ANN001, ANN202
    from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
    from intergrax.runtime.nexus.tools.registry_tool_executor import RegistryToolExecutor
    from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore

    registry = ToolRegistry()
    handler = _CountingEchoHandler()
    registry.register(_side_effect_contract(TOOL_ID), handler)
    invoker = CatalogDeclarativeToolInvoker(
        tool_invoker=RuntimeToolInvoker(
            registry=registry, executor=RegistryToolExecutor(registry)
        ).with_idempotency_store(InMemoryIdempotencyStore()),
        policy_bundle=_bundle_with_rule(tmp_path, tool_id=TOOL_ID, action=action),
    )
    from testing_support.builder import canonical_governed_execution_scope

    invoker.bind_run(user_id="principal-nv3")
    with canonical_governed_execution_scope(
        str(mint_run_id()),
        governance_tenant_id="tenant-1",
        governance_principal_id="principal-nv3",
    ) as run_id:
        result = await invoker.invoke(
            tenant_id="tenant-1",
            run_id=str(run_id),
            task_id=str(mint_task_id()),
            agent_id="agent-a",
            tool_id=TOOL_ID,
            args={"value": 4},
            idempotency_key="nv3-key",
        )
    return result, handler


@pytest.mark.asyncio
async def test_rule_allowing_a_side_effect_tool_executes_it_once(tmp_path) -> None:  # noqa: ANN001
    result, handler = await _invoke_side_effect_tool(tmp_path, action="allow")
    assert result.status == "success", result.error
    assert handler.calls == 1


@pytest.mark.asyncio
async def test_rule_denying_a_side_effect_tool_executes_nothing(tmp_path) -> None:  # noqa: ANN001
    result, handler = await _invoke_side_effect_tool(tmp_path, action="deny")
    assert result.status != "success"
    assert result.error is not None and "rules=test.deny" in result.error
    assert handler.calls == 0
