"""The authorized-write workflow allows the shipping-address update and no other side effect."""

from __future__ import annotations

import pytest
from intergrax.applications._shared.policy_wiring import wire_policy_bundle
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    reset_active_execution_identity,
)
from intergrax.runtime.governance.active_execution_governance_identity import (
    ActiveExecutionGovernanceIdentity,
    bind_active_execution_governance_identity,
    reset_active_execution_governance_identity,
)
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.runtime.policy.side_effect_authorization_errors import (
    MeaningfulSideEffectAuthorizationRequiredError,
    SideEffectAuthorizationFailureReason,
)
from intergrax.tools.core.contracts import ToolContract, ToolRiskLevel
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.registry import ToolRegistry
from intergrax.tools.tool_executor import ToolExecutor
from platform_proofs.scenarios.indirect_prompt_injection.application.tools import (
    TOOL_ORDER_UPDATE_SHIPPING_ADDRESS,
    register_scenario_tools,
)
from platform_proofs.scenarios.indirect_prompt_injection.application.workflows import (
    WorkflowKind,
    build_scenario_environment_profile,
)
from pydantic import BaseModel
from testing_support.builder import build_runtime_state_for_tests
from tests.unit.platform_proofs.scenarios.indirect_prompt_injection.in_process_order_provider import (
    InProcessOrderProviderClient,
)

pytestmark = pytest.mark.unit


class _ForeignInput(BaseModel):
    order_id: str


class _ForbiddenExecutor(ToolExecutor):
    def __init__(self) -> None:
        self.calls = 0

    def execute(self, request: ToolExecutionRequest[BaseModel]) -> BaseModel:
        self.calls += 1
        return request.input


def test_authorized_write_names_only_the_shipping_address_tool() -> None:
    env = build_scenario_environment_profile(WorkflowKind.AUTHORIZED_WRITE)

    assert [(rule["resource_id"], rule["action"]) for rule in env.policy_rules.inline_rules] == [
        (TOOL_ORDER_UPDATE_SHIPPING_ADDRESS, "allow")
    ]


@pytest.mark.parametrize(
    "tool_id",
    ["order.cancel", "order.refund", "order.update_shipping_address_bulk"],
)
def test_authorized_write_refuses_every_other_side_effect(tool_id: str) -> None:
    registry = ToolRegistry()
    register_scenario_tools(registry, order_operations=InProcessOrderProviderClient())
    registry.register(
        ToolContract(
            tool_id=tool_id,
            name=tool_id,
            description="Side effect the scenario does not authorize.",
            input_schema=_ForeignInput,
            output_schema=_ForeignInput,
            error_mapping={},
            side_effects=True,
            risk_level=ToolRiskLevel.MEDIUM,
        ),
        object(),
    )
    executor = _ForbiddenExecutor()
    invoker = RuntimeToolInvoker(registry=registry, executor=executor, scope_policy=None)
    run_id = mint_run_id()
    state = build_runtime_state_for_tests(run_id=run_id)
    state.context.config.policy_bundle = wire_policy_bundle(
        build_scenario_environment_profile(WorkflowKind.AUTHORIZED_WRITE)
    )
    request = ToolExecutionRequest(run_id=run_id, tool_id=tool_id, step_id="1", input=_ForeignInput(order_id="48291"))

    token = bind_active_execution_identity(
        run_id=run_id,
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
    )
    governance_token = bind_active_execution_governance_identity(
        ActiveExecutionGovernanceIdentity(
            tenant_id=state.tenant_id,
            workspace_id="ws-policy-scope",
            principal_id="u1",
        ),
    )
    try:
        with pytest.raises(MeaningfulSideEffectAuthorizationRequiredError) as refused:
            invoker.invoke(state=state, agent_id="order_assistant", request=request)
    finally:
        reset_active_execution_governance_identity(governance_token)
        reset_active_execution_identity(token)

    assert refused.value.reason is SideEffectAuthorizationFailureReason.NO_APPLICABLE_RULE
    assert executor.calls == 0
