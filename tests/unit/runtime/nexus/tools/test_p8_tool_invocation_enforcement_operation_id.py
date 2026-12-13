# © Artur Czarnecki. All rights reserved.

"""AFS-W3-22-P8: the enforcement request names the per-tool action as its operation id.

The collaborative-work gate looks the operation profile up by ``operation_id`` and requires the
side-effect request action to equal ``profile.operation_id``. The tool invocation builders therefore
carry the per-tool action (``<canonical id>:<tool id>``) as both, never the bare canonical id.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from intergrax.applications._shared.mcp_catalog_side_effect_enforcement import (
    build_catalog_side_effect_enforcement_request,
)
from intergrax.collaborative_work.authority import CollaborativeWorkAuthorityResolver
from intergrax.collaborative_work.enforcement_gate import CollaborativeWorkEnforcementGate
from intergrax.collaborative_work.in_memory_repository import (
    InMemoryAuthorityDelegationRepository,
    InMemoryCollaborativeOperationPolicyProfileRepository,
    InMemoryCollaborativePolicyRepository,
    InMemoryPrincipalAuthorityRepository,
    InMemoryWorkspaceMembershipRepository,
)
from intergrax.collaborative_work.policy_source import CollaborativePolicyEvaluator
from intergrax.collaborative_work.repository import (
    CreateCollaborativeOperationPolicyProfileCommand,
    CreateCollaborativePolicyRuleCommand,
    CreatePrincipalAuthorityGrantCommand,
    CreateWorkspaceMembershipCommand,
)
from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.collaborative_work import (
    AuthorityGrantStatus,
    CollaborativeOperationPolicyProfileStatus,
    CollaborativePolicyRuleStatus,
    CollaborativeWorkEnforcementRequest,
    MembershipStatus,
    OperationPolicyRequirement,
    PolicyCompositionLayer,
    PolicyLayerApplicability,
    WorkspaceMembershipRole,
)
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    reset_active_execution_identity,
    validate_run_id,
)
from intergrax.contracts.meaningful_side_effect_policy import MeaningfulSideEffectPolicyRule
from intergrax.contracts.orchestration_tool_invocation_mse_operation import (
    CANONICAL_ORCHESTRATION_TOOL_MSE_OPERATION_ID as BARE_ID,
)
from intergrax.contracts.runtime_policy import PolicyAction
from intergrax.runtime.governance.active_execution_governance_identity import (
    ActiveExecutionGovernanceIdentity,
    bind_active_execution_governance_identity,
    reset_active_execution_governance_identity,
)
from intergrax.runtime.nexus.tools.tool_invocation_meaningful_side_effect import (
    build_tool_invocation_meaningful_side_effect_enforcement_request,
)
from intergrax.runtime.policy.runtime_policy_engine import RuntimePolicyEngine
from intergrax.tools.core.contracts import ToolContract, ToolRiskLevel
from intergrax.tools.execution_models import ToolExecutionRequest
from pydantic import BaseModel
from testing_support.builder import build_runtime_state_for_tests, canonical_run_id_for_tests

pytestmark = pytest.mark.unit

_TENANT = "test-tenant"
_WORKSPACE = "test-workspace"
_PRINCIPAL = "principal-A"
_SCOPE = "tool.invoke"
_NOW = datetime(2026, 6, 15, 12, 0, tzinfo=UTC)
_TOOL_A = "probe.tool_a"
_TOOL_B = "probe.tool_b"


class _Io(BaseModel):
    value: int


def _contract(tool_id: str) -> ToolContract:
    return ToolContract(
        tool_id=tool_id,
        name=tool_id,
        description=tool_id,
        input_schema=_Io,
        output_schema=_Io,
        side_effects=True,
        error_mapping={},
        risk_level=ToolRiskLevel.HIGH,
    )


@contextmanager
def _bound_identity(run_seed: str) -> Iterator[object]:
    run_id = validate_run_id(canonical_run_id_for_tests(run_seed))
    token = bind_active_execution_identity(
        run_id=run_id,
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
    )
    gov_token = bind_active_execution_governance_identity(
        ActiveExecutionGovernanceIdentity(
            tenant_id=_TENANT,
            workspace_id=_WORKSPACE,
            principal_id=_PRINCIPAL,
        ),
    )
    try:
        yield run_id
    finally:
        reset_active_execution_governance_identity(gov_token)
        reset_active_execution_identity(token)


def _tool_request(tool_id: str, run_seed: str) -> CollaborativeWorkEnforcementRequest:
    state = build_runtime_state_for_tests(run_id=run_seed)
    with _bound_identity(run_seed) as run_id:
        return build_tool_invocation_meaningful_side_effect_enforcement_request(
            state=state,
            agent_id="agent-1",
            contract=_contract(tool_id),
            request=ToolExecutionRequest(
                run_id=run_id,
                tool_id=tool_id,
                step_id="s1",
                input=_Io(value=1),
            ),
        )


def _catalog_request(tool_id: str, run_seed: str) -> CollaborativeWorkEnforcementRequest | None:
    state = build_runtime_state_for_tests(run_id=run_seed)
    with _bound_identity(run_seed) as run_id:
        binding = SimpleNamespace(
            run_id=run_id,
            task=SimpleNamespace(tenant_id=_TENANT, task_id=state.task_id),
        )
        return build_catalog_side_effect_enforcement_request(
            binding=binding,  # type: ignore[arg-type]
            tool_id=tool_id,
            step_id="s1",
            caller=RequestIdentity(user_id=_PRINCIPAL, tenant_id=_TENANT),
        )


def _gate(*, profile_operation_ids: tuple[str, ...], allowed_actions: tuple[str, ...]):
    profiles = InMemoryCollaborativeOperationPolicyProfileRepository()
    membership = InMemoryWorkspaceMembershipRepository()
    delegation = InMemoryAuthorityDelegationRepository()
    authority = InMemoryPrincipalAuthorityRepository()
    policy = InMemoryCollaborativePolicyRepository()
    membership.create(
        CreateWorkspaceMembershipCommand(
            tenant_id=_TENANT,
            workspace_id=_WORKSPACE,
            membership_id="m-1",
            principal_id=_PRINCIPAL,
            role=WorkspaceMembershipRole.MEMBER,
            status=MembershipStatus.ACTIVE,
        )
    )
    authority.create(
        CreatePrincipalAuthorityGrantCommand(
            tenant_id=_TENANT,
            workspace_id=_WORKSPACE,
            authority_grant_id="g-1",
            principal_id=_PRINCIPAL,
            authority_scopes=(_SCOPE,),
            status=AuthorityGrantStatus.ACTIVE,
        )
    )
    policy.create(
        CreateCollaborativePolicyRuleCommand(
            tenant_id=_TENANT,
            workspace_id=_WORKSPACE,
            policy_rule_id="ws-allow",
            layer=PolicyCompositionLayer.WORKSPACE_POLICY,
            authority_scope=_SCOPE,
            action=PolicyAction.ALLOW,
            status=CollaborativePolicyRuleStatus.ACTIVE,
        )
    )
    for operation_id in profile_operation_ids:
        profiles.create(
            CreateCollaborativeOperationPolicyProfileCommand(
                tenant_id=_TENANT,
                workspace_id=_WORKSPACE,
                operation_id=operation_id,
                authority_scope=_SCOPE,
                workspace_policy_applicability=PolicyLayerApplicability.REQUIRED,
                resource_policy_applicability=PolicyLayerApplicability.NOT_APPLICABLE,
                runtime_policy_applicability=PolicyLayerApplicability.REQUIRED,
                resource_requirement=OperationPolicyRequirement.NOT_APPLICABLE,
                meaningful_side_effect_requirement=OperationPolicyRequirement.REQUIRED,
                status=CollaborativeOperationPolicyProfileStatus.ACTIVE,
            )
        )
    return CollaborativeWorkEnforcementGate(
        profile_repository=profiles,
        authority_resolver=CollaborativeWorkAuthorityResolver(
            membership_repository=membership,
            delegation_repository=delegation,
            principal_authority_repository=authority,
            clock=lambda: _NOW,
        ),
        policy_evaluator=CollaborativePolicyEvaluator(policy),
        runtime_policy_evaluator=RuntimePolicyEngine(
            meaningful_side_effect_rules=tuple(
                MeaningfulSideEffectPolicyRule(
                    rule_id=f"allow:{action}",
                    decision=PolicyAction.ALLOW,
                    action=action,
                )
                for action in allowed_actions
            )
        ),
    )


def test_tool_builder_operation_id_equals_side_effect_action() -> None:
    request = _tool_request(_TOOL_A, "p8-tool-builder")
    assert request.meaningful_side_effect_request is not None
    assert request.operation_id == request.meaningful_side_effect_request.action
    assert request.operation_id == f"{BARE_ID}:{_TOOL_A}"


def test_catalog_builder_operation_id_equals_side_effect_action() -> None:
    request = _catalog_request(_TOOL_A, "p8-catalog-builder")
    assert request is not None
    assert request.meaningful_side_effect_request is not None
    assert request.operation_id == request.meaningful_side_effect_request.action
    assert request.operation_id == f"{BARE_ID}:{_TOOL_A}"


def test_profile_for_tool_a_admits_tool_a() -> None:
    action_a = f"{BARE_ID}:{_TOOL_A}"
    gate = _gate(profile_operation_ids=(action_a,), allowed_actions=(action_a,))
    result = gate.evaluate(_tool_request(_TOOL_A, "p8-admit-a"))
    assert result.composition.decision.action is PolicyAction.ALLOW


def test_same_state_refuses_tool_b() -> None:
    action_a = f"{BARE_ID}:{_TOOL_A}"
    gate = _gate(profile_operation_ids=(action_a,), allowed_actions=(action_a,))
    result = gate.evaluate(_tool_request(_TOOL_B, "p8-refuse-b"))
    assert result.composition.decision.action is PolicyAction.DENY
    assert result.composition.decision.reason == "operation policy profile missing"


def test_no_profile_refuses() -> None:
    gate = _gate(profile_operation_ids=(), allowed_actions=())
    result = gate.evaluate(_tool_request(_TOOL_A, "p8-no-profile"))
    assert result.composition.decision.action is PolicyAction.DENY
    assert result.composition.decision.reason == "operation policy profile missing"


def test_profile_under_the_bare_id_refuses() -> None:
    gate = _gate(profile_operation_ids=(BARE_ID,), allowed_actions=(BARE_ID,))
    result = gate.evaluate(_tool_request(_TOOL_A, "p8-bare-id"))
    assert result.composition.decision.action is PolicyAction.DENY
    assert result.composition.decision.reason == "operation policy profile missing"
