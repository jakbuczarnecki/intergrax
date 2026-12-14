# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42-P18: the adapter reports the decision of the layer that decided, not the runtime allow."""

from __future__ import annotations

import pytest
from agents.external_contractor_adapter.external_work_adapter import ExternalWorkAdapter
from intergrax.collaborative_work.policy_composition import compose_policy_decisions
from intergrax.contracts.collaborative_work import (
    CollaborativeWorkEnforcementResult,
    PolicyCompositionApplicability,
    PolicyCompositionInput,
    PolicyLayerApplicability,
)
from intergrax.contracts.governed_continuation import ContinuationReason
from intergrax.contracts.meaningful_side_effect_authorization import (
    MeaningfulSideEffectAuthorizationResult,
)
from intergrax.contracts.runtime_policy import PolicyAction, PolicyDecision
from tests.unit.runtime.governance.gr3_test_support import (
    bound_gr3_active_execution,
    default_gr3_identity_bundle,
)

pytestmark = pytest.mark.unit

_REQ = PolicyLayerApplicability.REQUIRED
_NA = PolicyLayerApplicability.NOT_APPLICABLE


def _authorization(*, workspace: PolicyAction | None, runtime: PolicyAction | None, requires_human: bool = False):
    authority = PolicyDecision(action=PolicyAction.ALLOW, reason="authority allows", policy_rule_id="authority.ok")
    workspace_decision = (
        None
        if workspace is None
        else PolicyDecision(action=workspace, reason="workspace says no", policy_rule_id="tenant.workspace.rule")
    )
    runtime_decision = (
        None
        if runtime is None
        else PolicyDecision(action=runtime, reason="runtime allows", policy_rule_id="runtime.rule")
    )
    composition = compose_policy_decisions(
        PolicyCompositionInput(
            collaborative_authority=authority,
            workspace_policy=workspace_decision,
            runtime_policy=runtime_decision,
            applicability=PolicyCompositionApplicability(
                workspace_policy=_NA if workspace is None else _REQ,
                resource_policy=_NA,
                runtime_policy=_NA if runtime is None else _REQ,
            ),
        )
    )
    return MeaningfulSideEffectAuthorizationResult(
        permitted=composition.decision.action is PolicyAction.ALLOW,
        decision=composition.decision,
        enforcement_result=CollaborativeWorkEnforcementResult(
            operation_id="p18.op", authority_scope="p18.scope", composition=composition
        ),
        requires_governed_continuation=requires_human,
        governed_continuation_request=None,
        governance_evidence_persistence=None,
    )


def _to_adapter(authorization: MeaningfulSideEffectAuthorizationResult):
    adapter = object.__new__(ExternalWorkAdapter)
    task_id, run_id, attempt_id, execution_id = default_gr3_identity_bundle()
    with bound_gr3_active_execution(run_id=run_id, attempt_id=attempt_id, execution_id=execution_id, task_id=task_id):
        return _convert(adapter, authorization, task_id, run_id)


def _convert(adapter, authorization, task_id, run_id):
    return adapter._authorization_result_to_adapter(
        authorization,
        action="p18.op",
        continuation_reason=ContinuationReason.GOVERNANCE_REVIEW
        if hasattr(ContinuationReason, "GOVERNANCE_REVIEW")
        else next(iter(ContinuationReason)),
        resolved_task=str(task_id),
        resolved_run=str(run_id),
        resolved_scope_id="scope-p18",
        side_effect_scope_digest=None,
        resource="resource-p18",
        correlation={},
        context={},
    )


def test_runtime_allow_with_workspace_deny_reports_the_workspace_deny() -> None:
    result = _to_adapter(_authorization(workspace=PolicyAction.DENY, runtime=PolicyAction.ALLOW))
    assert result.reason == "side_effect_denied"
    assert result.policy_decision.action is PolicyAction.DENY
    assert result.policy_decision.policy_rule_id == "tenant.workspace.rule"
    assert result.error_message == "workspace says no"


def test_runtime_allow_with_workspace_require_human_reports_the_workspace_decision() -> None:
    result = _to_adapter(
        _authorization(workspace=PolicyAction.REQUIRE_HUMAN, runtime=PolicyAction.ALLOW, requires_human=True)
    )
    assert result.reason == "side_effect_governance_required"
    assert result.policy_decision.action is PolicyAction.REQUIRE_HUMAN
    assert result.policy_decision.policy_rule_id == "tenant.workspace.rule"
    assert result.continuation is not None
    assert result.continuation.policy_action is PolicyAction.REQUIRE_HUMAN
    assert result.continuation.policy_rule_id == "tenant.workspace.rule"
    assert "workspace says no" in result.continuation.prompt


def test_runtime_deny_is_still_reported_as_the_runtime_decision() -> None:
    result = _to_adapter(_authorization(workspace=PolicyAction.ALLOW, runtime=PolicyAction.DENY))
    assert result.policy_decision.policy_rule_id == "runtime.rule"
    assert result.policy_decision.action is PolicyAction.DENY
