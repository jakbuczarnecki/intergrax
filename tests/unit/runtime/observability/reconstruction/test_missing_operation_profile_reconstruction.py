# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42-P14: a missing-operation-profile refusal must stay reconstructable.

Real gate, real governance evidence writer, real projection; no operation profile exists.
"""

from __future__ import annotations

import pytest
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
)
from intergrax.contracts.collaborative_work import (
    CollaborativeOperationPolicyProfileStatus,
    CollaborativeWorkEnforcementRequest,
    MembershipResolutionMode,
    OperationPolicyRequirement,
    PolicyLayerApplicability,
)
from intergrax.contracts.meaningful_side_effect import (
    MeaningfulSideEffectKind,
    MeaningfulSideEffectRequest,
)
from intergrax.contracts.meaningful_side_effect_policy import MeaningfulSideEffectPolicyRule
from intergrax.contracts.positioned_runtime_event import PositionedRuntimeEvent
from intergrax.contracts.runtime_policy import PolicyAction
from intergrax.runtime.events.evidence_persistence_adapter import as_evidence_persistence_port
from intergrax.runtime.events.stores.memory_runtime_event_store import InMemoryRuntimeEventStore
from intergrax.runtime.governance.governance_evidence_composition import (
    build_governance_evidence_recorder,
    build_runtime_event_governance_evidence_persistence,
)
from intergrax.runtime.observability.reconstruction import ExecutionReconstructionIntegrityError
from intergrax.runtime.observability.reconstruction.bundleless_policy_decisions import (
    is_known_bundleless_decision,
)
from intergrax.runtime.observability.reconstruction.policy_provenance_projection import (
    project_policy_decision_provenance,
)
from intergrax.runtime.policy.meaningful_side_effect_authorization import (
    MeaningfulSideEffectAuthorizationBoundary,
)
from intergrax.runtime.policy.runtime_policy_engine import RuntimePolicyEngine
from tests.unit.runtime.governance.gr3_test_support import (
    bound_gr3_active_execution,
    default_gr3_identity_bundle,
    default_gr3_inner_guard,
)

pytestmark = pytest.mark.unit

_TENANT = "tenant-p14"
_WORKSPACE = "workspace-p14"
_ACTING = "principal-p14"
_OPERATION = "p14.side_effect"
_RULE = "collaborative_work.operation_profile.missing"
_RULE_INACTIVE = "collaborative_work.operation_profile.inactive"
_POINT = "meaningful_side_effect"


def _run_missing_profile(
    *, disabled_profile: bool = False
) -> tuple[tuple[PositionedRuntimeEvent, ...], object, object, object, object]:
    rule = _RULE_INACTIVE if disabled_profile else _RULE
    task_id, run_id, attempt_id, execution_id = default_gr3_identity_bundle()
    store = InMemoryRuntimeEventStore()
    profiles = InMemoryCollaborativeOperationPolicyProfileRepository()
    if disabled_profile:
        profiles.create(
            CreateCollaborativeOperationPolicyProfileCommand(
                tenant_id=_TENANT,
                workspace_id=_WORKSPACE,
                operation_id=_OPERATION,
                authority_scope="p14.scope",
                workspace_policy_applicability=PolicyLayerApplicability.NOT_APPLICABLE,
                resource_policy_applicability=PolicyLayerApplicability.NOT_APPLICABLE,
                runtime_policy_applicability=PolicyLayerApplicability.REQUIRED,
                resource_requirement=OperationPolicyRequirement.NOT_APPLICABLE,
                meaningful_side_effect_requirement=OperationPolicyRequirement.REQUIRED,
                status=CollaborativeOperationPolicyProfileStatus.DISABLED,
            )
        )
    recorder = build_governance_evidence_recorder(
        persistence=build_runtime_event_governance_evidence_persistence(
            evidence_persistence=as_evidence_persistence_port(store),
        ),
    )
    gate = CollaborativeWorkEnforcementGate(
        profile_repository=profiles,
        authority_resolver=CollaborativeWorkAuthorityResolver(
            membership_repository=InMemoryWorkspaceMembershipRepository(),
            delegation_repository=InMemoryAuthorityDelegationRepository(),
            principal_authority_repository=InMemoryPrincipalAuthorityRepository(),
        ),
        policy_evaluator=CollaborativePolicyEvaluator(InMemoryCollaborativePolicyRepository()),
        runtime_policy_evaluator=RuntimePolicyEngine(
            meaningful_side_effect_rules=(
                MeaningfulSideEffectPolicyRule(
                    rule_id="runtime.p14",
                    action=_OPERATION,
                    decision=PolicyAction.ALLOW,
                ),
            )
        ),
    )
    boundary = MeaningfulSideEffectAuthorizationBoundary(
        enforcement_gate=gate,
        inner_execution_guard=default_gr3_inner_guard(task_id),
        governance_evidence_recorder=recorder,
    )
    side_effect = MeaningfulSideEffectRequest(
        action=_OPERATION,
        kinds=(MeaningfulSideEffectKind.MUTATION,),
        side_effect_scope_id="scope-p14",
        task_id=task_id,
        run_id=run_id,
        attempt_id=attempt_id,
        execution_id=execution_id,
        principal_id=_ACTING,
        tenant_id=_TENANT,
        resource="resource-p14",
    )
    request = CollaborativeWorkEnforcementRequest(
        tenant_id=_TENANT,
        workspace_id=_WORKSPACE,
        operation_id=_OPERATION,
        acting_principal_id=_ACTING,
        resource_scope="resource-p14",
        membership_resolution_mode=MembershipResolutionMode.CANONICAL_PRINCIPAL,
        meaningful_side_effect_request=side_effect,
    )
    calls: list[str] = []
    with bound_gr3_active_execution(
        run_id=run_id,
        attempt_id=attempt_id,
        execution_id=execution_id,
    ):
        result = boundary.authorize_and_execute(request, lambda: calls.append("effect"))
    assert calls == []
    assert result.decision.action is PolicyAction.DENY
    assert result.decision.policy_rule_id == rule
    positioned = store.list_positioned_for_run(str(run_id), tenant_id=_TENANT)
    return tuple(positioned), task_id, run_id, attempt_id, execution_id


def _project(positioned: tuple[PositionedRuntimeEvent, ...], task_id: object, run_id: object):
    return project_policy_decision_provenance(
        positioned,
        tenant_id=_TENANT,
        task_id=task_id,  # type: ignore[arg-type]
        run_id=run_id,  # type: ignore[arg-type]
    )


def _with_payload(positioned: PositionedRuntimeEvent, **changes: str) -> tuple[PositionedRuntimeEvent, ...]:
    payload = dict(positioned.event.payload)
    payload.update(changes)
    payload["data"] = {**payload["data"], **changes}
    event = positioned.event.model_copy(update={"payload": payload})
    return (PositionedRuntimeEvent(event=event, position=positioned.position),)


def test_missing_profile_refusal_reconstructs_not_bundle_attested() -> None:
    positioned, task_id, run_id, *_ = _run_missing_profile()
    assert len(positioned) == 1
    payload = positioned[0].event.payload
    assert (payload["evaluation_point"], payload["policy_rule_id"]) == (_POINT, _RULE)
    assert payload["decision"] == PolicyAction.DENY.value
    assert payload["policy_bundle_id"] == ""
    projected = _project(positioned, task_id, run_id)
    assert len(projected) == 1
    assert projected[0].policy_bundle_attested is False
    assert projected[0].decision == PolicyAction.DENY.value


def test_unknown_rule_without_bundle_still_fails() -> None:
    positioned, task_id, run_id, *_ = _run_missing_profile()
    with pytest.raises(ExecutionReconstructionIntegrityError):
        _project(_with_payload(positioned[0], policy_rule_id="collaborative_work.unknown.rule"), task_id, run_id)


def test_partial_bundle_identity_with_new_rule_still_fails() -> None:
    positioned, task_id, run_id, *_ = _run_missing_profile()
    with pytest.raises(ExecutionReconstructionIntegrityError):
        _project(_with_payload(positioned[0], policy_bundle_id="bundle-x"), task_id, run_id)


def test_complete_bundle_is_attested_unchanged() -> None:
    positioned, task_id, run_id, *_ = _run_missing_profile()
    full = _with_payload(
        positioned[0],
        policy_bundle_id="bundle-x",
        policy_bundle_version="1.0.0",
        policy_bundle_digest="digest-x",
    )
    assert _project(full, task_id, run_id)[0].policy_bundle_attested is True


def test_registry_entry_is_exact_not_wildcard() -> None:
    assert is_known_bundleless_decision(evaluation_point=_POINT, policy_rule_id=_RULE)
    assert is_known_bundleless_decision(evaluation_point=_POINT, policy_rule_id=_RULE_INACTIVE)
    assert not is_known_bundleless_decision(evaluation_point=_POINT, policy_rule_id="other.rule")
    assert not is_known_bundleless_decision(evaluation_point="pre_model", policy_rule_id=_RULE)


def test_disabled_profile_refusal_reconstructs_not_bundle_attested() -> None:
    positioned, task_id, run_id, *_ = _run_missing_profile(disabled_profile=True)
    payload = positioned[0].event.payload
    assert (payload["evaluation_point"], payload["policy_rule_id"]) == (_POINT, _RULE_INACTIVE)
    assert payload["policy_bundle_id"] == ""
    assert _project(positioned, task_id, run_id)[0].policy_bundle_attested is False


# --- ECS-S5-42-P17: inner enforcement refusal (platform.canonical_inner_enforcement) ---

_INNER_RULE = "platform.canonical_inner_enforcement"
_RESOURCE_RULE = "collaborative_work.enforcement.resource_required_missing"
_MISMATCH_RULE = "collaborative_work.enforcement.runtime_identity_mismatch"
_NO_REQUEST_RULE = "collaborative_work.enforcement.runtime_request_missing"


def _run_p17_refusal(
    *, inner_refusal: bool, mismatch: bool = False, no_request: bool = False
) -> tuple[tuple[PositionedRuntimeEvent, ...], object, object]:
    """Inner guard refusal (no bound execution) or a gate refusal (bound): resource scope missing,
    runtime identity mismatch, or no runtime request (refused by the inner guard first)."""
    task_id, run_id, attempt_id, execution_id = default_gr3_identity_bundle()
    store = InMemoryRuntimeEventStore()
    recorder = build_governance_evidence_recorder(
        persistence=build_runtime_event_governance_evidence_persistence(
            evidence_persistence=as_evidence_persistence_port(store),
        ),
    )
    profiles = InMemoryCollaborativeOperationPolicyProfileRepository()
    if not inner_refusal:
        profiles.create(
            CreateCollaborativeOperationPolicyProfileCommand(
                tenant_id=_TENANT,
                workspace_id=_WORKSPACE,
                operation_id=_OPERATION,
                authority_scope="p17.scope",
                workspace_policy_applicability=PolicyLayerApplicability.NOT_APPLICABLE,
                resource_policy_applicability=PolicyLayerApplicability.REQUIRED,
                runtime_policy_applicability=PolicyLayerApplicability.REQUIRED,
                resource_requirement=OperationPolicyRequirement.REQUIRED,
                meaningful_side_effect_requirement=OperationPolicyRequirement.REQUIRED,
                status=CollaborativeOperationPolicyProfileStatus.ACTIVE,
            )
        )
    gate = CollaborativeWorkEnforcementGate(
        profile_repository=profiles,
        authority_resolver=CollaborativeWorkAuthorityResolver(
            membership_repository=InMemoryWorkspaceMembershipRepository(),
            delegation_repository=InMemoryAuthorityDelegationRepository(),
            principal_authority_repository=InMemoryPrincipalAuthorityRepository(),
        ),
        policy_evaluator=CollaborativePolicyEvaluator(InMemoryCollaborativePolicyRepository()),
        runtime_policy_evaluator=RuntimePolicyEngine(),
    )
    boundary = MeaningfulSideEffectAuthorizationBoundary(
        enforcement_gate=gate,
        inner_execution_guard=default_gr3_inner_guard(task_id),
        governance_evidence_recorder=recorder,
    )
    side_effect = MeaningfulSideEffectRequest(
        action="p17.other_operation" if mismatch else _OPERATION,
        kinds=(MeaningfulSideEffectKind.MUTATION,),
        side_effect_scope_id="scope-p17",
        task_id=task_id,
        run_id=run_id,
        attempt_id=attempt_id,
        execution_id=execution_id,
        principal_id=_ACTING,
        tenant_id=_TENANT,
        resource="resource-p17",
    )
    request = CollaborativeWorkEnforcementRequest(
        tenant_id=_TENANT,
        workspace_id=_WORKSPACE,
        operation_id=_OPERATION,
        acting_principal_id=_ACTING,
        resource_scope="resource-p17" if (inner_refusal or mismatch or no_request) else None,
        membership_resolution_mode=MembershipResolutionMode.CANONICAL_PRINCIPAL,
        meaningful_side_effect_request=None if no_request else side_effect,
    )
    calls: list[str] = []
    if inner_refusal:
        # No bound active execution: the real inner guard refuses before the gate is reached.
        result = boundary.authorize_and_execute(request, lambda: calls.append("effect"))
    else:
        with bound_gr3_active_execution(run_id=run_id, attempt_id=attempt_id, execution_id=execution_id):
            result = boundary.authorize_and_execute(request, lambda: calls.append("effect"))
    assert calls == []
    assert result.permitted is False
    assert result.decision.action is PolicyAction.DENY
    if inner_refusal or no_request:
        expected = _INNER_RULE
    else:
        expected = _MISMATCH_RULE if mismatch else _RESOURCE_RULE
    assert result.decision.policy_rule_id == expected
    positioned = store.list_positioned_for_run(str(run_id), tenant_id=_TENANT)
    return tuple(positioned), task_id, run_id


def test_inner_enforcement_refusal_reconstructs_not_bundle_attested() -> None:
    positioned, task_id, run_id = _run_p17_refusal(inner_refusal=True)
    assert len(positioned) == 1
    payload = positioned[0].event.payload
    assert (payload["evaluation_point"], payload["policy_rule_id"]) == (_POINT, _INNER_RULE)
    assert payload["decision"] == PolicyAction.DENY.value
    assert payload["policy_bundle_id"] == ""
    projected = _project(positioned, task_id, run_id)
    assert len(projected) == 1
    assert projected[0].policy_bundle_attested is False
    assert projected[0].decision == PolicyAction.DENY.value


def test_inner_enforcement_unknown_rule_and_partial_bundle_still_fail() -> None:
    positioned, task_id, run_id = _run_p17_refusal(inner_refusal=True)
    with pytest.raises(ExecutionReconstructionIntegrityError):
        _project(_with_payload(positioned[0], policy_rule_id="platform.unknown_inner_rule"), task_id, run_id)
    with pytest.raises(ExecutionReconstructionIntegrityError):
        _project(_with_payload(positioned[0], policy_bundle_id="bundle-x"), task_id, run_id)


def test_inner_enforcement_registry_entry_is_exact_not_wildcard() -> None:
    assert is_known_bundleless_decision(evaluation_point=_POINT, policy_rule_id=_INNER_RULE)
    assert is_known_bundleless_decision(evaluation_point=_POINT, policy_rule_id=_RESOURCE_RULE)
    assert not is_known_bundleless_decision(evaluation_point=_POINT, policy_rule_id="platform.other_rule")
    assert not is_known_bundleless_decision(evaluation_point="pre_model", policy_rule_id=_INNER_RULE)


def test_resource_required_missing_refusal_reconstructs_not_bundle_attested() -> None:
    positioned, task_id, run_id = _run_p17_refusal(inner_refusal=False)
    assert len(positioned) == 1
    payload = positioned[0].event.payload
    assert (payload["evaluation_point"], payload["policy_rule_id"]) == (_POINT, _RESOURCE_RULE)
    assert payload["policy_bundle_id"] == ""
    assert _project(positioned, task_id, run_id)[0].policy_bundle_attested is False


def test_identity_mismatch_refusal_reconstructs_not_bundle_attested() -> None:
    positioned, task_id, run_id = _run_p17_refusal(inner_refusal=False, mismatch=True)
    assert len(positioned) == 1
    payload = positioned[0].event.payload
    assert (payload["evaluation_point"], payload["policy_rule_id"]) == (_POINT, _MISMATCH_RULE)
    assert payload["policy_bundle_id"] == ""
    assert _project(positioned, task_id, run_id)[0].policy_bundle_attested is False
    assert is_known_bundleless_decision(evaluation_point=_POINT, policy_rule_id=_MISMATCH_RULE)


def test_runtime_request_missing_is_unreachable_through_the_boundary() -> None:
    # The boundary refuses a request without a side-effect request in _assert_inner_execution
    # (side_effect is None) under the inner rule, before the gate can emit runtime_request_missing.
    positioned, _task_id, _run_id = _run_p17_refusal(inner_refusal=False, no_request=True)
    assert all(e.event.payload["policy_rule_id"] != _NO_REQUEST_RULE for e in positioned)
    assert not is_known_bundleless_decision(evaluation_point=_POINT, policy_rule_id=_NO_REQUEST_RULE)
