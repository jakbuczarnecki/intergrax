# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42-P18: evidence of a collaborative-layer decision stays truthful and reconstructable.

Real gate, real boundary, real governance evidence writer and real projection. The runtime
policy layer is NOT_APPLICABLE (or allows) while another layer decides.
"""

from __future__ import annotations

from dataclasses import dataclass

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
    CreateCollaborativePolicyRuleCommand,
    CreatePrincipalAuthorityGrantCommand,
    CreateWorkspaceMembershipCommand,
)
from intergrax.contracts.collaborative_work import (
    CollaborativeOperationPolicyProfileStatus,
    CollaborativeWorkEnforcementRequest,
    MembershipResolutionMode,
    MembershipStatus,
    OperationPolicyRequirement,
    PolicyCompositionLayer,
    PolicyLayerApplicability,
    WorkspaceMembershipRole,
)
from intergrax.contracts.meaningful_side_effect import (
    MeaningfulSideEffectKind,
    MeaningfulSideEffectRequest,
)
from intergrax.contracts.meaningful_side_effect_policy import MeaningfulSideEffectPolicyRule
from intergrax.contracts.positioned_runtime_event import PositionedRuntimeEvent
from intergrax.contracts.runtime_policy import PolicyAction, PolicyDecision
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
    COLLABORATIVE_DECIDED_BY_PREFIX,
    MeaningfulSideEffectAuthorizationBoundary,
)
from intergrax.runtime.policy.runtime_policy_engine import RuntimePolicyEngine
from tests.unit.runtime.governance.gr3_test_support import (
    bound_gr3_active_execution,
    default_gr3_identity_bundle,
    default_gr3_inner_guard,
)

pytestmark = pytest.mark.unit

_TENANT = "tenant-p18"
_WORKSPACE = "workspace-p18"
_ACTING = "principal-p18"
_OPERATION = "p18.side_effect"
_SCOPE = "p18.scope"
_RESOURCE = "resource-p18"
_NA = PolicyLayerApplicability.NOT_APPLICABLE
_REQ = PolicyLayerApplicability.REQUIRED


class _BundledRuntimeEvaluator:
    """Runtime layer that stamps the admitted bundle identity on its decision (an attested evaluator)."""

    def __init__(self, engine: RuntimePolicyEngine, *, bundle_id: str) -> None:
        self._engine = engine
        self._bundle_id = bundle_id

    def evaluate_meaningful_side_effect(self, request: MeaningfulSideEffectRequest):
        decision = self._engine.evaluate_meaningful_side_effect(request)
        return decision.model_copy(
            update={
                "policy_bundle_id": self._bundle_id,
                "policy_bundle_version": "1.0.0",
                "policy_bundle_digest": "sha256:p18",
            }
        )


class _ModifyRuntimeEvaluator:
    """Runtime layer returning MODIFY, which the composition boundary normalises to DENY."""

    def evaluate_meaningful_side_effect(self, request: MeaningfulSideEffectRequest):
        return PolicyDecision(action=PolicyAction.MODIFY, reason="modify", policy_rule_id="runtime.modify")


@dataclass(frozen=True)
class _Outcome:
    positioned: tuple[PositionedRuntimeEvent, ...]
    task_id: object
    run_id: object
    action: PolicyAction
    rule_id: str
    executed: bool


def _run(
    *,
    membership: bool = True,
    workspace: PolicyAction | None = None,
    resource: PolicyAction | None = None,
    runtime: PolicyAction | None = None,
    runtime_bundle: bool = False,
    runtime_modify: bool = False,
) -> _Outcome:
    """``None`` for a layer = NOT_APPLICABLE; otherwise the layer is REQUIRED with that action."""
    task_id, run_id, attempt_id, execution_id = default_gr3_identity_bundle()
    store = InMemoryRuntimeEventStore()
    recorder = build_governance_evidence_recorder(
        persistence=build_runtime_event_governance_evidence_persistence(
            evidence_persistence=as_evidence_persistence_port(store),
        ),
    )
    profiles = InMemoryCollaborativeOperationPolicyProfileRepository()
    profiles.create(
        CreateCollaborativeOperationPolicyProfileCommand(
            tenant_id=_TENANT,
            workspace_id=_WORKSPACE,
            operation_id=_OPERATION,
            authority_scope=_SCOPE,
            workspace_policy_applicability=_NA if workspace is None else _REQ,
            resource_policy_applicability=_NA if resource is None else _REQ,
            runtime_policy_applicability=_NA if runtime is None else _REQ,
            resource_requirement=(
                OperationPolicyRequirement.NOT_APPLICABLE if resource is None else OperationPolicyRequirement.REQUIRED
            ),
            meaningful_side_effect_requirement=(
                OperationPolicyRequirement.NOT_APPLICABLE if runtime is None else OperationPolicyRequirement.REQUIRED
            ),
            status=CollaborativeOperationPolicyProfileStatus.ACTIVE,
        )
    )
    memberships = InMemoryWorkspaceMembershipRepository()
    authorities = InMemoryPrincipalAuthorityRepository()
    if membership:
        memberships.create(
            CreateWorkspaceMembershipCommand(
                tenant_id=_TENANT,
                workspace_id=_WORKSPACE,
                membership_id="membership-p18",
                principal_id=_ACTING,
                role=WorkspaceMembershipRole.MEMBER,
                status=MembershipStatus.ACTIVE,
            )
        )
        authorities.create(
            CreatePrincipalAuthorityGrantCommand(
                tenant_id=_TENANT,
                workspace_id=_WORKSPACE,
                authority_grant_id="grant-p18",
                principal_id=_ACTING,
                authority_scopes=(_SCOPE,),
            )
        )
    policies = InMemoryCollaborativePolicyRepository()
    if workspace is not None:
        policies.create(
            CreateCollaborativePolicyRuleCommand(
                tenant_id=_TENANT,
                workspace_id=_WORKSPACE,
                policy_rule_id="tenant.authored.workspace.rule",
                layer=PolicyCompositionLayer.WORKSPACE_POLICY,
                authority_scope=_SCOPE,
                action=workspace,
            )
        )
    if resource is not None:
        policies.create(
            CreateCollaborativePolicyRuleCommand(
                tenant_id=_TENANT,
                workspace_id=_WORKSPACE,
                policy_rule_id="tenant.authored.resource.rule",
                layer=PolicyCompositionLayer.RESOURCE_POLICY,
                authority_scope=_SCOPE,
                resource_scope=_RESOURCE,
                action=resource,
            )
        )
    engine = RuntimePolicyEngine(
        meaningful_side_effect_rules=(
            MeaningfulSideEffectPolicyRule(
                rule_id="runtime.p18",
                action=_OPERATION,
                decision=runtime or PolicyAction.ALLOW,
            ),
        ),
    )
    evaluator = _BundledRuntimeEvaluator(engine, bundle_id="bundle-p18") if runtime_bundle else engine
    if runtime_modify:
        evaluator = _ModifyRuntimeEvaluator()
    gate = CollaborativeWorkEnforcementGate(
        profile_repository=profiles,
        authority_resolver=CollaborativeWorkAuthorityResolver(
            membership_repository=memberships,
            delegation_repository=InMemoryAuthorityDelegationRepository(),
            principal_authority_repository=authorities,
        ),
        policy_evaluator=CollaborativePolicyEvaluator(policies),
        runtime_policy_evaluator=evaluator,
    )
    boundary = MeaningfulSideEffectAuthorizationBoundary(
        enforcement_gate=gate,
        inner_execution_guard=default_gr3_inner_guard(task_id),
        governance_evidence_recorder=recorder,
    )
    side_effect = MeaningfulSideEffectRequest(
        action=_OPERATION,
        kinds=(MeaningfulSideEffectKind.MUTATION,),
        side_effect_scope_id="scope-p18",
        task_id=task_id,
        run_id=run_id,
        attempt_id=attempt_id,
        execution_id=execution_id,
        principal_id=_ACTING,
        tenant_id=_TENANT,
        resource=_RESOURCE,
    )
    request = CollaborativeWorkEnforcementRequest(
        tenant_id=_TENANT,
        workspace_id=_WORKSPACE,
        operation_id=_OPERATION,
        acting_principal_id=_ACTING,
        resource_scope=_RESOURCE,
        membership_resolution_mode=MembershipResolutionMode.CANONICAL_PRINCIPAL,
        meaningful_side_effect_request=side_effect,
    )
    calls: list[str] = []
    with bound_gr3_active_execution(run_id=run_id, attempt_id=attempt_id, execution_id=execution_id):
        result = boundary.authorize_and_execute(request, lambda: calls.append("effect"))
    decision = result.decision if hasattr(result, "decision") else None
    executed = calls == ["effect"]
    positioned = tuple(store.list_positioned_for_run(str(run_id), tenant_id=_TENANT))
    if decision is None:
        return _Outcome(positioned, task_id, run_id, PolicyAction.ALLOW, "", executed)
    return _Outcome(positioned, task_id, run_id, decision.action, decision.policy_rule_id or "", executed)


def _project(outcome: _Outcome, positioned: tuple[PositionedRuntimeEvent, ...] | None = None):
    return project_policy_decision_provenance(
        outcome.positioned if positioned is None else positioned,
        tenant_id=_TENANT,
        task_id=outcome.task_id,  # type: ignore[arg-type]
        run_id=outcome.run_id,  # type: ignore[arg-type]
    )


def _with_payload(positioned: PositionedRuntimeEvent, **changes: str) -> tuple[PositionedRuntimeEvent, ...]:
    payload = dict(positioned.event.payload)
    payload.update(changes)
    payload["data"] = {**payload["data"], **changes}
    event = positioned.event.model_copy(update={"payload": payload})
    return (PositionedRuntimeEvent(event=event, position=positioned.position),)


def _payload(outcome: _Outcome) -> dict[str, object]:
    assert len(outcome.positioned) == 1
    return dict(outcome.positioned[0].event.payload)


# --- A: the runtime layer is NOT_APPLICABLE and another layer decides ---


def test_authority_deny_without_runtime_layer_reconstructs() -> None:
    out = _run(membership=False)
    assert out.action is PolicyAction.DENY and not out.executed
    payload = _payload(out)
    assert payload["decision"] == PolicyAction.DENY.value
    assert payload["policy_rule_id"] == out.rule_id
    assert payload["policy_bundle_id"] == ""
    projected = _project(out)
    assert len(projected) == 1
    assert projected[0].policy_bundle_attested is False
    assert projected[0].decision == PolicyAction.DENY.value


def test_workspace_deny_without_runtime_layer_reconstructs() -> None:
    out = _run(workspace=PolicyAction.DENY)
    assert out.action is PolicyAction.DENY and not out.executed
    payload = _payload(out)
    assert payload["decision"] == PolicyAction.DENY.value
    assert payload["policy_rule_id"] == out.rule_id
    projected = _project(out)
    assert projected[0].policy_bundle_attested is False
    assert projected[0].policy_rule_id == out.rule_id


def test_resource_deny_without_runtime_layer_reconstructs() -> None:
    out = _run(resource=PolicyAction.DENY)
    assert out.action is PolicyAction.DENY and not out.executed
    payload = _payload(out)
    assert payload["decision"] == PolicyAction.DENY.value
    assert payload["policy_rule_id"] == out.rule_id
    assert _project(out)[0].policy_bundle_attested is False


def test_composed_allow_without_runtime_layer_reconstructs() -> None:
    out = _run(workspace=PolicyAction.ALLOW, resource=PolicyAction.ALLOW)
    assert out.action is PolicyAction.ALLOW and out.executed
    assert _payload(out)["decision"] == PolicyAction.ALLOW.value
    assert _project(out)[0].policy_bundle_attested is False


def test_authority_only_allow_without_runtime_layer_reconstructs() -> None:
    out = _run()
    assert out.action is PolicyAction.ALLOW and out.executed
    assert _project(out)[0].decision == PolicyAction.ALLOW.value


# --- B: the runtime layer allows and another layer denies ---


@pytest.mark.parametrize("runtime_bundle", [False, True])
def test_authority_deny_with_runtime_allow_is_recorded_as_deny(runtime_bundle: bool) -> None:
    out = _run(membership=False, runtime=PolicyAction.ALLOW, runtime_bundle=runtime_bundle)
    assert out.action is PolicyAction.DENY and not out.executed
    payload = _payload(out)
    assert payload["decision"] == PolicyAction.DENY.value
    assert payload["policy_rule_id"] == out.rule_id
    assert payload["policy_bundle_id"] == ""  # the runtime bundle did not decide
    assert _project(out)[0].decision == PolicyAction.DENY.value


@pytest.mark.parametrize("layer", ["workspace", "resource"])
def test_policy_deny_with_runtime_allow_is_recorded_as_deny(layer: str) -> None:
    out = _run(runtime=PolicyAction.ALLOW, runtime_bundle=True, **{layer: PolicyAction.DENY})
    assert out.action is PolicyAction.DENY and not out.executed
    payload = _payload(out)
    assert payload["decision"] == PolicyAction.DENY.value
    assert payload["policy_rule_id"] == out.rule_id
    assert payload["policy_bundle_id"] == ""
    assert _project(out)[0].policy_bundle_attested is False


# --- the runtime layer itself decides: bundle provenance is kept ---


def test_runtime_deny_keeps_runtime_bundle_and_is_attested() -> None:
    out = _run(runtime=PolicyAction.DENY, runtime_bundle=True)
    assert out.action is PolicyAction.DENY
    payload = _payload(out)
    assert payload["policy_bundle_id"] == "bundle-p18"
    assert _project(out)[0].policy_bundle_attested is True


def test_runtime_allow_with_bundle_is_attested_unchanged() -> None:
    out = _run(runtime=PolicyAction.ALLOW, runtime_bundle=True)
    assert out.action is PolicyAction.ALLOW and out.executed
    assert _payload(out)["policy_bundle_id"] == "bundle-p18"
    assert _project(out)[0].policy_bundle_attested is True


def test_runtime_decision_without_bundle_still_raises() -> None:
    for action in (PolicyAction.ALLOW, PolicyAction.DENY):
        out = _run(runtime=action, runtime_bundle=False)
        assert _payload(out)["policy_bundle_id"] == ""
        with pytest.raises(ExecutionReconstructionIntegrityError):
            _project(out)


# --- the bundle-less acceptance is not driven by tenant-authored rule text ---


def test_tenant_rule_text_alone_does_not_make_a_missing_bundle_acceptable() -> None:
    out = _run(runtime=PolicyAction.DENY, runtime_bundle=True)
    forged = _with_payload(
        out.positioned[0],
        policy_bundle_id="",
        policy_bundle_version="",
        policy_bundle_digest="",
        policy_rule_id="tenant.authored.workspace.rule",
    )
    with pytest.raises(ExecutionReconstructionIntegrityError):
        _project(out, forged)


def test_collaborative_marker_with_partial_bundle_still_raises() -> None:
    out = _run(membership=False)
    with pytest.raises(ExecutionReconstructionIntegrityError):
        _project(out, _with_payload(out.positioned[0], policy_bundle_id="bundle-x"))


def test_unknown_marker_without_bundle_raises() -> None:
    out = _run(membership=False)
    with pytest.raises(ExecutionReconstructionIntegrityError):
        _project(out, _with_payload(out.positioned[0], reason_code="tenant.chosen"))


def test_marker_is_only_accepted_at_the_side_effect_evaluation_point() -> None:
    out = _run(membership=False)
    other = _with_payload(out.positioned[0], evaluation_point="pre_model")
    with pytest.raises(ExecutionReconstructionIntegrityError):
        _project(out, other)


def test_runtime_modify_normalised_by_composition_is_recorded_as_composition_deny() -> None:
    out = _run(runtime=PolicyAction.MODIFY, runtime_modify=True)
    assert out.action is PolicyAction.DENY and not out.executed
    payload = _payload(out)
    assert payload["decision"] == PolicyAction.DENY.value
    assert payload["policy_rule_id"] == "collaborative_work.policy_composition.unsupported_modify"
    assert payload["reason_code"] == COLLABORATIVE_DECIDED_BY_PREFIX + "composition"
    assert _project(out)[0].policy_bundle_attested is False


def test_writer_markers_and_reconstruction_registry_agree() -> None:
    accepted = [
        PolicyCompositionLayer.COLLABORATIVE_AUTHORITY.value,
        PolicyCompositionLayer.WORKSPACE_POLICY.value,
        PolicyCompositionLayer.RESOURCE_POLICY.value,
        "composition",
    ]
    for layer in accepted:
        assert is_known_bundleless_decision(
            evaluation_point="meaningful_side_effect",
            policy_rule_id="tenant.authored.rule",
            reason_code=COLLABORATIVE_DECIDED_BY_PREFIX + layer,
        )
    # the runtime layer is never a collaborative decider; no wildcard on rule text or on the point
    for rule, code, point in (
        ("tenant.authored.rule", COLLABORATIVE_DECIDED_BY_PREFIX + "runtime_policy", "meaningful_side_effect"),
        ("tenant.authored.rule", "", "meaningful_side_effect"),
        ("tenant.authored.rule", COLLABORATIVE_DECIDED_BY_PREFIX + "enforcement_gate", "meaningful_side_effect"),
        ("tenant.authored.rule", COLLABORATIVE_DECIDED_BY_PREFIX + "composition", "pre_model"),
    ):
        assert not is_known_bundleless_decision(evaluation_point=point, policy_rule_id=rule, reason_code=code)


def test_deny_with_a_runtime_allow_is_not_recorded_as_allow_for_governed_proof() -> None:
    out = _run(membership=False, runtime=PolicyAction.ALLOW, runtime_bundle=True)
    assert out.action is PolicyAction.DENY
    assert _payload(out)["decision"] == PolicyAction.DENY.value
