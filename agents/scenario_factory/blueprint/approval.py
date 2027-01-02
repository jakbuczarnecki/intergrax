# © Artur Czarnecki. All rights reserved.

"""Human approval as a Collaborative Work decision binding (CON-13).

OD-SFX-17: any door records an approval, only with a human-attributable principal.
OD-SFX-18: no self-approval; dossier export takes its own decision.
The binding is the record and Collaborative Work authorizes its creation; SFX stores nothing.
``ScenarioApprovalRef`` is a view bound to one exact artifact digest.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import ClassVar, Protocol

from intergrax.collaborative_work.decision_binding_service import (
    TRUSTED_OPERATION_COLLABORATIVE_DECISION_BINDING_CREATE,
)
from intergrax.contracts.agent_run_enums import PrincipalType
from intergrax.contracts.collaborative_decision_binding import (
    CollaborativeDecisionBinding,
    CreateCollaborativeDecisionBindingRequest,
    mint_collaborative_decision_binding_id,
)
from intergrax.contracts.collaborative_work import (
    CollaborativePrincipal,
    CollaborativeWorkEnforcementRequest,
    CollaborativeWorkEnforcementResult,
    MembershipResolutionMode,
    PrincipalKind,
    WorkArtifactVersion,
    WorkArtifactVersionRef,
    work_item_resource_scope,
)
from intergrax.contracts.decision_record import DecisionProposalRef
from intergrax.contracts.human_approver import HumanApproverAuthMode, HumanApproverEvidence
from intergrax.contracts.runtime_policy import PolicyAction

from ..contracts import (
    ApprovalKind,
    DecisionProposalLocator,
    HumanApprover,
    PrincipalRef,
    ScenarioAdmissionDossier,
    ScenarioApprovalRef,
    ScenarioBlueprint,
    ScenarioQualificationRecord,
    SfxArtifactRecord,
    WorkArtifactVersionLocator,
)
from ..measurement.contracts import MeasurementPlan
from ..persistence.approval_subject import ApprovalSubject, RecordedRejection, approval_proposal
from ..specification.semantic_mapping import SemanticMapping
from .errors import ApprovalError

_APPROVABLE: dict[str, type[SfxArtifactRecord]] = {
    "BLUEPRINT_APPROVAL": ScenarioBlueprint,
    "SANDBOX_CERTIFICATION": ScenarioQualificationRecord,
    "DOSSIER_EXPORT": ScenarioAdmissionDossier,
    "SEMANTIC_MAPPING_APPROVAL": SemanticMapping,
    "MEASUREMENT_PLAN_APPROVAL": MeasurementPlan,
}


class DecisionBindingPort(Protocol):
    """Satisfied by ``CollaborativeDecisionBindingService``."""

    def create_binding(self, request: CreateCollaborativeDecisionBindingRequest) -> CollaborativeDecisionBinding: ...

    def get_binding(
        self, *, tenant_id: str, workspace_id: str, binding_id: str
    ) -> CollaborativeDecisionBinding | None: ...

    def list_bindings_for_work_item(
        self, *, tenant_id: str, workspace_id: str, work_item_id: str
    ) -> tuple[CollaborativeDecisionBinding, ...]: ...


class ArtifactVersionReader(Protocol):
    """Satisfied by ``WorkArtifactVersionRepository``."""

    def get(
        self, *, tenant_id: str, workspace_id: str, work_artifact_version_id: str
    ) -> WorkArtifactVersion | None: ...


class ApprovalAuthority(Protocol):
    """Satisfied by ``CollaborativeWorkEnforcementGate``, which also guards the binding."""

    def evaluate(self, request: CollaborativeWorkEnforcementRequest) -> CollaborativeWorkEnforcementResult: ...


class ApprovalDecisionRecorder(Protocol):
    """Satisfied by ``services.decisions.PlatformApprovalDecisions``."""

    def record(
        self, subject: ApprovalSubject, approver: HumanApproverEvidence, reason: str | None = None
    ) -> DecisionProposalRef: ...

    def reject(self, subject: ApprovalSubject, approver: HumanApproverEvidence, reason: str) -> RecordedRejection: ...


def approval_subject(kind: str, artifact: SfxArtifactRecord) -> ApprovalSubject:
    return ApprovalSubject(
        approval_kind=kind,
        tenant_id=artifact.tenant_id,
        workspace_id=artifact.workspace_id,
        work_item_id=artifact.work_item_id,
        scenario_id=artifact.scenario_id,
        artifact_id=artifact.artifact_id,
        version=artifact.version,
        digest=artifact.canonical_digest,
    )


def _approval_key(*, kind: str, tenant_id: str, work_item_id: str, digest: str, decision_id: str, approver: str) -> str:
    return "|".join(("sfx-approval", kind, tenant_id, work_item_id, digest, decision_id, approver))


def _choice_key(subject: ApprovalSubject, decision_id: str, approver: str) -> str:
    return _approval_key(
        kind=subject.approval_kind,
        tenant_id=subject.tenant_id,
        work_item_id=subject.work_item_id,
        digest=subject.digest,
        decision_id=decision_id,
        approver=approver,
    )


def require_human_approver(evidence: HumanApproverEvidence, principal: CollaborativePrincipal, tenant_id: str) -> None:
    """Refuse unless ``principal`` is the identity-provider authenticated human of this tenant (OD-SFX-17)."""
    if evidence.auth_mode is not HumanApproverAuthMode.IDENTITY_PROVIDER:
        raise ApprovalError("only an identity-provider principal approves", code="sfx.approval.not_attributable")
    if evidence.principal_type is not PrincipalType.USER or principal.principal_kind is not PrincipalKind.HUMAN:
        raise ApprovalError("only a human approves", code="sfx.approval.not_human")
    if evidence.tenant_id != tenant_id or principal.tenant_id != tenant_id:
        raise ApprovalError("approver of another tenant", code="sfx.approval.tenant")
    if principal.principal_id != evidence.auth_subject:
        raise ApprovalError(
            "principal does not match the authenticated subject",
            code="sfx.approval.principal_mismatch",
        )


def require_covering_approval(
    approval: ScenarioApprovalRef, artifact: SfxArtifactRecord, *, approval_kind: ApprovalKind
) -> None:
    """Refuse unless the view covers this exact artifact: digests, scope, kind and approved digest.

    This checks the view only; that a decision binding backs it is ``require_valid``.
    """
    approval.verify_digest()
    artifact.verify_digest()
    scope = (approval.tenant_id, approval.workspace_id, approval.work_item_id)
    if scope != (artifact.tenant_id, artifact.workspace_id, artifact.work_item_id):
        raise ApprovalError("approval of another scope", code="sfx.approval.tenant")
    if approval.approval_kind != approval_kind:
        raise ApprovalError("approval of another kind", code="sfx.approval.kind")
    if approval.approved_artifact_digest != artifact.canonical_digest:
        raise ApprovalError("the content changed after approval", code="sfx.approval.stale_digest")


def _require_not_author(
    identities: set[str], artifact: SfxArtifactRecord, contributors: tuple[PrincipalRef, ...]
) -> None:
    authors = {artifact.created_by.principal_id, *(item.principal_id for item in contributors)}
    if identities & authors:
        raise ApprovalError("self-approval is forbidden", code="sfx.approval.self_approval")


@dataclass(frozen=True, slots=True)
class ChoiceBinding:
    """The platform decision and binding behind one human choice."""

    binding_id: str
    decision_id: str


class ScenarioApprovalService:
    #: The record types this service approves, by approval kind; a subclass names its own.
    approvable: ClassVar[Mapping[str, type[SfxArtifactRecord]]] = _APPROVABLE

    def _require_kind(self, kind: str, artifact: SfxArtifactRecord) -> None:
        expected = self.approvable.get(kind)
        if expected is None or type(artifact) is not expected:
            raise ApprovalError("approval kind does not fit the approved record", code="sfx.approval.kind")

    def __init__(
        self,
        *,
        bindings: DecisionBindingPort,
        artifact_versions: ArtifactVersionReader,
        authority: ApprovalAuthority | None = None,
        decisions: ApprovalDecisionRecorder | None = None,
    ) -> None:
        """Without ``authority`` and ``decisions`` approvals are only verified, never made."""
        self._bindings = bindings
        self._artifact_versions = artifact_versions
        self._authority = authority
        self._decisions = decisions

    def approve(
        self,
        *,
        approval_kind: ApprovalKind,
        artifact: SfxArtifactRecord,
        reviewed_digest: str,
        version_ref: WorkArtifactVersionRef,
        approver: HumanApproverEvidence,
        principal: CollaborativePrincipal,
        contributors: tuple[PrincipalRef, ...],
        decision_proposal: DecisionProposalRef | None = None,
        reason: str | None = None,
    ) -> ScenarioApprovalRef:
        """Record the approval of exactly the digest the human reviewed.

        ``approver`` and ``principal`` come from the door's authenticated request, never
        from its payload. ``contributors`` are further authors (for a blueprint: the
        specification author); none of them, nor the record's creator, may approve.

        This command is the human review: every refusal happens first, then the platform
        records the decision, then the binding is made. A client need not name the
        proposal; one that does must name the proposal of exactly this version.
        """
        binding, decision_proposal = self._record_decision(
            approval_kind=approval_kind,
            artifact=artifact,
            reviewed_digest=reviewed_digest,
            version_ref=version_ref,
            approver=approver,
            principal=principal,
            contributors=contributors,
            decision_proposal=decision_proposal,
            reason=reason,
        )
        lineage = decision_proposal.lineage_ref
        return ScenarioApprovalRef.sealed(
            tenant_id=artifact.tenant_id,
            workspace_id=artifact.workspace_id,
            work_item_id=artifact.work_item_id,
            binding_id=binding.binding_id,
            approval_kind=approval_kind,
            work_artifact_version_ref=WorkArtifactVersionLocator(
                work_artifact_id=version_ref.work_artifact_id,
                work_artifact_version_id=version_ref.work_artifact_version_id,
            ),
            approved_artifact_digest=artifact.canonical_digest,
            decision_proposal_ref=DecisionProposalLocator(
                decision_id=str(decision_proposal.identity.decision_id),
                lineage_version=str(lineage.version.value),
                branch_id=str(lineage.branch_id),
            ),
            approver=HumanApprover(principal_id=principal.principal_id, actor_kind="HUMAN"),
            created_at=binding.created_at,
        )

    def _record_decision(
        self,
        *,
        approval_kind: str,
        artifact: SfxArtifactRecord,
        reviewed_digest: str,
        version_ref: WorkArtifactVersionRef,
        approver: HumanApproverEvidence,
        principal: CollaborativePrincipal,
        contributors: tuple[PrincipalRef, ...],
        decision_proposal: DecisionProposalRef | None,
        reason: str | None,
    ) -> tuple[CollaborativeDecisionBinding, DecisionProposalRef]:
        """Every refusal, then the platform decision and the one binding that backs it."""
        decisions, subject, expected = self._require_decidable(
            approval_kind=approval_kind,
            artifact=artifact,
            reviewed_digest=reviewed_digest,
            version_ref=version_ref,
            approver=approver,
            principal=principal,
            contributors=contributors,
            decision_proposal=decision_proposal,
        )
        decision_id = str(expected.identity.decision_id)
        key = _approval_key(
            kind=approval_kind,
            tenant_id=artifact.tenant_id,
            work_item_id=artifact.work_item_id,
            digest=artifact.canonical_digest,
            decision_id=decision_id,
            approver=principal.principal_id,
        )
        self._require_own_decision(artifact, decision_id, key)
        decision_proposal = decisions.record(subject, approver, reason)
        binding = self._bindings.create_binding(
            CreateCollaborativeDecisionBindingRequest(
                tenant_id=artifact.tenant_id,
                workspace_id=artifact.workspace_id,
                work_item_id=artifact.work_item_id,
                work_artifact_version=version_ref,
                decision_proposal=decision_proposal,
                acting_principal_id=principal.principal_id,
                idempotency_key=key,
                membership_resolution_mode=MembershipResolutionMode.CANONICAL_PRINCIPAL,
            )
        )
        if (
            binding.binding_id != mint_collaborative_decision_binding_id(idempotency_key=key)
            or binding.created_by_principal_id != principal.principal_id
        ):
            raise ApprovalError(
                "this decision already backs another approval",
                code="sfx.approval.decision_reused",
            )
        return binding, decision_proposal

    def reject(
        self,
        *,
        approval_kind: ApprovalKind,
        artifact: SfxArtifactRecord,
        reviewed_digest: str,
        version_ref: WorkArtifactVersionRef,
        approver: HumanApproverEvidence,
        principal: CollaborativePrincipal,
        contributors: tuple[PrincipalRef, ...],
        reason: str,
        decision_proposal: DecisionProposalRef | None = None,
    ) -> RecordedRejection:
        """Record the rejection of exactly the reviewed digest, under the checks of ``approve``.

        No binding is made: a binding is read as an approval.
        """
        decisions, subject, _ = self._require_decidable(
            approval_kind=approval_kind,
            artifact=artifact,
            reviewed_digest=reviewed_digest,
            version_ref=version_ref,
            approver=approver,
            principal=principal,
            contributors=contributors,
            decision_proposal=decision_proposal,
        )
        return decisions.reject(subject, approver, reason)

    def _require_decidable(
        self,
        *,
        approval_kind: str,
        artifact: SfxArtifactRecord,
        reviewed_digest: str,
        version_ref: WorkArtifactVersionRef,
        approver: HumanApproverEvidence,
        principal: CollaborativePrincipal,
        contributors: tuple[PrincipalRef, ...],
        decision_proposal: DecisionProposalRef | None,
    ) -> tuple[ApprovalDecisionRecorder, ApprovalSubject, DecisionProposalRef]:
        """Every refusal of a human decision, before anything is recorded."""
        self._require_kind(approval_kind, artifact)
        artifact.verify_digest()
        if reviewed_digest != artifact.canonical_digest:
            raise ApprovalError("the reviewed digest is not the current one", code="sfx.approval.stale_digest")
        require_human_approver(approver, principal, artifact.tenant_id)
        _require_not_author(
            {principal.principal_id, approver.user_id, approver.auth_subject},
            artifact,
            contributors,
        )
        self._require_version(artifact, version_ref)
        if self._authority is None or self._decisions is None:
            raise ApprovalError("no decision can be recorded here", code="sfx.approval.decision_unavailable")
        self._require_right(artifact, principal)
        subject = approval_subject(approval_kind, artifact)
        expected = approval_proposal(subject)
        if decision_proposal is not None and decision_proposal != expected:
            raise ApprovalError(
                "the decision is not the one of this artifact version",
                code="sfx.approval.decision_mismatch",
            )
        return self._decisions, subject, expected

    # A choice between alternatives about one exact version (SFP-S8-06). The same platform decision
    # and binding as an approval; the subject digest covers the version and what was chosen, so
    # neither can be exchanged afterwards. The owner of the record states what the digest covers.

    def choose(
        self,
        *,
        choice_kind: str,
        artifact: SfxArtifactRecord,
        choice_digest: str,
        version_ref: WorkArtifactVersionRef,
        approver: HumanApproverEvidence,
        principal: CollaborativePrincipal,
        contributors: tuple[PrincipalRef, ...],
        reason: str,
    ) -> ChoiceBinding:
        """Record the choice of a person who wrote none of what is decided on."""
        artifact.verify_digest()
        require_human_approver(approver, principal, artifact.tenant_id)
        _require_not_author({principal.principal_id, approver.user_id, approver.auth_subject}, artifact, contributors)
        self._require_version(artifact, version_ref)
        if self._authority is None or self._decisions is None:
            raise ApprovalError("no decision can be recorded here", code="sfx.approval.decision_unavailable")
        self._require_right(artifact, principal)
        subject = replace(approval_subject(choice_kind, artifact), digest=choice_digest)
        decision_id = str(approval_proposal(subject).identity.decision_id)
        key = _choice_key(subject, decision_id, principal.principal_id)
        self._require_own_decision(artifact, decision_id, key)
        binding = self._bindings.create_binding(
            CreateCollaborativeDecisionBindingRequest(
                tenant_id=artifact.tenant_id,
                workspace_id=artifact.workspace_id,
                work_item_id=artifact.work_item_id,
                work_artifact_version=version_ref,
                decision_proposal=self._decisions.record(subject, approver, reason),
                acting_principal_id=principal.principal_id,
                idempotency_key=key,
                membership_resolution_mode=MembershipResolutionMode.CANONICAL_PRINCIPAL,
            )
        )
        if binding.binding_id != mint_collaborative_decision_binding_id(idempotency_key=key):
            raise ApprovalError("this decision already backs another approval", code="sfx.approval.decision_reused")
        return ChoiceBinding(binding.binding_id, decision_id)

    def require_choice(
        self,
        *,
        choice_kind: str,
        artifact: SfxArtifactRecord,
        choice_digest: str,
        binding_id: str,
        approver_principal_id: str,
        contributors: tuple[PrincipalRef, ...],
    ) -> None:
        """Refuse unless a binding of that person backs exactly this choice about this version."""
        artifact.verify_digest()
        _require_not_author({approver_principal_id}, artifact, contributors)
        subject = replace(approval_subject(choice_kind, artifact), digest=choice_digest)
        decision_id = str(approval_proposal(subject).identity.decision_id)
        key = _choice_key(subject, decision_id, approver_principal_id)
        binding = self._bindings.get_binding(
            tenant_id=artifact.tenant_id, workspace_id=artifact.workspace_id, binding_id=binding_id
        )
        if (
            binding is None
            or binding_id != mint_collaborative_decision_binding_id(idempotency_key=key)
            or binding.binding_id != binding_id
            or binding.created_by_principal_id != approver_principal_id
            or binding.work_item_id != artifact.work_item_id
        ):
            raise ApprovalError("no decision binding backs this", code="sfx.approval.no_binding")

    def require_valid(
        self,
        approval: ScenarioApprovalRef,
        artifact: SfxArtifactRecord,
        *,
        approval_kind: ApprovalKind,
        contributors: tuple[PrincipalRef, ...],
    ) -> None:
        """Refuse unless the approval covers this exact digest and its binding exists."""
        self._require_kind(approval_kind, artifact)
        require_covering_approval(approval, artifact, approval_kind=approval_kind)
        _require_not_author({approval.approver.principal_id}, artifact, contributors)
        self._require_binding(
            approval_kind,
            artifact,
            binding_id=approval.binding_id,
            decision_id=approval.decision_proposal_ref.decision_id,
            approver=approval.approver.principal_id,
        )

    def _require_binding(
        self, kind: str, artifact: SfxArtifactRecord, *, binding_id: str, decision_id: str, approver: str
    ) -> None:
        """The stored binding must be the one of exactly this digest, decision and approver."""
        binding = self._bindings.get_binding(
            tenant_id=artifact.tenant_id,
            workspace_id=artifact.workspace_id,
            binding_id=binding_id,
        )
        key = _approval_key(
            kind=kind,
            tenant_id=artifact.tenant_id,
            work_item_id=artifact.work_item_id,
            digest=artifact.canonical_digest,
            decision_id=decision_id,
            approver=approver,
        )
        if (
            binding is None
            or binding.binding_id != mint_collaborative_decision_binding_id(idempotency_key=key)
            or binding.created_by_principal_id != approver
            or binding.work_item_id != artifact.work_item_id
        ):
            raise ApprovalError("no decision binding backs this", code="sfx.approval.no_binding")

    def require_right(self, artifact: SfxArtifactRecord, principal: CollaborativePrincipal) -> None:
        """Refuse a person who may not decide in the work item of ``artifact``; nothing is recorded."""
        if self._authority is None:
            raise ApprovalError(
                "this service only verifies; compose it with the enforcement gate to decide",
                code="sfx.approval.decision_unavailable",
            )
        self._require_right(artifact, principal)

    def _require_right(self, artifact: SfxArtifactRecord, principal: CollaborativePrincipal) -> None:
        """Ask the gate that will guard the binding, before anything is recorded."""
        assert self._authority is not None
        result = self._authority.evaluate(
            CollaborativeWorkEnforcementRequest(
                tenant_id=artifact.tenant_id,
                workspace_id=artifact.workspace_id,
                operation_id=TRUSTED_OPERATION_COLLABORATIVE_DECISION_BINDING_CREATE,
                acting_principal_id=principal.principal_id,
                resource_scope=work_item_resource_scope(work_item_id=artifact.work_item_id),
                membership_resolution_mode=MembershipResolutionMode.CANONICAL_PRINCIPAL,
            )
        )
        if result.composition.decision.action is not PolicyAction.ALLOW:
            raise ApprovalError("no right to approve here", code="sfx.approval.not_permitted")

    def _require_version(self, artifact: SfxArtifactRecord, version_ref: WorkArtifactVersionRef) -> None:
        scope = (artifact.tenant_id, artifact.workspace_id, artifact.work_item_id)
        if (version_ref.tenant_id, version_ref.workspace_id, version_ref.work_item_id) != scope:
            raise ApprovalError("artifact version of another scope", code="sfx.approval.tenant")
        version = self._artifact_versions.get(
            tenant_id=version_ref.tenant_id,
            workspace_id=version_ref.workspace_id,
            work_artifact_version_id=version_ref.work_artifact_version_id,
        )
        if (
            version is None
            or version.work_artifact_id != artifact.artifact_id
            or version.work_artifact_id != version_ref.work_artifact_id
            or version.work_item_id != artifact.work_item_id
            or version.content_ref.integrity_digest != artifact.canonical_digest
        ):
            raise ApprovalError(
                "the stored version does not hold this content",
                code="sfx.approval.version_mismatch",
            )

    def _require_own_decision(self, artifact: SfxArtifactRecord, decision_id: str, key: str) -> None:
        """One decision approves one thing; an exact replay is allowed."""
        own = mint_collaborative_decision_binding_id(idempotency_key=key)
        for binding in self._bindings.list_bindings_for_work_item(
            tenant_id=artifact.tenant_id,
            workspace_id=artifact.workspace_id,
            work_item_id=artifact.work_item_id,
        ):
            if str(binding.decision_proposal.identity.decision_id) == decision_id and binding.binding_id != own:
                raise ApprovalError(
                    "this decision already backs another approval",
                    code="sfx.approval.decision_reused",
                )
