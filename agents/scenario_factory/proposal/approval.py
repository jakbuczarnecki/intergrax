# © Artur Czarnecki. All rights reserved.

"""Approval of one proposal export: the CON-13 decision binding of ``ScenarioApprovalService``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar

from intergrax.contracts.collaborative_work import CollaborativePrincipal, WorkArtifactVersionRef
from intergrax.contracts.human_approver import HumanApproverEvidence

from ..blueprint.approval import ScenarioApprovalService
from ..blueprint.errors import ApprovalError
from ..contracts import (
    DecisionProposalLocator,
    HumanApprover,
    PrincipalRef,
    SfxArtifactRecord,
    WorkArtifactVersionLocator,
)
from .contracts import ProposalApprovalRef, ProposalPackage

APPROVAL_KIND = "PROPOSAL_EXPORT"


class ProposalApprovalService(ScenarioApprovalService):
    """One person's decision per package; no author of what it holds approves it."""

    approvable: ClassVar[Mapping[str, type[SfxArtifactRecord]]] = {APPROVAL_KIND: ProposalPackage}

    def approve_proposal(
        self,
        *,
        package: ProposalPackage,
        reviewed_digest: str,
        version_ref: WorkArtifactVersionRef,
        approver: HumanApproverEvidence,
        principal: CollaborativePrincipal,
        contributors: tuple[PrincipalRef, ...],
        reason: str | None = None,
    ) -> ProposalApprovalRef:
        binding, decision = self._record_decision(
            approval_kind=APPROVAL_KIND,
            artifact=package,
            reviewed_digest=reviewed_digest,
            version_ref=version_ref,
            approver=approver,
            principal=principal,
            contributors=contributors,
            decision_proposal=None,
            reason=reason,
        )
        lineage = decision.lineage_ref
        return ProposalApprovalRef.sealed(
            tenant_id=package.tenant_id,
            workspace_id=package.workspace_id,
            work_item_id=package.work_item_id,
            binding_id=binding.binding_id,
            approval_kind=APPROVAL_KIND,
            work_artifact_version_ref=WorkArtifactVersionLocator(
                work_artifact_id=version_ref.work_artifact_id,
                work_artifact_version_id=version_ref.work_artifact_version_id,
            ),
            approved_artifact_digest=package.canonical_digest,
            decision_proposal_ref=DecisionProposalLocator(
                decision_id=str(decision.identity.decision_id),
                lineage_version=str(lineage.version.value),
                branch_id=str(lineage.branch_id),
            ),
            approver=HumanApprover(principal_id=principal.principal_id, actor_kind="HUMAN"),
            created_at=binding.created_at,
        )

    def require_proposal_approval(
        self, approval: ProposalApprovalRef | None, package: ProposalPackage, contributors: tuple[PrincipalRef, ...]
    ) -> None:
        """Refuse unless a person who wrote none of it approved exactly this package."""
        if approval is None:
            raise ApprovalError("no approval of this export was given", code="sfx.approval.missing")
        approval.verify_digest()
        package.verify_digest()
        scope = (approval.tenant_id, approval.workspace_id, approval.work_item_id)
        if scope != (package.tenant_id, package.workspace_id, package.work_item_id):
            raise ApprovalError("approval of another scope", code="sfx.approval.tenant")
        if approval.approved_artifact_digest != package.canonical_digest:
            raise ApprovalError("the content changed after approval", code="sfx.approval.stale_digest")
        authors = {package.created_by.principal_id, *(item.principal_id for item in contributors)}
        if approval.approver.principal_id in authors:
            raise ApprovalError("self-approval is forbidden", code="sfx.approval.self_approval")
        self._require_binding(
            APPROVAL_KIND,
            package,
            binding_id=approval.binding_id,
            decision_id=approval.decision_proposal_ref.decision_id,
            approver=approval.approver.principal_id,
        )
