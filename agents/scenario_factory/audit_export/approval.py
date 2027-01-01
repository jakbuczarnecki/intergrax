# © Artur Czarnecki. All rights reserved.

"""Approval of one export manifest: the CON-13 decision binding of ``ScenarioApprovalService``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar

from intergrax.contracts.collaborative_work import CollaborativePrincipal, WorkArtifactVersionRef
from intergrax.contracts.human_approver import HumanApproverEvidence

from ..blueprint.approval import ScenarioApprovalService
from ..blueprint.errors import ApprovalError
from ..contracts import DecisionProposalLocator, HumanApprover, SfxArtifactRecord, WorkArtifactVersionLocator
from .records import AuditExportApprovalRef, CustomerAuditManifest

APPROVAL_KIND = "AUDIT_EXPORT"


class AuditExportApprovalService(ScenarioApprovalService):
    """One person's decision per manifest; who prepared the export never approves it."""

    approvable: ClassVar[Mapping[str, type[SfxArtifactRecord]]] = {APPROVAL_KIND: CustomerAuditManifest}

    def approve_audit_export(
        self,
        *,
        manifest: CustomerAuditManifest,
        reviewed_digest: str,
        version_ref: WorkArtifactVersionRef,
        approver: HumanApproverEvidence,
        principal: CollaborativePrincipal,
        reason: str | None = None,
    ) -> AuditExportApprovalRef:
        binding, decision = self._record_decision(
            approval_kind=APPROVAL_KIND,
            artifact=manifest,
            reviewed_digest=reviewed_digest,
            version_ref=version_ref,
            approver=approver,
            principal=principal,
            contributors=(),
            decision_proposal=None,
            reason=reason,
        )
        lineage = decision.lineage_ref
        return AuditExportApprovalRef.sealed(
            tenant_id=manifest.tenant_id,
            workspace_id=manifest.workspace_id,
            work_item_id=manifest.work_item_id,
            binding_id=binding.binding_id,
            approval_kind=APPROVAL_KIND,
            work_artifact_version_ref=WorkArtifactVersionLocator(
                work_artifact_id=version_ref.work_artifact_id,
                work_artifact_version_id=version_ref.work_artifact_version_id,
            ),
            approved_artifact_digest=manifest.canonical_digest,
            decision_proposal_ref=DecisionProposalLocator(
                decision_id=str(decision.identity.decision_id),
                lineage_version=str(lineage.version.value),
                branch_id=str(lineage.branch_id),
            ),
            approver=HumanApprover(principal_id=principal.principal_id, actor_kind="HUMAN"),
            created_at=binding.created_at,
        )

    def require_audit_export_approval(
        self, approval: AuditExportApprovalRef | None, manifest: CustomerAuditManifest
    ) -> None:
        """Refuse unless a person approved exactly this manifest and the binding is stored."""
        if approval is None:
            raise ApprovalError("no approval of this export was given", code="sfx.approval.missing")
        approval.verify_digest()
        manifest.verify_digest()
        scope = (approval.tenant_id, approval.workspace_id, approval.work_item_id)
        if scope != (manifest.tenant_id, manifest.workspace_id, manifest.work_item_id):
            raise ApprovalError("approval of another scope", code="sfx.approval.tenant")
        if approval.approved_artifact_digest != manifest.canonical_digest:
            raise ApprovalError("approval of another export", code="sfx.approval.stale_digest")
        if approval.approver.principal_id == manifest.created_by.principal_id:
            raise ApprovalError("self-approval is forbidden", code="sfx.approval.self_approval")
        self._require_binding(
            APPROVAL_KIND,
            manifest,
            binding_id=approval.binding_id,
            decision_id=approval.decision_proposal_ref.decision_id,
            approver=approval.approver.principal_id,
        )
