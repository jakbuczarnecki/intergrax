# © Artur Czarnecki. All rights reserved.

"""Approval of one closure request: the CON-13 decision binding of ``ScenarioApprovalService``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar

from intergrax.contracts.collaborative_work import CollaborativePrincipal, WorkArtifactVersionRef
from intergrax.contracts.human_approver import HumanApproverEvidence

from ..blueprint.approval import ScenarioApprovalService
from ..blueprint.errors import ApprovalError
from ..contracts import DecisionProposalLocator, HumanApprover, SfxArtifactRecord, WorkArtifactVersionLocator
from ..persistence import version_id
from .contracts import CustomerClosureApprovalRef, CustomerClosureRequest

APPROVAL_KIND = "CUSTOMER_CLOSURE"


class CustomerClosureApprovalService(ScenarioApprovalService):
    """One identity-provider person per request; who asked for the closing never approves it."""

    approvable: ClassVar[Mapping[str, type[SfxArtifactRecord]]] = {APPROVAL_KIND: CustomerClosureRequest}

    def approve_closure(
        self,
        *,
        request: CustomerClosureRequest,
        reviewed_digest: str,
        approver: HumanApproverEvidence,
        principal: CollaborativePrincipal,
        reason: str | None = None,
    ) -> CustomerClosureApprovalRef:
        """``approver`` and ``principal`` come from the door, never from its payload."""
        version_ref = WorkArtifactVersionRef(
            tenant_id=request.tenant_id,
            workspace_id=request.workspace_id,
            work_item_id=request.work_item_id,
            work_artifact_id=request.artifact_id,
            work_artifact_version_id=version_id(request.artifact_id, request.version),
        )
        binding, decision = self._record_decision(
            approval_kind=APPROVAL_KIND,
            artifact=request,
            reviewed_digest=reviewed_digest,
            version_ref=version_ref,
            approver=approver,
            principal=principal,
            contributors=(),
            decision_proposal=None,
            reason=reason,
        )
        lineage = decision.lineage_ref
        return CustomerClosureApprovalRef.sealed(
            tenant_id=request.tenant_id,
            workspace_id=request.workspace_id,
            work_item_id=request.work_item_id,
            binding_id=binding.binding_id,
            approval_kind=APPROVAL_KIND,
            work_artifact_version_ref=WorkArtifactVersionLocator(
                work_artifact_id=version_ref.work_artifact_id,
                work_artifact_version_id=version_ref.work_artifact_version_id,
            ),
            approved_artifact_digest=request.canonical_digest,
            decision_proposal_ref=DecisionProposalLocator(
                decision_id=str(decision.identity.decision_id),
                lineage_version=str(lineage.version.value),
                branch_id=str(lineage.branch_id),
            ),
            approver=HumanApprover(principal_id=principal.principal_id, actor_kind="HUMAN"),
            created_at=binding.created_at,
        )

    def require_closure_approval(
        self, approval: CustomerClosureApprovalRef | None, request: CustomerClosureRequest
    ) -> None:
        """Refuse unless another person approved exactly this request and the binding is stored."""
        if approval is None:
            raise ApprovalError("no decision of a person to close was given", code="sfx.approval.missing")
        approval.verify_digest()
        request.verify_digest()
        scope = (approval.tenant_id, approval.workspace_id, approval.work_item_id)
        if scope != (request.tenant_id, request.workspace_id, request.work_item_id):
            raise ApprovalError("approval of another scope", code="sfx.approval.tenant")
        if approval.approved_artifact_digest != request.canonical_digest:
            raise ApprovalError("approval of another closing request", code="sfx.approval.stale_digest")
        if approval.approver.principal_id == request.created_by.principal_id:
            raise ApprovalError("self-approval is forbidden", code="sfx.approval.self_approval")
        self._require_binding(
            APPROVAL_KIND,
            request,
            binding_id=approval.binding_id,
            decision_id=approval.decision_proposal_ref.decision_id,
            approver=approval.approver.principal_id,
        )
