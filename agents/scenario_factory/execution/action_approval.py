# © Artur Czarnecki. All rights reserved.

"""Approval of one ``ActionProposal``: the CON-13 decision binding of ``ScenarioApprovalService``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar

from intergrax.contracts.collaborative_decision_binding import CollaborativeDecisionBinding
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
from .action_records import ActionApprovalRef, ActionProposal

_KIND = "ACTION_APPROVAL"


class ActionApprovalService(ScenarioApprovalService):
    """One approval per proposal; the proposer never approves the own proposal."""

    approvable: ClassVar[Mapping[str, type[SfxArtifactRecord]]] = {_KIND: ActionProposal}

    def approve_action(
        self,
        *,
        proposal: ActionProposal,
        reviewed_digest: str,
        version_ref: WorkArtifactVersionRef,
        approver: HumanApproverEvidence,
        principal: CollaborativePrincipal,
        contributors: tuple[PrincipalRef, ...] = (),
        reason: str | None = None,
    ) -> ActionApprovalRef:
        binding, decision = self._record_decision(
            approval_kind=_KIND,
            artifact=proposal,
            reviewed_digest=reviewed_digest,
            version_ref=version_ref,
            approver=approver,
            principal=principal,
            contributors=contributors,
            decision_proposal=None,
            reason=reason,
        )
        lineage = decision.lineage_ref
        return ActionApprovalRef.sealed(
            tenant_id=proposal.tenant_id,
            workspace_id=proposal.workspace_id,
            work_item_id=proposal.work_item_id,
            binding_id=binding.binding_id,
            approval_kind=_KIND,
            work_artifact_version_ref=WorkArtifactVersionLocator(
                work_artifact_id=version_ref.work_artifact_id,
                work_artifact_version_id=version_ref.work_artifact_version_id,
            ),
            approved_artifact_digest=proposal.canonical_digest,
            decision_proposal_ref=DecisionProposalLocator(
                decision_id=str(decision.identity.decision_id),
                lineage_version=str(lineage.version.value),
                branch_id=str(lineage.branch_id),
            ),
            approver=HumanApprover(principal_id=principal.principal_id, actor_kind="HUMAN"),
            created_at=binding.created_at,
        )

    def backing_binding(self, proposal: ActionProposal, binding_id: str) -> CollaborativeDecisionBinding | None:
        """The stored binding that approves exactly this proposal by another than its author, else ``None``."""
        binding = self._bindings.get_binding(
            tenant_id=proposal.tenant_id, workspace_id=proposal.workspace_id, binding_id=binding_id
        )
        if binding is None or binding.created_by_principal_id == proposal.created_by.principal_id:
            return None
        try:
            self._require_binding(
                _KIND,
                proposal,
                binding_id=binding_id,
                decision_id=str(binding.decision_proposal.identity.decision_id),
                approver=binding.created_by_principal_id,
            )
        except ApprovalError:
            return None
        return binding

    def bindings_of(self, proposal: ActionProposal) -> tuple[CollaborativeDecisionBinding, ...]:
        """The stored bindings of the proposal's work item; ``backing_binding`` says which one approves it."""
        return self._bindings.list_bindings_for_work_item(
            tenant_id=proposal.tenant_id, workspace_id=proposal.workspace_id, work_item_id=proposal.work_item_id
        )

    def require_action_approval(self, approval: ActionApprovalRef | None, proposal: ActionProposal) -> None:
        """Refuse unless a person approved exactly this proposal and the binding is stored."""
        if approval is None:
            raise ApprovalError("no approval of this proposal was given", code="sfx.approval.missing")
        approval.verify_digest()
        proposal.verify_digest()
        scope = (approval.tenant_id, approval.workspace_id, approval.work_item_id)
        if scope != (proposal.tenant_id, proposal.workspace_id, proposal.work_item_id):
            raise ApprovalError("approval of another scope", code="sfx.approval.tenant")
        if approval.approved_artifact_digest != proposal.canonical_digest:
            raise ApprovalError("approval of another proposal", code="sfx.approval.stale_digest")
        if approval.approver.principal_id == proposal.created_by.principal_id:
            raise ApprovalError("self-approval is forbidden", code="sfx.approval.self_approval")
        self._require_binding(
            _KIND,
            proposal,
            binding_id=approval.binding_id,
            decision_id=approval.decision_proposal_ref.decision_id,
            approver=approval.approver.principal_id,
        )
