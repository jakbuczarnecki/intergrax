# © Artur Czarnecki. All rights reserved.

"""Approval of one ``IntegrationUse``: the decision binding of ``ScenarioApprovalService``."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import ClassVar

from intergrax.contracts.collaborative_work import CollaborativePrincipal, WorkArtifactVersionRef
from intergrax.contracts.human_approver import HumanApproverEvidence

from ..blueprint.approval import ScenarioApprovalService
from ..blueprint.errors import ApprovalError
from ..contracts import PrincipalRef, SfxArtifactRecord
from ..persistence import SfxArtifactStore, SfxScope, sfx_artifact_id
from ..persistence.scope import INTEGRATION_USE_APPROVAL_KIND
from .contracts import IntegrationUse, IntegrationUseApproval

_KIND = "INTEGRATION_USE_APPROVAL"


def use_approval_artifact_id(use: IntegrationUse) -> str:
    return sfx_artifact_id(use.scenario_id, INTEGRATION_USE_APPROVAL_KIND, use.artifact_id.rsplit(":", 1)[1])


class IntegrationUseApprovalService(ScenarioApprovalService):
    """One approval per declared use; whoever declared it never approves it."""

    approvable: ClassVar[Mapping[str, type[SfxArtifactRecord]]] = {_KIND: IntegrationUse}

    def approve_use(
        self,
        *,
        records: SfxArtifactStore,
        use: IntegrationUse,
        reviewed_digest: str,
        version_ref: WorkArtifactVersionRef,
        approver: HumanApproverEvidence,
        principal: CollaborativePrincipal,
        at: datetime,
        contributors: tuple[PrincipalRef, ...] = (),
        reason: str | None = None,
    ) -> IntegrationUseApproval:
        binding, decision = self._record_decision(
            approval_kind=_KIND,
            artifact=use,
            reviewed_digest=reviewed_digest,
            version_ref=version_ref,
            approver=approver,
            principal=principal,
            contributors=contributors,
            decision_proposal=None,
            reason=reason,
        )
        scope = SfxScope(use.tenant_id, use.workspace_id)
        artifact_id = use_approval_artifact_id(use)
        approval = IntegrationUseApproval.sealed(
            tenant_id=use.tenant_id,
            workspace_id=use.workspace_id,
            work_item_id=use.work_item_id,
            scenario_id=use.scenario_id,
            artifact_id=artifact_id,
            version=records.current_version_number(scope, artifact_id) + 1,
            created_at=at,
            created_by=PrincipalRef(principal_id=principal.principal_id, actor_kind="HUMAN"),
            use_ref=use.artifact_ref(),
            binding_id=binding.binding_id,
            decision_id=str(decision.identity.decision_id),
            approver=PrincipalRef(principal_id=principal.principal_id, actor_kind="HUMAN"),
        )
        records.append_envelope(scope, approval)
        return approval

    def require_use_approval(self, approval: IntegrationUseApproval, use: IntegrationUse) -> None:
        """Refuse unless a person approved exactly this use and the binding is stored."""
        approval.verify_digest()
        use.verify_digest()
        if approval.use_ref != use.artifact_ref():
            raise ApprovalError("approval of another use", code="sfx.approval.stale_digest")
        if approval.approver.principal_id == use.created_by.principal_id:
            raise ApprovalError("self-approval is forbidden", code="sfx.approval.self_approval")
        self._require_binding(
            _KIND,
            use,
            binding_id=approval.binding_id,
            decision_id=approval.decision_id,
            approver=approval.approver.principal_id,
        )
