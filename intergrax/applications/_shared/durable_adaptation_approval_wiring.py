# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Bind one durable Governance stage approval behind the AHI approval port (IIS-W7-05).

The Governance owner records the approval (``StageApprovalStorePort.grant``) and the AHI
executor consults ``PolicyLearningApprovalStore`` before a production apply. The port passes
only proposal id and tenant, so one adapter carries exactly one approval: the host names the
reference and the scope, and the version and proposal are joined from the durable AHI records
(profile version ``created_by`` and the issued proposal). ``scope.artifact_id`` is the profile
artifact type value and ``scope.version_id`` the profile version id.
"""

from __future__ import annotations

from intergrax.integrations.contracts.base import IntegrationConfigurationError
from intergrax.runtime.adaptive.policy_learning_approval import PolicyLearningApprovalStore
from intergrax.runtime.adaptive.profile_version_store import (
    ProfileVersionStore,
    SQLiteProfileVersionStore,
)
from intergrax.runtime.adaptive.promotion_authority import ProposalStoreIssuedLedger
from intergrax.runtime.adaptive.proposal_store import ProposalStore, SQLiteProposalStore
from intergrax.runtime.governance.contracts.stage_approval import (
    StageApprovalError,
    StageApprovalRefusedError,
    StageApprovalScope,
    StageApprovalStage,
    StageApprovalStorePort,
)
from intergrax.runtime.governance.sqlite_stage_approval_store import SQLiteStageApprovalStore


class _StageApprovalBackedApproval:
    """Read-only view of one Governance approval; it records nothing."""

    def __init__(
        self,
        *,
        approval_store: StageApprovalStorePort,
        ledger: ProposalStoreIssuedLedger,
        profile_version_store: ProfileVersionStore,
        scope: StageApprovalScope,
        reference: str,
        task_class: str,
    ) -> None:
        self._approval_store = approval_store
        self._ledger = ledger
        self._profile_version_store = profile_version_store
        self._scope = scope
        self._reference = reference
        self._task_class = task_class

    def is_approved(self, proposal_id: str, *, tenant_id: str) -> bool:
        scope = self._scope
        if tenant_id != scope.tenant_id:
            return False
        record = self._profile_version_store.get(scope.version_id)
        if (
            record is None
            or record.tenant_id != tenant_id
            or record.task_class != self._task_class
            or record.artifact_type.value != scope.artifact_id
            or record.created_by != proposal_id
        ):
            return False
        issued = self._ledger.get_issued(proposal_id, tenant_id=tenant_id, task_class=self._task_class)
        if issued is None:
            return False
        draft = issued.candidate.profile_draft
        if draft is None or draft.version_id != scope.version_id:
            return False
        try:
            approval = self._approval_store.verify(self._reference, scope)
        except StageApprovalRefusedError:
            return False
        # Governance refuses approver == requester; the proposing engine may not approve either.
        return approval.approver_id.strip().casefold() != issued.candidate.source_engine.strip().casefold()

    def record_approval(self, proposal_id: str, *, tenant_id: str, approver_id: str) -> None:
        raise StageApprovalError(
            "the Governance owner records stage approvals with requester, version and stage; "
            "a proposal id and tenant are not enough"
        )

    def clear(self) -> None:
        raise StageApprovalError("durable Governance approvals are not cleared through the AHI port")


def wire_durable_adaptation_approval(
    *,
    approval_store: StageApprovalStorePort,
    proposal_store: ProposalStore,
    profile_version_store: ProfileVersionStore,
    scope: StageApprovalScope,
    reference: str,
    task_class: str,
) -> PolicyLearningApprovalStore:
    """Return the approval port for one production promotion, or refuse a non-durable setup.

    The result is the ``approval_store`` of an ``AdaptationExecutor`` the host composes itself.
    """
    if not (
        isinstance(approval_store, SQLiteStageApprovalStore)
        and isinstance(proposal_store, SQLiteProposalStore)
        and isinstance(profile_version_store, SQLiteProfileVersionStore)
    ):
        raise IntegrationConfigurationError(
            "durable adaptation approval requires durable approval, proposal and profile version stores"
        )
    if scope.stage is not StageApprovalStage.PRODUCTION:
        raise IntegrationConfigurationError("AHI consults approval for production apply only")
    if not reference.strip() or not task_class.strip():
        raise IntegrationConfigurationError("durable adaptation approval requires a reference and a task class")
    return _StageApprovalBackedApproval(
        approval_store=approval_store,
        ledger=ProposalStoreIssuedLedger(proposal_store),
        profile_version_store=profile_version_store,
        scope=scope,
        reference=reference,
        task_class=task_class,
    )
