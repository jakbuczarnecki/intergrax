# © Artur Czarnecki. All rights reserved.

"""``BlueprintApprovalSource`` over the decision binding and ``ScenarioApprovalService``.

SFX stores no approval: the view is rebuilt from the Collaborative Work binding and the exact
artifact version it names, then ``require_valid`` decides. ``approval_ref`` is the binding id.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Literal

from intergrax.contracts.collaborative_decision_binding import CollaborativeDecisionBinding

from ..blueprint import ScenarioApprovalService, blueprint_contributors
from ..contracts import (
    ApprovalKind,
    DecisionProposalLocator,
    HumanApprover,
    ScenarioApprovalRef,
    ScenarioBlueprint,
    SfxArtifactRecord,
    SfxRecord,
    WorkArtifactVersionLocator,
)
from ..persistence import SfxArtifactStore, SfxPersistenceError, SfxScope, version_id


def recorded_approval_refs[RefT: SfxRecord](
    ref_type: type[RefT],
    approval_kind: ApprovalKind | Literal["PROPOSAL_EXPORT"],
    artifact: SfxArtifactRecord,
    bindings: Iterable[CollaborativeDecisionBinding],
) -> Iterator[RefT]:
    """The approval views of one exact version, oldest first, rebuilt from the decision bindings.

    A view is not proof: the caller has the service that owns the kind verify each one.
    """
    wanted = version_id(artifact.artifact_id, artifact.version)
    for binding in sorted(bindings, key=lambda item: (item.created_at, item.binding_id)):
        version = binding.work_artifact_version
        if version is None or version.work_artifact_version_id != wanted:
            continue
        proposal = binding.decision_proposal
        yield ref_type.sealed(
            tenant_id=artifact.tenant_id,
            workspace_id=artifact.workspace_id,
            work_item_id=binding.work_item_id,
            binding_id=binding.binding_id,
            approval_kind=approval_kind,
            work_artifact_version_ref=WorkArtifactVersionLocator(
                work_artifact_id=version.work_artifact_id,
                work_artifact_version_id=version.work_artifact_version_id,
            ),
            approved_artifact_digest=artifact.canonical_digest,
            decision_proposal_ref=DecisionProposalLocator(
                decision_id=str(proposal.identity.decision_id),
                lineage_version=str(proposal.lineage_ref.version.value),
                branch_id=str(proposal.lineage_ref.branch_id),
            ),
            approver=HumanApprover(principal_id=binding.created_by_principal_id, actor_kind="HUMAN"),
            created_at=binding.created_at,
        )


class RecordedBlueprintApprovals:
    """``engineering.port.BlueprintApprovalSource``; ``None`` for anything that does not verify."""

    def __init__(self, records: SfxArtifactStore, approvals: ScenarioApprovalService) -> None:
        self._records = records
        self._approvals = approvals

    def resolve_approval(self, *, tenant_id: str, workspace_id: str, approval_ref: str) -> ScenarioApprovalRef | None:
        try:
            return self._resolve(SfxScope(tenant_id, workspace_id), approval_ref)
        except (SfxPersistenceError, ValueError):
            return None

    def _resolve(self, scope: SfxScope, approval_ref: str) -> ScenarioApprovalRef | None:
        binding = self._records.get_decision_binding(scope, approval_ref)
        if binding is None or binding.work_artifact_version is None:
            return None
        version = binding.work_artifact_version
        artifact_id = version.work_artifact_id
        number = version.work_artifact_version_id.removeprefix(f"{artifact_id}:v")
        if not number.isdigit() or version_id(artifact_id, int(number)) != version.work_artifact_version_id:
            return None
        blueprint = self._records.get(scope, artifact_id, int(number), ScenarioBlueprint)
        if blueprint is None:
            return None
        proposal = binding.decision_proposal
        approval = ScenarioApprovalRef.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=binding.work_item_id,
            binding_id=binding.binding_id,
            approval_kind="BLUEPRINT_APPROVAL",
            work_artifact_version_ref=WorkArtifactVersionLocator(
                work_artifact_id=artifact_id,
                work_artifact_version_id=version.work_artifact_version_id,
            ),
            approved_artifact_digest=blueprint.canonical_digest,
            decision_proposal_ref=DecisionProposalLocator(
                decision_id=str(proposal.identity.decision_id),
                lineage_version=str(proposal.lineage_ref.version.value),
                branch_id=str(proposal.lineage_ref.branch_id),
            ),
            approver=HumanApprover(principal_id=binding.created_by_principal_id, actor_kind="HUMAN"),
            created_at=binding.created_at,
        )
        self._approvals.require_valid(
            approval,
            blueprint,
            approval_kind="BLUEPRINT_APPROVAL",
            contributors=blueprint_contributors(self._records, scope, blueprint),
        )
        return approval
