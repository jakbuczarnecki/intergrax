# © Artur Czarnecki. All rights reserved.

"""Export of one exact dossier, behind its own human decision (OD-SFX-18).

The approval is the platform decision binding through ``ScenarioApprovalService`` with kind
``DOSSIER_EXPORT``: identity-provider human, not an author of what is exported, one decision
for one thing, bound to the dossier digest. SFX stores no approval of its own.
"""

from __future__ import annotations

from dataclasses import dataclass

from intergrax.contracts.collaborative_work import CollaborativePrincipal, WorkArtifactVersionRef
from intergrax.contracts.decision_record import DecisionProposalRef
from intergrax.contracts.human_approver import HumanApproverEvidence

from ..blueprint import ScenarioApprovalService, artifact_author, blueprint_contributors
from ..canonical import canonical_json_bytes
from ..catalog.loading import load_ref
from ..contracts import (
    ArtifactVersionRef,
    PrincipalRef,
    ScenarioAdmissionDossier,
    ScenarioApprovalRef,
    ScenarioBlueprint,
    ScenarioQualificationRecord,
)
from ..intake.masking import bound_masker
from ..persistence import SfxArtifactStore, SfxPersistenceError, SfxScope, version_id
from ..proof_level import require_proven_bytes
from .assembler import require_current
from .errors import DossierError


@dataclass(frozen=True, slots=True)
class DossierExport:
    """The canonical bytes handed to the admission owner; still not an admission."""

    dossier: ScenarioAdmissionDossier
    approval: ScenarioApprovalRef
    content: bytes

    def __post_init__(self) -> None:
        require_proven_bytes(self.dossier.SCHEMA_ID, self.content)


class DossierExportService:
    def __init__(self, records: SfxArtifactStore, approvals: ScenarioApprovalService) -> None:
        self._records = records
        self._approvals = approvals

    def approve_export(
        self,
        scope: SfxScope,
        *,
        scenario_id: str,
        dossier_ref: ArtifactVersionRef,
        reviewed_digest: str,
        approver: HumanApproverEvidence,
        principal: CollaborativePrincipal,
        decision_proposal: DecisionProposalRef | None = None,
        reason: str | None = None,
    ) -> ScenarioApprovalRef:
        """Record the export decision. ``approver`` and ``principal`` come from the door."""
        dossier, contributors = self._current(scope, scenario_id, dossier_ref)
        return self._approvals.approve(
            approval_kind="DOSSIER_EXPORT",
            artifact=dossier,
            reviewed_digest=reviewed_digest,
            version_ref=WorkArtifactVersionRef(
                tenant_id=dossier.tenant_id,
                workspace_id=dossier.workspace_id,
                work_item_id=dossier.work_item_id,
                work_artifact_id=dossier.artifact_id,
                work_artifact_version_id=version_id(dossier.artifact_id, dossier.version),
            ),
            decision_proposal=decision_proposal,
            approver=approver,
            principal=principal,
            contributors=contributors,
            reason=reason,
        )

    def export(
        self,
        scope: SfxScope,
        *,
        scenario_id: str,
        dossier_ref: ArtifactVersionRef,
        approval: ScenarioApprovalRef,
    ) -> DossierExport:
        dossier, contributors = self._current(scope, scenario_id, dossier_ref)
        self._approvals.require_valid(approval, dossier, approval_kind="DOSSIER_EXPORT", contributors=contributors)
        content = canonical_json_bytes(dossier)
        masker = bound_masker()
        decoded = content.decode("utf-8")
        if masker is not None and masker.mask(decoded, "REPORT") != decoded:
            raise DossierError("the dossier holds a personal field", code="sfx.dossier.personal_data")
        return DossierExport(dossier, approval, content)

    def _current(
        self, scope: SfxScope, scenario_id: str, dossier_ref: ArtifactVersionRef
    ) -> tuple[ScenarioAdmissionDossier, tuple[PrincipalRef, ...]]:
        """The dossier and its authors; refused when it or anything it names has moved."""
        try:
            dossier = load_ref(self._records, scope, scenario_id, dossier_ref, ScenarioAdmissionDossier)
            for ref in (dossier_ref, *dossier.canonical_artifacts, *dossier.qualification_record_refs):
                self._records.require_reference(scope, scenario_id, ref)
                if not require_current(self._records, scope, ref):
                    raise DossierError("the dossier is out of date", code="sfx.dossier.stale")
            authors: list[PrincipalRef] = []
            for ref in dossier.qualification_record_refs:
                record = load_ref(self._records, scope, scenario_id, ref, ScenarioQualificationRecord)
                authors.append(record.implementer)
                if record.verifier is not None:
                    authors.append(record.verifier)
            for ref in dossier.canonical_artifacts:
                authors.append(artifact_author(self._records, scope, scenario_id, ref))
                if ref.schema_id == ScenarioBlueprint.SCHEMA_ID:
                    blueprint = load_ref(self._records, scope, scenario_id, ref, ScenarioBlueprint)
                    authors.extend(blueprint_contributors(self._records, scope, blueprint))
        except SfxPersistenceError as error:
            raise DossierError("the dossier cannot be verified", code="sfx.dossier.unverifiable") from error
        return dossier, tuple(authors)
