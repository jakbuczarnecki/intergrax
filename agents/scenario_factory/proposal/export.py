# © Artur Czarnecki. All rights reserved.

"""Export of one proposal package, behind its own human decision (SFP-S8-08).

Nothing is handed to the customer that a person who wrote none of it has not approved, that has
been replaced, or whose source records have moved since it was composed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from intergrax.contracts.collaborative_work import CollaborativePrincipal, WorkArtifactVersionRef
from intergrax.contracts.human_approver import HumanApproverEvidence

from ..canonical import canonical_json_bytes
from ..intake.masking import bound_masker
from ..persistence import SfxArtifactStore, SfxScope, version_id
from ..proof_level import require_proven_bytes
from ..services.errors import SfxError
from .approval import ProposalApprovalService
from .commitment import require_no_commitment
from .contracts import ProposalApprovalRef, ProposalPackage
from .render import render_proposal_package
from .service import ProposalContent, ProposalPackageService, package_texts


@dataclass(frozen=True, slots=True)
class ProposalExport:
    """The approved package: its canonical bytes, the readable text and the approval."""

    package: ProposalPackage
    approval: ProposalApprovalRef
    #: File name to bytes: ``package.json``, ``proposal.txt``, ``approval.json``.
    files: tuple[tuple[str, bytes], ...]

    def __post_init__(self) -> None:
        require_proven_bytes(self.package.SCHEMA_ID, dict(self.files)["package.json"])
        require_no_commitment(package_texts(self.package))

    def write(self, destination: Path) -> None:
        """Write into a directory that does not exist yet."""
        destination.mkdir(parents=False, exist_ok=False)
        for name, content in self.files:
            (destination / name).write_bytes(content)


class ProposalExportService:
    def __init__(
        self, *, records: SfxArtifactStore, packages: ProposalPackageService, approvals: ProposalApprovalService
    ) -> None:
        self._records = records
        self._packages = packages
        self._approvals = approvals

    def approve(
        self,
        scope: SfxScope,
        *,
        package: ProposalPackage,
        reviewed_digest: str,
        approver: HumanApproverEvidence,
        principal: CollaborativePrincipal,
        reason: str | None = None,
    ) -> ProposalApprovalRef:
        """``approver`` and ``principal`` come from the door, never from its payload."""
        content = self._current(scope, package)
        return self._approvals.approve_proposal(
            package=package,
            reviewed_digest=reviewed_digest,
            version_ref=WorkArtifactVersionRef(
                tenant_id=package.tenant_id,
                workspace_id=package.workspace_id,
                work_item_id=package.work_item_id,
                work_artifact_id=package.artifact_id,
                work_artifact_version_id=version_id(package.artifact_id, package.version),
            ),
            approver=approver,
            principal=principal,
            contributors=content.authors,
            reason=reason,
        )

    def export(
        self, scope: SfxScope, *, package: ProposalPackage, approval: ProposalApprovalRef | None
    ) -> ProposalExport:
        content = self._current(scope, package)
        self._approvals.require_proposal_approval(approval, package, content.authors)
        assert approval is not None
        body = canonical_json_bytes(package)
        masker = bound_masker()
        decoded = body.decode("utf-8")
        if masker is not None and masker.mask(decoded, "REPORT") != decoded:
            raise SfxError(
                "sfx.proposal.personal_data",
                "the package holds a personal field; compose it again under the masker of the data",
                pointer="/statements",
            )
        files = (
            ("approval.json", canonical_json_bytes(approval)),
            ("package.json", body),
            ("proposal.txt", render_proposal_package(package).encode("utf-8")),
        )
        return ProposalExport(package, approval, files)

    def _current(self, scope: SfxScope, package: ProposalPackage) -> ProposalContent:
        """The package must be the stored current one and still say what its records say."""
        scope.require(tenant_id=package.tenant_id, workspace_id=package.workspace_id)
        package.verify_digest()
        stored = self._records.current(scope, package.artifact_id, ProposalPackage)
        if stored is None or stored.canonical_digest != package.canonical_digest:
            raise SfxError(
                "sfx.proposal.superseded",
                "this is not the current stored package; compose the package and review that one",
                pointer="/package",
            )
        content = self._packages.content(scope, package.scenario_id, package.run_id)
        if (content.parts, content.statements) != (package.parts, package.statements):
            raise SfxError(
                "sfx.proposal.stale",
                "a source record changed after the package was composed; compose it again",
                pointer="/statements",
            )
        return content
