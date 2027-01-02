# © Artur Czarnecki. All rights reserved.

"""Composes the proposal package of one scenario from its stored records and keeps it (SFP-S8-08)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime

from ..contracts import PrincipalRef
from ..discovery.finding_service import DiagnosticFindingService
from ..intake.environment import EnvironmentClass
from ..intake.masking import active_masker
from ..persistence import SfxArtifactStore, SfxScope, sfx_artifact_id
from ..persistence.scope import PROPOSAL_PACKAGE_KIND
from ..proof_level import require_proven
from .commitment import require_no_commitment
from .contracts import COMMITMENT_NOTICE, Detail, ProposalPackage, ProposalPart, ProposalStatement
from .sources import alternatives_part, assessment_part, findings_part, plan_part

_STAMP = {"version", "created_at", "canonical_digest"}


@dataclass(frozen=True, slots=True)
class ProposalContent:
    """What the stored records say now, and who wrote them."""

    environment_class: EnvironmentClass | None
    parts: tuple[ProposalPart, ...]
    statements: tuple[ProposalStatement, ...]
    authors: tuple[PrincipalRef, ...]


def texts_of(statements: tuple[ProposalStatement, ...]) -> Iterator[tuple[str, str]]:
    """Every text a reader sees, with the record and member it comes from."""
    for item in statements:
        place = f"{item.part}/{item.source_ref.artifact_id}{item.source_member}"
        yield place, item.text
        for detail in item.details:
            yield f"{place}#{detail.name}", detail.value


def package_texts(package: ProposalPackage) -> Iterator[tuple[str, str]]:
    """The statements and the sentences around them, for the check of a finished package."""
    yield "commitment_notice", package.commitment_notice
    for part in package.parts:
        yield f"{part.part}/note", part.note
    yield from texts_of(package.statements)


def _masked(item: ProposalStatement) -> ProposalStatement:
    masker = active_masker()
    return item.model_copy(
        update={
            "text": masker.mask(item.text, "REPORT"),
            "details": tuple(
                Detail(name=detail.name, value=masker.mask(detail.value, "REPORT")) for detail in item.details
            ),
        }
    )


class ProposalPackageService:
    def __init__(self, *, records: SfxArtifactStore, findings: DiagnosticFindingService) -> None:
        self._records = records
        self._findings = findings

    def content(self, scope: SfxScope, scenario_id: str, run_id: str | None) -> ProposalContent:
        """Read every part from the current records; a commitment in any of them is refused."""
        found, environment = findings_part(self._findings, scope, scenario_id, run_id)
        parts = (
            found,
            assessment_part(self._records, scope, scenario_id, found.statements),
            alternatives_part(self._records, scope, scenario_id),
            plan_part(self._records, scope, scenario_id),
        )
        statements = tuple(statement for part in parts for statement in part.statements)
        require_no_commitment(texts_of(statements))
        return ProposalContent(
            environment_class=environment,
            parts=tuple(ProposalPart(part=part.name, present=bool(part.statements), note=part.note) for part in parts),
            statements=tuple(_masked(statement) for statement in statements),
            authors=tuple(author for part in parts for author in part.authors),
        )

    def compose(
        self,
        scope: SfxScope,
        *,
        scenario_id: str,
        work_item_id: str,
        run_id: str | None,
        created_by: PrincipalRef,
        created_at: datetime,
    ) -> ProposalPackage:
        """Store the package; the same content is not stored twice."""
        content = self.content(scope, scenario_id, run_id)
        artifact_id = sfx_artifact_id(scenario_id, PROPOSAL_PACKAGE_KIND)
        package = ProposalPackage.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=work_item_id,
            scenario_id=scenario_id,
            artifact_id=artifact_id,
            version=self._records.current_version_number(scope, artifact_id) + 1,
            created_at=created_at.isoformat(),
            created_by=created_by,
            run_id=run_id,
            environment_class=content.environment_class,
            parts=content.parts,
            statements=content.statements,
            commitment_notice=COMMITMENT_NOTICE,
        )
        require_proven(package.SCHEMA_ID, package.model_dump(mode="json", by_alias=True))
        current = self._records.current(scope, artifact_id, ProposalPackage)
        if current is not None and current.model_dump(exclude=_STAMP) == package.model_dump(exclude=_STAMP):
            return current
        self._records.append_envelope(scope, package)
        return package
