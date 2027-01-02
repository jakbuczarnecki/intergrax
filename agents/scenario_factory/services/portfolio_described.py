# © Artur Czarnecki. All rights reserved.

"""What a person reads about an opportunity: the finding's words and the options assessed for it.

Only what records hold is returned. A cost or a risk no assessment states is ``None``: not known.
"""

from __future__ import annotations

from ..contracts import ArtifactVersionRef, Identifier, SfxContractModel
from ..contracts.base import ArrayOf
from ..discovery.finding_service import DiagnosticFindingService
from ..persistence import SfxArtifactStore, SfxScope
from ..portfolio import PortfolioEntry
from ..value.opportunity import DeclaredPoints, OpportunityAssessment


class AssessedOption(SfxContractModel):
    assessment_ref: ArtifactVersionRef
    option_id: Identifier
    title: str
    #: Declared points of the assessment, not money. ``None``: not known.
    cost: DeclaredPoints | None
    risk: DeclaredPoints | None


class OpportunityDescription(SfxContractModel):
    opportunity_id: Identifier
    #: The statement of the first finding behind the opportunity; ``None``: its record is not there.
    title: str | None
    #: Empty: nothing was assessed, so cost and risk are not known.
    options: ArrayOf[AssessedOption]


def _title(findings: DiagnosticFindingService, scope: SfxScope, entry: PortfolioEntry) -> str | None:
    for seen in entry.findings:
        for finding in findings.findings(scope, scenario_id=seen.scenario_id, run_id=seen.run_id):
            if finding.finding_id == seen.finding_id and finding.canonical_digest == seen.finding_digest:
                return finding.statement
    return None


def _options(records: SfxArtifactStore, scope: SfxScope, entry: PortfolioEntry) -> list[AssessedOption]:
    options: list[AssessedOption] = []
    for assessed in entry.assessments:
        ref = assessed.assessment_ref
        record = records.get(scope, ref.artifact_id, ref.version, OpportunityAssessment)
        if record is None or record.canonical_digest != ref.canonical_digest:
            continue
        options += [
            AssessedOption(
                assessment_ref=ref,
                option_id=option.option_id,
                title=option.title,
                cost=option.cost,
                risk=option.risk,
            )
            for option in record.options
            if option.option_id in assessed.option_ids
        ]
    return options


def describe(
    records: SfxArtifactStore,
    findings: DiagnosticFindingService,
    scope: SfxScope,
    entries: tuple[PortfolioEntry, ...],
) -> tuple[OpportunityDescription, ...]:
    return tuple(
        OpportunityDescription(
            opportunity_id=entry.opportunity_id,
            title=_title(findings, scope, entry),
            options=tuple(_options(records, scope, entry)),
        )
        for entry in entries
    )
