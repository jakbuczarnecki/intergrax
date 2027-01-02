# © Artur Czarnecki. All rights reserved.

"""The statements of one proposal, taken from stored records; nothing is retyped or invented.

Each function reads the current record of one part and returns its texts as statements, or the
reason the part is missing. A text is copied; a number of the record stands beside it as a detail.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..contracts import ArtifactVersionRef, PrincipalRef, SfxArtifactRecord
from ..discovery.finding_service import DiagnosticFindingService
from ..intake.environment import EnvironmentClass
from ..measurement.contracts import MeasurementPlan
from ..measurement.service import plan_artifact_id
from ..persistence import SfxArtifactStore, SfxScope, sfx_artifact_id
from ..persistence.scope import OPPORTUNITY_ASSESSMENT_KIND, STRATEGY_COMPARISON_KIND
from ..resolution.strategy import SolutionStrategyComparison, StrategyCriteria
from ..services.errors import SfxError
from ..value.opportunity import OpportunityAssessment
from .contracts import Detail, PartName, ProposalStatement


@dataclass(frozen=True, slots=True)
class Part:
    name: PartName
    statements: tuple[ProposalStatement, ...]
    note: str
    #: Everybody who wrote a record of this part; none of them approves the export.
    authors: tuple[PrincipalRef, ...] = ()


def _missing(name: PartName, reason: str) -> Part:
    return Part(name, (), f"not stated: {reason}")


def _statement(
    part: PartName,
    record: SfxArtifactRecord,
    member: str,
    text: str,
    details: Sequence[tuple[str, str]] = (),
    *,
    evidence: tuple[str, ...] = (),
) -> ProposalStatement:
    return ProposalStatement(
        part=part,
        text=text,
        proof_level="TECHNICAL" if evidence else None,
        evidence_refs=evidence,
        source_ref=record.artifact_ref(),
        source_member=member,
        details=tuple(Detail(name=name, value=value) for name, value in details),
    )


def findings_part(
    service: DiagnosticFindingService, scope: SfxScope, scenario_id: str, run_id: str | None
) -> tuple[Part, EnvironmentClass | None]:
    """The findings of one run, recomputed by the findings report; only a fact has a proof level."""
    name: PartName = "FINDINGS"
    if run_id is None:
        return _missing(name, "no diagnostic run was named"), None
    records = service.findings(scope, scenario_id=scenario_id, run_id=run_id)
    if not records:
        return _missing(name, f"no finding is recorded for run {run_id}"), None
    report = service.report(scope, scenario_id=scenario_id, run_id=run_id)
    statements: list[ProposalStatement] = []
    for finding in records:
        details = [("standing", finding.standing), ("confidence", finding.confidence), ("owner", finding.owner)]
        evidence: tuple[str, ...] = ()
        if finding.loss is not None:
            evidence = report.evidence_refs
            elsewhere = sorted(
                {line.counted_in for line in report.lines if line.finding_id == finding.finding_id and not line.counted}
            )
            details += [("recomputed_amount", finding.loss.amount), ("currency", finding.loss.currency)]
            if elsewhere:
                details.append(("already_counted_in", ", ".join(elsewhere)))
        statements.append(_statement(name, finding, "/statement", finding.statement, details, evidence=evidence))
    authors = tuple(finding.created_by for finding in records)
    return Part(name, tuple(statements), report.statement, authors), report.environment_class


def assessment_part(
    store: SfxArtifactStore, scope: SfxScope, scenario_id: str, findings: Sequence[ProposalStatement]
) -> Part:
    name: PartName = "ASSESSMENT"
    artifact_id = sfx_artifact_id(scenario_id, OPPORTUNITY_ASSESSMENT_KIND)
    record = store.current(scope, artifact_id, OpportunityAssessment)
    if record is None:
        return _missing(name, "no opportunity assessment is recorded")
    by_id = {option.option_id: (index, option) for index, option in enumerate(record.options)}
    statements: list[ProposalStatement] = []
    for item in record.ranking:
        index, option = by_id[item.option_id]
        details = [
            ("priority", str(item.priority)),
            ("score_low_of_10000", str(item.score_low)),
            ("score_high_of_10000", str(item.score_high)),
        ]
        if item.missing_inputs:
            details.append(("not_measured", ", ".join(item.missing_inputs)))
        statements.append(_statement(name, record, f"/options/{index}/title", option.title, details))
    result = [("result", record.result)]
    if record.result_option_id is not None:
        result.append(("result_option", record.result_option_id))
    statements.append(_statement(name, record, "/result", record.result, result))
    shown = {statement.source_ref.canonical_digest for statement in findings}
    cited = {ref.finding_digest for option in record.options for ref in option.finding_refs}
    note = "Options ranked under criteria recorded before the ranking; the ranking is a judgement, not a measurement."
    if cited - shown:
        note += f" It cites {len(cited - shown)} finding version(s) that this package does not show."
    return Part(name, tuple(statements), note, (record.created_by,))


def alternatives_part(store: SfxArtifactStore, scope: SfxScope, scenario_id: str) -> Part:
    name: PartName = "ALTERNATIVES"
    artifact_id = sfx_artifact_id(scenario_id, STRATEGY_COMPARISON_KIND)
    record = store.current(scope, artifact_id, SolutionStrategyComparison)
    if record is None:
        return _missing(name, "no solution strategy comparison is recorded")
    criteria = _criteria(store, scope, record.criteria_ref)
    statements = [
        _statement(name, criteria, f"/criteria/{index}/statement", item.statement, [("criterion", item.criterion_id)])
        for index, item in enumerate(criteria.criteria)
    ]
    for index, option in enumerate(record.options):
        solution = [("solution_class", option.solution_class)]
        statements.append(_statement(name, record, f"/options/{index}/summary", option.summary, solution))
        for number, judgement in enumerate(option.judgements):
            details = [*solution, ("criterion", judgement.criterion_id), ("verdict", judgement.verdict)]
            member = f"/options/{index}/judgements/{number}/basis"
            statements.append(_statement(name, record, member, judgement.basis, details))
    note = "Solution classes judged on criteria recorded beforehand; the comparison chooses none."
    return Part(name, tuple(statements), note, (record.created_by, criteria.created_by))


def _criteria(store: SfxArtifactStore, scope: SfxScope, ref: ArtifactVersionRef) -> StrategyCriteria:
    stored = store.get(scope, ref.artifact_id, ref.version, StrategyCriteria)
    if stored is None or stored.canonical_digest != ref.canonical_digest:
        raise SfxError(
            "sfx.proposal.unverifiable",
            f"the criteria {ref.artifact_id} v{ref.version} of the comparison are not stored; compare again",
            pointer="/ALTERNATIVES",
        )
    return stored


def plan_part(store: SfxArtifactStore, scope: SfxScope, scenario_id: str) -> Part:
    name: PartName = "EVALUATION_PLAN"
    record = store.current(scope, plan_artifact_id(scenario_id), MeasurementPlan)
    if record is None:
        return _missing(name, "no measurement plan is recorded")
    terms = record.terms
    details = [
        ("unit", terms.unit),
        ("baseline_stated_by_owner", terms.baseline),
        ("period_start", terms.period.start),
        ("period_end", terms.period.end),
        ("owner", terms.owner.principal_id),
    ]
    statements = (
        _statement(name, record, "/terms/metric", terms.metric, details),
        _statement(name, record, "/terms/source", terms.source),
        _statement(name, record, "/terms/calculation", terms.calculation),
    )
    note = "How success would be measured; nothing here is a result. This package shows no approval of the plan."
    return Part(name, statements, note, (record.created_by,))
