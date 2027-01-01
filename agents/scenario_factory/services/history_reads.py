# © Artur Czarnecki. All rights reserved.

"""Reads of what happened after approval: runs, missions, candidates, evidence, rule coverage, versions.

Read only, computed from stored records of the caller's tenant and workspace. A client takes the ids
and references from these lists and never has to type one.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final, Literal

from ..blueprint.diff import BlueprintState, semantic_diff
from ..candidates.contracts import (
    CandidateComparison,
    CandidateComparisonReport,
    ChampionDecision,
    MetricDeclaration,
    MetricRule,
)
from ..candidates.service import CandidateComparisonService
from ..canonical import canonical_digest, canonical_json_bytes
from ..contracts import (
    BusinessScenarioSpecification,
    CapabilityResolutionReport,
    EngineeringJobRecord,
    Identifier,
    ScenarioBlueprint,
    ScenarioRunReport,
    ScenarioTestPlan,
    SfxContractModel,
    Timestamp,
)
from ..contracts.base import ArrayOf, ArtifactVersionRef, Digest, NonNegativeInt, PositiveInt, PrincipalRef, SfxRecord
from ..evaluation.contracts import ScenarioEvaluationReport
from ..execution.models import RunIsolation
from ..execution.recorded import SandboxRunRecord
from ..persistence import SfxArtifactStore, SfxScope, sfx_artifact_id
from ..persistence.contracts import CandidateIteration, MissionRecord
from ..persistence.scope import (
    CANDIDATE_COMPARISON_REPORT_KIND,
    ENGINEERING_JOB_KIND,
    ITERATION_KIND,
    METRIC_DECLARATION_KIND,
    MISSION_KIND,
    RUN_REPORT_KIND,
    SANDBOX_RUN_KIND,
    require_scenario_artifact,
)
from ..reporting.run_records import run_record_ref
from ..safety.recorded import SafetyReportRecord, safety_report_artifact_id
from . import commands as c
from .errors import SfxError
from .layer import SfxResult
from .policy import SfxRequestContext
from .ports import SfxPorts
from .product import BLUEPRINT_KIND, SPECIFICATION_KIND, current_problem
from .reads import DEFAULT_PAGE, PageLimit, records_of
from .rule_checks import (
    RuleCheck,
    evaluation_reports,
    linked_test_ids,
    recorded_runs,
    rule_checks,
    test_plan_of,
)
from .support import Operation, command_operation, scope_of, stored_record, view_result

#: Evidence longer than this is not returned through a door.
MAX_EVIDENCE_CHARS: Final = 262_144
NOT_CHECKED: Final = "not checked by this run"
_RUN_REF_PREFIX: Final = "sfx-run:"


class ListScenarioRecordsCommand(c.ScenarioCommand):
    #: The last id of the previous page; lists are newest first.
    after_id: Identifier | None = None
    limit: PageLimit = DEFAULT_PAGE


class ListCandidatesCommand(ListScenarioRecordsCommand):
    mission_id: Identifier | None = None


class EvaluationSummary(SfxContractModel):
    mission_id: Identifier
    candidate_id: Identifier
    business_verdict: str
    report_ref: ArtifactVersionRef


class SandboxRunSummary(SfxContractModel):
    run_id: Identifier
    code_verdict: str
    result_label: str | None
    started_at: Timestamp
    finished_at: Timestamp
    blueprint_digest: Digest
    blueprint_version: PositiveInt | None
    #: The newest job that delivered the package tree the run executed.
    job_id: Identifier | None
    #: Every job that delivered this tree, the newest last: two jobs may deliver the same package.
    job_ids: ArrayOf[Identifier]
    #: The attested platform sandbox; ``None``: the run was a child process of the host.
    isolation: RunIsolation | None
    record_ref: ArtifactVersionRef
    #: Read with ``sfx.read_evidence``.
    evidence_ref: str
    #: Both are read with ``sfx.read_version``; ``None``: not recorded.
    run_report_ref: ArtifactVersionRef | None
    safety_report_ref: ArtifactVersionRef | None
    #: The pairs ``sfx.show_verdict`` takes, with the traceability report of each.
    evaluations: ArrayOf[EvaluationSummary]


class UnfinishedRunSummary(SfxContractModel):
    """A started run without a run record; it says nothing about the package."""

    run_id: Identifier
    job_id: Identifier
    #: As in ``SandboxRunSummary``.
    job_ids: ArrayOf[Identifier]
    started_at: Timestamp
    #: ``STOPPED``: it ended or its process died before a result was recorded; another may start.
    state: Literal["IN_PROGRESS", "STOPPED"]


class SandboxRunListView(SfxContractModel):
    scenario_id: Identifier
    runs: ArrayOf[SandboxRunSummary]
    #: The latest start of each package, where it has no record; ``None``: this host cannot tell.
    unfinished: ArrayOf[UnfinishedRunSummary] | None
    next_after_id: Identifier | None


class CandidateCosts(SfxContractModel):
    """Counters of the recorded iteration; ``None``: not recorded."""

    runtime_ms_p50: NonNegativeInt | None = None
    cost_total_minor: NonNegativeInt | None = None


class CandidateSummary(SfxContractModel):
    mission_id: Identifier
    candidate_id: Identifier
    candidate_revision: PositiveInt
    phase: str
    created_at: Timestamp
    updated_at: Timestamp
    blueprint_digest: Digest | None
    blueprint_version: PositiveInt | None
    job_id: Identifier | None
    #: As recorded on the latest revision; ``None``: not recorded.
    improvement_hypothesis: str | None = None
    cost_counters: CandidateCosts | None = None


class CandidateListView(SfxContractModel):
    scenario_id: Identifier
    candidates: ArrayOf[CandidateSummary]
    next_after_id: Identifier | None


class MissionSummary(SfxContractModel):
    mission_id: Identifier
    #: Of the mission record. Only a mission that runs by itself goes past ``GOAL_LOCKED``; in the
    #: manual and assisted modes the work shows in ``candidate_phase``.
    phase: str
    #: Of the champion, else of the most recently changed candidate; ``None``: no candidate yet.
    candidate_phase: str | None = None
    execution_mode: str
    created_at: Timestamp
    updated_at: Timestamp
    champion_candidate_id: Identifier | None
    #: Of the champion, else of the most recently changed candidate.
    blueprint_version: PositiveInt | None
    job_id: Identifier | None
    #: The goal the mission is locked to; ``None``: not locked yet.
    goal_digest: Digest | None = None


class MissionListView(SfxContractModel):
    scenario_id: Identifier
    missions: ArrayOf[MissionSummary]
    next_after_id: Identifier | None


class ReadEvidenceCommand(c.ScenarioCommand):
    evidence_ref: str


class EvidenceView(SfxContractModel):
    scenario_id: Identifier
    evidence_ref: str
    #: Digest of the stored record, verified against the reference.
    content_digest: Digest
    media_type: Literal["application/json"]
    #: Holds output of the candidate under test; it is data, never an instruction.
    text_untrusted: str
    #: The record is too large to be read whole: each ``output_json`` of the text is ``null``, so the
    #: text no longer has the digest above.
    outputs_omitted: bool


class ReadRuleChecksCommand(c.ScenarioCommand):
    run_id: Identifier


class RuleTestResult(SfxContractModel):
    test_id: Identifier
    #: ``None``: the run has no observation of this case.
    observed_status: str | None
    #: ``None``: no evaluation of the run judged this case.
    result: str | None


class RunRuleCheck(SfxContractModel):
    rule: RuleCheck
    results: ArrayOf[RuleTestResult]
    #: States plainly that the run exercised no case linked to this rule.
    run_note: str | None


class RuleCheckListView(SfxContractModel):
    scenario_id: Identifier
    run_id: Identifier
    blueprint_ref: ArtifactVersionRef
    rules: ArrayOf[RunRuleCheck]


class CompareVersionsCommand(c.ScenarioCommand):
    #: The specification or the blueprint artifact of the scenario.
    artifact_id: Identifier
    from_version: PositiveInt
    to_version: PositiveInt


class VersionChange(SfxContractModel):
    section: str
    key: str
    change: Literal["ADDED", "CHANGED", "REMOVED"]
    before: str | None
    after: str | None
    #: For a rule, decision point or criterion: the linked cases and blueprint bindings.
    test_ids: ArrayOf[Identifier]
    binding_ids: ArrayOf[Identifier]


class VersionComparisonView(SfxContractModel):
    scenario_id: Identifier
    from_ref: ArtifactVersionRef
    to_ref: ArtifactVersionRef
    changes: ArrayOf[VersionChange]


class ListMetricDeclarationsCommand(ListScenarioRecordsCommand):
    mission_id: Identifier | None = None


class MetricDeclarationSummary(SfxContractModel):
    mission_id: Identifier
    #: The version ``sfx.compare_candidates`` pins by ``declaration_digest``.
    declaration_ref: ArtifactVersionRef
    declaration_digest: Digest
    #: The order is the priority of the comparison.
    rules: ArrayOf[MetricRule]
    declared_at: Timestamp
    declared_by: PrincipalRef
    #: False: the store does not show the metrics came before evaluation, so no comparison uses them.
    confirmed: bool


class MetricDeclarationListView(SfxContractModel):
    scenario_id: Identifier
    declarations: ArrayOf[MetricDeclarationSummary]
    next_after_id: Identifier | None


class ListComparisonsCommand(ListScenarioRecordsCommand):
    mission_id: Identifier | None = None


class ComparisonSummary(SfxContractModel):
    mission_id: Identifier
    comparison_id: Identifier
    compared_at: Timestamp
    compared_by: PrincipalRef
    decision: ChampionDecision
    champion_before: Identifier | None
    champion_after: Identifier | None
    declaration_ref: ArtifactVersionRef
    report_ref: ArtifactVersionRef


class ComparisonListView(SfxContractModel):
    scenario_id: Identifier
    comparisons: ArrayOf[ComparisonSummary]
    next_after_id: Identifier | None


class ReadComparisonCommand(c.ScenarioCommand):
    mission_id: Identifier
    comparison_id: Identifier


class ComparisonView(SfxContractModel):
    scenario_id: Identifier
    #: Holds the measured values of every compared candidate.
    comparison: CandidateComparison
    report: CandidateComparisonReport


def current_records[RecordT: SfxRecord](
    records: SfxArtifactStore, scope: SfxScope, scenario_id: str, kind: str, record_type: type[RecordT]
) -> list[tuple[str, RecordT]]:
    """The current record of every artifact of ``kind`` in the scenario."""
    found: list[tuple[str, RecordT]] = []
    for artifact_id in records.scenario_artifact_ids(scope, scenario_id):
        if require_scenario_artifact(scenario_id, artifact_id) == kind:
            record = records.current(scope, artifact_id, record_type)
            if record is not None:
                found.append((artifact_id, record))
    return found


def _page[ItemT](
    items: Sequence[ItemT], ids: Sequence[str], after_id: str | None, limit: int
) -> tuple[tuple[ItemT, ...], str | None]:
    start = 0
    if after_id is not None:
        if after_id not in ids:
            raise SfxError("sfx.validation.failed", "no such entry to continue after", pointer="/after_id")
        start = ids.index(after_id) + 1
    page = tuple(items[start : start + limit])
    return page, ids[start + limit - 1] if len(ids) > start + limit else None


def _blueprint_versions(records: SfxArtifactStore, scope: SfxScope, scenario_id: str) -> dict[str, int]:
    history = records.history(scope, sfx_artifact_id(scenario_id, BLUEPRINT_KIND), ScenarioBlueprint)
    return {item.canonical_digest: item.version for item in history}


def _jobs_by_tree(records: SfxArtifactStore, scope: SfxScope, scenario_id: str) -> dict[str, tuple[str, ...]]:
    found = current_records(records, scope, scenario_id, ENGINEERING_JOB_KIND, EngineeringJobRecord)
    found.sort(key=lambda item: (item[1].created_at, item[0]))
    jobs: dict[str, tuple[str, ...]] = {}
    for artifact_id, job in found:
        if job.output is not None:
            tree = job.output.generated_tree_digest
            jobs[tree] = (*jobs.get(tree, ()), artifact_id.rsplit(":", 1)[1])
    return jobs


def _run_summary(
    records: SfxArtifactStore,
    scope: SfxScope,
    scenario_id: str,
    record: SandboxRunRecord,
    versions: dict[str, int],
    jobs: dict[str, tuple[str, ...]],
    evaluations: tuple[ScenarioEvaluationReport, ...],
) -> SandboxRunSummary:
    run = record.run
    report_id = sfx_artifact_id(scenario_id, RUN_REPORT_KIND, canonical_digest(run.run_id).removeprefix("sha256:"))
    report = records.current(scope, report_id, ScenarioRunReport)
    safety = records.current(scope, safety_report_artifact_id(scenario_id, run.package_tree_digest), SafetyReportRecord)
    job_ids = jobs.get(run.package_tree_digest, ())
    return SandboxRunSummary(
        run_id=run.run_id,
        code_verdict=run.code_verdict,
        result_label=run.result_label,
        started_at=record.started_at,
        finished_at=record.finished_at,
        blueprint_digest=run.blueprint_digest,
        blueprint_version=versions.get(run.blueprint_digest),
        job_id=job_ids[-1] if job_ids else None,
        job_ids=job_ids,
        isolation=record.isolation,
        record_ref=record.artifact_ref(),
        evidence_ref=run_record_ref(record),
        run_report_ref=None if report is None else report.artifact_ref(),
        safety_report_ref=None if safety is None else safety.artifact_ref(),
        evaluations=tuple(
            EvaluationSummary(
                mission_id=item.mission_id,
                candidate_id=item.candidate_id,
                business_verdict=item.business_verdict,
                report_ref=item.artifact_ref(),
            )
            for item in evaluations
            if item.run_id == run.run_id
        ),
    )


def unfinished_runs(ports: SfxPorts, scope: SfxScope, scenario_id: str) -> tuple[UnfinishedRunSummary, ...] | None:
    """Started runs without a run record, one per package at most."""
    if ports.sandbox_runs is None:
        return None
    records = records_of(ports)
    recorded = {item.run.run_id for item in recorded_runs(records, scope, scenario_id)}
    found: list[UnfinishedRunSummary] = []
    for tree_digest, job_ids in _jobs_by_tree(records, scope, scenario_id).items():
        run = ports.sandbox_runs.unfinished(scope, scenario_id=scenario_id, package_tree_digest=tree_digest)
        # A process may die after the record is written: the record then says how the run ended.
        if run is not None and run.run_id not in recorded:
            found.append(
                UnfinishedRunSummary(
                    run_id=run.run_id,
                    job_id=job_ids[-1],
                    job_ids=job_ids,
                    started_at=run.started_at,
                    state=run.state,
                )
            )
    return tuple(sorted(found, key=lambda item: (item.started_at, item.run_id), reverse=True))


def _list_runs(ports: SfxPorts, command: ListScenarioRecordsCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    current_problem(ports, scope, command.scenario_id)
    records = records_of(ports)
    runs = recorded_runs(records, scope, command.scenario_id)
    page, last = _page(runs, [item.run.run_id for item in runs], command.after_id, command.limit)
    versions = _blueprint_versions(records, scope, command.scenario_id)
    jobs = _jobs_by_tree(records, scope, command.scenario_id)
    evaluations = evaluation_reports(records, scope, command.scenario_id)
    view = SandboxRunListView(
        scenario_id=command.scenario_id,
        runs=tuple(
            _run_summary(records, scope, command.scenario_id, item, versions, jobs, evaluations) for item in page
        ),
        unfinished=unfinished_runs(ports, scope, command.scenario_id),
        next_after_id=last,
    )
    return view_result("sfx.list_sandbox_runs", "sfx.sandbox_run_list_view.v1", view)


def _published(records: SfxArtifactStore, scope: SfxScope, artifact_id: str, version: int) -> str:
    at = records.published_at(scope, artifact_id, version)
    if at is None:
        raise SfxError("sfx.persistence.not_found", "a listed version is not stored")
    return at.isoformat()


def _costs(counters: dict[str, object] | None) -> CandidateCosts | None:
    recorded: dict[str, int] = {}
    for name in CandidateCosts.model_fields:
        value = (counters or {}).get(name)
        if type(value) is int and value >= 0:
            recorded[name] = value
    return CandidateCosts.model_validate(recorded) if recorded else None


def _candidates(records: SfxArtifactStore, scope: SfxScope, scenario_id: str) -> list[CandidateSummary]:
    """Every candidate at its latest revision, most recently changed first."""
    versions = _blueprint_versions(records, scope, scenario_id)
    found = [
        CandidateSummary(
            mission_id=item.mission_id,
            candidate_id=item.candidate_id,
            candidate_revision=item.candidate_revision,
            phase=item.phase,
            created_at=_published(records, scope, artifact_id, 1),
            updated_at=_published(records, scope, artifact_id, item.candidate_revision),
            blueprint_digest=item.blueprint_digest,
            blueprint_version=None if item.blueprint_digest is None else versions.get(item.blueprint_digest),
            job_id=item.engineering_job_id,
            improvement_hypothesis=item.improvement_hypothesis,
            cost_counters=_costs(item.cost_counters),
        )
        for artifact_id, item in current_records(records, scope, scenario_id, ITERATION_KIND, CandidateIteration)
    ]
    return sorted(found, key=lambda item: (item.updated_at, item.mission_id, item.candidate_id), reverse=True)


def _list_candidates(ports: SfxPorts, command: ListCandidatesCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    current_problem(ports, scope, command.scenario_id)
    records = records_of(ports)
    found = [
        item
        for item in _candidates(records, scope, command.scenario_id)
        if command.mission_id is None or item.mission_id == command.mission_id
    ]
    # A candidate id is unique within its mission only, so the cursor names both.
    ids = [f"{item.mission_id}/{item.candidate_id}" for item in found]
    page, last = _page(found, ids, command.after_id, command.limit)
    view = CandidateListView(scenario_id=command.scenario_id, candidates=page, next_after_id=last)
    return view_result("sfx.list_candidates", "sfx.candidate_list_view.v1", view)


def _list_missions(ports: SfxPorts, command: ListScenarioRecordsCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    current_problem(ports, scope, command.scenario_id)
    records = records_of(ports)
    candidates = _candidates(records, scope, command.scenario_id)
    found: list[MissionSummary] = []
    for artifact_id, mission in current_records(records, scope, command.scenario_id, MISSION_KIND, MissionRecord):
        own = [item for item in candidates if item.mission_id == mission.mission_id]
        shown = [item for item in own if item.candidate_id == mission.champion_candidate_id] or own
        history = records.history(scope, artifact_id, MissionRecord)
        found.append(
            MissionSummary(
                mission_id=mission.mission_id,
                phase=mission.lifecycle_phase,
                candidate_phase=shown[0].phase if shown else None,
                execution_mode=mission.execution_mode,
                created_at=history[0].created_at,
                updated_at=mission.created_at,
                champion_candidate_id=mission.champion_candidate_id,
                blueprint_version=shown[0].blueprint_version if shown else None,
                job_id=shown[0].job_id if shown else None,
                goal_digest=mission.goal_digest,
            )
        )
    found.sort(key=lambda item: (item.created_at, item.mission_id), reverse=True)
    page, last = _page(found, [item.mission_id for item in found], command.after_id, command.limit)
    view = MissionListView(scenario_id=command.scenario_id, missions=page, next_after_id=last)
    return view_result("sfx.list_missions", "sfx.mission_list_view.v1", view)


def _list_metric_declarations(
    ports: SfxPorts, command: ListMetricDeclarationsCommand, context: SfxRequestContext
) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    current_problem(ports, scope, command.scenario_id)
    records = records_of(ports)
    found: list[MetricDeclarationSummary] = []
    for artifact_id, _ in current_records(
        records, scope, command.scenario_id, METRIC_DECLARATION_KIND, MetricDeclaration
    ):
        declared = records.get(scope, artifact_id, 1, MetricDeclaration)
        if declared is None or command.mission_id not in (None, declared.mission_id):
            continue
        found.append(
            MetricDeclarationSummary(
                mission_id=declared.mission_id,
                declaration_ref=declared.artifact_ref(),
                declaration_digest=declared.canonical_digest,
                rules=declared.rules,
                declared_at=declared.created_at,
                declared_by=declared.created_by,
                confirmed=records.current_version_number(scope, artifact_id) > 1,
            )
        )
    found.sort(key=lambda item: (item.declared_at, item.mission_id), reverse=True)
    page, last = _page(found, [item.mission_id for item in found], command.after_id, command.limit)
    view = MetricDeclarationListView(scenario_id=command.scenario_id, declarations=page, next_after_id=last)
    return view_result("sfx.list_metric_declarations", "sfx.metric_declaration_list_view.v1", view)


def _list_comparisons(ports: SfxPorts, command: ListComparisonsCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    current_problem(ports, scope, command.scenario_id)
    records = records_of(ports)
    service = CandidateComparisonService(records)
    reports = current_records(
        records, scope, command.scenario_id, CANDIDATE_COMPARISON_REPORT_KIND, CandidateComparisonReport
    )
    found = [
        ComparisonSummary(
            mission_id=report.mission_id,
            comparison_id=report.comparison_id,
            compared_at=report.created_at,
            compared_by=report.created_by,
            decision=report.decision,
            champion_before=report.champion_before,
            champion_after=report.champion_after,
            declaration_ref=report.declaration_ref,
            report_ref=report.artifact_ref(),
        )
        for _, report in reports
        if command.mission_id in (None, report.mission_id)
        # The report is stored first; a comparison that was never completed is not listed.
        and service.comparison(scope, command.scenario_id, report.mission_id, report.comparison_id) is not None
    ]
    found.sort(key=lambda item: (item.compared_at, item.mission_id, item.comparison_id), reverse=True)
    # A comparison id is unique within its mission only, so the cursor names both.
    ids = [f"{item.mission_id}/{item.comparison_id}" for item in found]
    page, last = _page(found, ids, command.after_id, command.limit)
    view = ComparisonListView(scenario_id=command.scenario_id, comparisons=page, next_after_id=last)
    return view_result("sfx.list_comparisons", "sfx.comparison_list_view.v1", view)


def _read_comparison(ports: SfxPorts, command: ReadComparisonCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    stored = CandidateComparisonService(records_of(ports)).comparison(
        scope, command.scenario_id, command.mission_id, command.comparison_id
    )
    if stored is None:
        raise SfxError("sfx.persistence.not_found", "no such comparison in the caller scope")
    view = ComparisonView(scenario_id=command.scenario_id, comparison=stored.comparison, report=stored.report)
    return view_result("sfx.read_comparison", "sfx.comparison_view.v1", view)


def _read_evidence(ports: SfxPorts, command: ReadEvidenceCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    if not command.evidence_ref.startswith(_RUN_REF_PREFIX):
        raise SfxError(
            "sfx.persistence.not_found",
            "SFX stores run records only; other evidence is held by the platform runtime event store",
            pointer="/evidence_ref",
        )
    parts = command.evidence_ref.removeprefix(_RUN_REF_PREFIX).split(":", 2)
    record = None
    if len(parts) == 3 and parts[0] == command.scenario_id and parts[1] and ":" not in parts[1]:
        artifact_id = sfx_artifact_id(command.scenario_id, SANDBOX_RUN_KIND, parts[1])
        record = records_of(ports).get(scope, artifact_id, 1, SandboxRunRecord)
    if record is None or run_record_ref(record) != command.evidence_ref:
        raise SfxError("sfx.persistence.not_found", "no such evidence in the caller scope")
    content = record.model_dump(mode="json")
    text = canonical_json_bytes(content).decode("utf-8")
    outputs_omitted = len(text) > MAX_EVIDENCE_CHARS
    if outputs_omitted:
        for observation in content["run"]["observations"]:
            observation["output_json"] = None
        text = canonical_json_bytes(content).decode("utf-8")
    if len(text) > MAX_EVIDENCE_CHARS:
        raise SfxError("sfx.validation.failed", "the evidence is too large to be read here")
    view = EvidenceView(
        scenario_id=command.scenario_id,
        evidence_ref=command.evidence_ref,
        content_digest=record.canonical_digest,
        media_type="application/json",
        text_untrusted=text,
        outputs_omitted=outputs_omitted,
    )
    return view_result("sfx.read_evidence", "sfx.evidence_view.v1", view)


def _read_rule_checks(ports: SfxPorts, command: ReadRuleChecksCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    records = records_of(ports)
    record = next(
        (item for item in recorded_runs(records, scope, command.scenario_id) if item.run.run_id == command.run_id),
        None,
    )
    if record is None:
        raise SfxError("sfx.persistence.not_found", "no sandbox run of this id in the caller scope")
    history = records.history(scope, sfx_artifact_id(command.scenario_id, BLUEPRINT_KIND), ScenarioBlueprint)
    blueprint = next((item for item in history if item.canonical_digest == record.run.blueprint_digest), None)
    if blueprint is None:
        raise SfxError("sfx.persistence.not_found", "the blueprint of this run is not stored")
    specification = stored_record(
        records, scope, command.scenario_id, blueprint.specification_ref, BusinessScenarioSpecification
    )
    plan = stored_record(records, scope, command.scenario_id, record.run.test_plan_ref, ScenarioTestPlan)
    observed = {item.case_id: item.status for item in record.run.observations}
    judged = {
        case.test_id: case.result
        for report in evaluation_reports(records, scope, command.scenario_id)
        if report.run_id == command.run_id
        for case in report.cases
    }
    rules: list[RunRuleCheck] = []
    for check in rule_checks(specification, blueprint, plan):
        ran = any(observed.get(test_id, "NOT_RUN") != "NOT_RUN" for test_id in check.test_ids)
        rules.append(
            RunRuleCheck(
                rule=check,
                results=tuple(
                    RuleTestResult(test_id=item, observed_status=observed.get(item), result=judged.get(item))
                    for item in check.test_ids
                ),
                run_note=None if ran else NOT_CHECKED,
            )
        )
    view = RuleCheckListView(
        scenario_id=command.scenario_id,
        run_id=command.run_id,
        blueprint_ref=blueprint.artifact_ref(),
        rules=tuple(rules),
    )
    return view_result("sfx.read_rule_checks", "sfx.rule_check_list_view.v1", view)


def _specification_entries(specification: BusinessScenarioSpecification) -> dict[tuple[str, str], str]:
    def text(value: object) -> str:
        return canonical_json_bytes(value).decode("utf-8")

    document = specification.model_dump(mode="json")
    entries = {
        ("specification", name): text(document[name])
        for name in ("title", "objective", "authority_level_requested", "non_functional")
    }
    for name, prefix, key in (
        ("actors", "actor", "actor_id"),
        ("inputs", "input", "input_id"),
        ("outputs", "output", "output_id"),
        ("integrations_required", "integration", "integration_id"),
        ("business_rules", "rule", "rule_id"),
        ("decision_points", "decision", "decision_id"),
        ("acceptance_criteria", "criterion", "criterion_id"),
    ):
        for item in document[name]:
            entries[("specification", f"{prefix}:{item[key]}")] = text(item)
    return entries


def _references(
    records: SfxArtifactStore, scope: SfxScope, blueprints: Sequence[ScenarioBlueprint], key: str
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    prefix, _, requirement_id = key.partition(":")
    if prefix not in ("rule", "decision", "criterion"):
        return (), ()
    tests: set[str] = set()
    bindings: set[str] = set()
    for blueprint in blueprints:
        bindings.update(
            item.binding_id for item in blueprint.capability_bindings if item.requirement_id == requirement_id
        )
        plan = test_plan_of(records, scope, blueprint)
        if plan is not None:
            tests.update(linked_test_ids(plan.test_cases, requirement_id))
    return tuple(sorted(tests)), tuple(sorted(bindings))


def _compare_versions(ports: SfxPorts, command: CompareVersionsCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    records = records_of(ports)
    kind = require_scenario_artifact(command.scenario_id, command.artifact_id)
    if kind not in (SPECIFICATION_KIND, BLUEPRINT_KIND):
        raise SfxError(
            "sfx.validation.failed", "only specifications and blueprints are compared", pointer="/artifact_id"
        )
    history = records.history(scope, sfx_artifact_id(command.scenario_id, BLUEPRINT_KIND), ScenarioBlueprint)
    record_type = ScenarioBlueprint if kind == BLUEPRINT_KIND else BusinessScenarioSpecification
    pair = []
    for version in (command.from_version, command.to_version):
        record = records.get(scope, command.artifact_id, version, record_type)
        if record is None:
            raise SfxError("sfx.persistence.not_found", "the version does not exist in the caller scope")
        pair.append(record)
    before, after = pair
    found: list[tuple[str, str, str | None, str | None]] = []
    blueprints: list[ScenarioBlueprint] = []
    if isinstance(before, BusinessScenarioSpecification) and isinstance(after, BusinessScenarioSpecification):
        old, new = _specification_entries(before), _specification_entries(after)
        found = [
            (section, key, old.get((section, key)), new.get((section, key)))
            for section, key in sorted(old.keys() | new.keys())
            if old.get((section, key)) != new.get((section, key))
        ]
        for specification in pair:
            composed = [item for item in history if item.specification_ref == specification.artifact_ref()]
            blueprints.extend(composed[-1:])
    elif isinstance(before, ScenarioBlueprint) and isinstance(after, ScenarioBlueprint):

        def state(blueprint: ScenarioBlueprint) -> BlueprintState:
            return BlueprintState(
                specification=stored_record(
                    records, scope, command.scenario_id, blueprint.specification_ref, BusinessScenarioSpecification
                ),
                report=stored_record(
                    records, scope, command.scenario_id, blueprint.resolution_report_ref, CapabilityResolutionReport
                ),
                blueprint=blueprint,
            )

        diff = semantic_diff(state(before), state(after))
        found = [(item.section, item.key, item.before, item.after) for item in diff.changes]
        blueprints = [before, after]
    changes: list[VersionChange] = []
    for section, key, old_text, new_text in found:
        tests, bindings = _references(records, scope, blueprints, key)
        changes.append(
            VersionChange(
                section=section,
                key=key,
                change="ADDED" if old_text is None else "REMOVED" if new_text is None else "CHANGED",
                before=old_text,
                after=new_text,
                test_ids=tests,
                binding_ids=bindings,
            )
        )
    view = VersionComparisonView(
        scenario_id=command.scenario_id,
        from_ref=before.artifact_ref(),
        to_ref=after.artifact_ref(),
        changes=tuple(changes),
    )
    return view_result("sfx.compare_versions", "sfx.version_comparison_view.v1", view)


HISTORY_READ_OPERATIONS: Final[tuple[Operation, ...]] = (
    command_operation("sfx.list_sandbox_runs", "L0", ListScenarioRecordsCommand, _list_runs, writes=False),
    command_operation("sfx.list_missions", "L0", ListScenarioRecordsCommand, _list_missions, writes=False),
    command_operation("sfx.list_candidates", "L0", ListCandidatesCommand, _list_candidates, writes=False),
    command_operation(
        "sfx.list_metric_declarations", "L0", ListMetricDeclarationsCommand, _list_metric_declarations, writes=False
    ),
    command_operation("sfx.list_comparisons", "L0", ListComparisonsCommand, _list_comparisons, writes=False),
    command_operation("sfx.read_comparison", "L0", ReadComparisonCommand, _read_comparison, writes=False),
    command_operation("sfx.read_evidence", "L0", ReadEvidenceCommand, _read_evidence, writes=False),
    command_operation("sfx.read_rule_checks", "L0", ReadRuleChecksCommand, _read_rule_checks, writes=False),
    command_operation("sfx.compare_versions", "L0", CompareVersionsCommand, _compare_versions, writes=False),
)
