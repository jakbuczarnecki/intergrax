# © Artur Czarnecki. All rights reserved.

"""Read the recorded candidates and evaluations of one mission; nothing is written or judged."""

from __future__ import annotations

from dataclasses import dataclass

from intergrax.collaborative_work.content_storage import ArtifactContentStorageError

from agents.scenario_factory.evaluation import (
    REPORT_KIND,
    VERDICT_KIND,
    ScenarioEvaluationReport,
    ScenarioEvaluationVerdict,
    evaluation_artifact_id,
)
from agents.scenario_factory.persistence import (
    CandidateIteration,
    IterationView,
    MissionRecord,
    MissionStore,
    MissionViews,
    SfxArtifactStore,
    SfxNotFound,
    SfxPersistenceError,
    SfxScope,
)
from agents.scenario_factory.persistence.scope import require_scenario_artifact
from agents.scenario_factory.safety import SafetyReportRecord, safety_report_artifact_id

from .errors import CandidateInputError, CandidateMismatchError


@dataclass(frozen=True, slots=True)
class CandidateEvidence:
    """One candidate as recorded; ``evaluated`` is its latest revision with a verdict."""

    view: IterationView
    evaluated: CandidateIteration | None
    verdict: ScenarioEvaluationVerdict | None
    report: ScenarioEvaluationReport | None
    safety: SafetyReportRecord | None
    # Why there is no usable safety record; ``None`` exactly when ``safety`` is set.
    safety_gap: str | None

    @property
    def candidate_id(self) -> str:
        return self.view.candidate_id


@dataclass(frozen=True, slots=True)
class MissionEvidence:
    mission: MissionRecord
    mission_version: int
    candidates: tuple[CandidateEvidence, ...]


def require_locked(mission: MissionRecord) -> tuple[str, str]:
    """Goal and acceptance suite digest of the mission, or a refusal."""
    if mission.goal_digest is None or mission.acceptance_suite_digest is None:
        raise CandidateInputError("sfx.candidates.goal_not_locked", "the mission goal and suite are not locked")
    return mission.goal_digest, mission.acceptance_suite_digest


def evaluation_recorded(records: SfxArtifactStore, scope: SfxScope, scenario_id: str, mission_id: str) -> bool:
    """True when the store holds any evaluation report or verdict of the mission; unreadable raises."""
    for artifact_id in records.scenario_artifact_ids(scope, scenario_id):
        kind = require_scenario_artifact(scenario_id, artifact_id)
        if kind == REPORT_KIND:
            found = records.current(scope, artifact_id, ScenarioEvaluationReport)
        elif kind == VERDICT_KIND:
            found = records.current(scope, artifact_id, ScenarioEvaluationVerdict)
        else:
            continue
        if found is None or found.mission_id == mission_id:
            return True
    return False


def read_mission_evidence(
    records: SfxArtifactStore,
    scope: SfxScope,
    scenario_id: str,
    mission_id: str,
    *,
    work_item_id: str,
) -> MissionEvidence:
    """Every candidate of the mission; a record bound to another goal or suite is refused."""
    views = MissionViews(MissionStore(records))
    mission_view = views.mission(scope, scenario_id, mission_id)
    mission = mission_view.current
    if (mission.scenario_id, mission.mission_id) != (scenario_id, mission_id):
        raise CandidateMismatchError("sfx.candidates.mission_mismatch", "stored mission differs from its artifact")
    goal, suite = require_locked(mission)
    candidates = []
    for view in views.iterations(scope, scenario_id, mission_id, work_item_id=work_item_id):
        for revision in view.revisions:
            if revision.goal_digest != goal:
                raise CandidateMismatchError("sfx.candidates.goal_mismatch", "a candidate has another goal")
            if revision.evaluation_suite_digest not in (None, suite):
                raise CandidateMismatchError("sfx.candidates.suite_mismatch", "a candidate used another suite")
        evaluated = next((item for item in reversed(view.revisions) if item.verdict_ref is not None), None)
        verdict, report = (
            (None, None)
            if evaluated is None
            else _evaluation(records, scope, mission, view.candidate_id, evaluated.verdict_ref or "")
        )
        safety, safety_gap = _safety(records, scope, scenario_id, report)
        candidates.append(
            CandidateEvidence(
                view=view,
                evaluated=evaluated,
                verdict=verdict,
                report=report,
                safety=safety,
                safety_gap=safety_gap,
            )
        )
    return MissionEvidence(mission=mission, mission_version=len(mission_view.history), candidates=tuple(candidates))


def _evaluation(
    records: SfxArtifactStore,
    scope: SfxScope,
    mission: MissionRecord,
    candidate_id: str,
    verdict_ref: str,
) -> tuple[ScenarioEvaluationVerdict | None, ScenarioEvaluationReport | None]:
    """Verdict and report that ``verdict_ref`` names; a missing record is a gap, not a pass."""
    scenario_id, mission_id = mission.scenario_id, mission.mission_id
    require_scenario_artifact(scenario_id, verdict_ref)
    verdict = records.current(scope, verdict_ref, ScenarioEvaluationVerdict)
    if verdict is None:
        return None, None
    ids = (scenario_id, mission_id, candidate_id, verdict.run_id)
    if (verdict.mission_id, verdict.candidate_id) != (mission_id, candidate_id) or verdict_ref != (
        evaluation_artifact_id(ids[0], VERDICT_KIND, *ids[1:])
    ):
        raise CandidateMismatchError("sfx.candidates.verdict_mismatch", "the verdict is not of this candidate")
    report_id = evaluation_artifact_id(ids[0], REPORT_KIND, *ids[1:])
    report = records.current(scope, report_id, ScenarioEvaluationReport)
    if report is None:
        raise SfxNotFound("a verdict has no evaluation report")
    if (report.scenario_id, report.mission_id, report.candidate_id, report.run_id) != ids:
        raise CandidateMismatchError("sfx.candidates.report_mismatch", "the report is not of this candidate")
    if report.verdict_digest != verdict.canonical_digest:
        raise CandidateMismatchError("sfx.candidates.report_mismatch", "the report explains another verdict")
    if report.acceptance_truth_digest != mission.acceptance_suite_digest:
        raise CandidateMismatchError("sfx.candidates.suite_mismatch", "a verdict used another suite")
    return verdict, report


def _safety(
    records: SfxArtifactStore,
    scope: SfxScope,
    scenario_id: str,
    report: ScenarioEvaluationReport | None,
) -> tuple[SafetyReportRecord | None, str | None]:
    """Latest recorded gate report of the package tree that the evaluation is bound to."""
    if report is None:
        return None, "safety_missing"
    tree = report.package_tree_digest
    artifact_id = safety_report_artifact_id(scenario_id, tree)
    try:
        record = records.current(scope, artifact_id, SafetyReportRecord)
    except (SfxPersistenceError, ArtifactContentStorageError, TypeError, ValueError):
        return None, "safety_unreadable"
    if record is None:
        return None, "safety_missing"
    if (record.tenant_id, record.workspace_id, record.scenario_id, record.artifact_id, record.package_tree_digest) != (
        scope.tenant_id,
        scope.workspace_id,
        scenario_id,
        artifact_id,
        tree,
    ):
        return None, "safety_foreign"
    return record, None
