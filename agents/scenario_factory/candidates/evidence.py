# © Artur Czarnecki. All rights reserved.

"""Read the recorded candidates and evaluations of one mission; nothing is written or judged."""

from __future__ import annotations

from dataclasses import dataclass

from agents.scenario_factory.evaluation import (
    ScenarioEvaluationReport,
    ScenarioEvaluationVerdict,
    evaluation_artifact_id,
)
from agents.scenario_factory.evaluation.service import REPORT_KIND, VERDICT_KIND
from agents.scenario_factory.persistence import (
    CandidateIteration,
    IterationView,
    MissionRecord,
    MissionStore,
    MissionViews,
    SfxArtifactStore,
    SfxNotFound,
    SfxScope,
)
from agents.scenario_factory.persistence.scope import require_scenario_artifact

from .errors import CandidateInputError, CandidateMismatchError


@dataclass(frozen=True, slots=True)
class CandidateEvidence:
    """One candidate as recorded; ``evaluated`` is its latest revision with a verdict."""

    view: IterationView
    evaluated: CandidateIteration | None
    verdict: ScenarioEvaluationVerdict | None
    report: ScenarioEvaluationReport | None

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
        candidates.append(CandidateEvidence(view=view, evaluated=evaluated, verdict=verdict, report=report))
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
