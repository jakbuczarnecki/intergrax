# © Artur Czarnecki. All rights reserved.

"""Evaluate a run against persisted mission and plan, and persist the verdict append-only."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from agents.scenario_factory.canonical import canonical_digest
from agents.scenario_factory.contracts import EngineeringJobOutput, PrincipalRef, ScenarioTestPlan
from agents.scenario_factory.execution.recorded import RecordedSandboxRuns, RunRecordCheck
from agents.scenario_factory.persistence import (
    MissionStore,
    SfxArtifactStore,
    SfxConflict,
    SfxNotFound,
    SfxScope,
    sfx_artifact_id,
)
from agents.scenario_factory.persistence.scope import EVALUATION_REPORT_KIND, EVALUATION_VERDICT_KIND
from agents.scenario_factory.testplan import AcceptanceTruth

from .contracts import ScenarioEvaluationReport, ScenarioEvaluationVerdict
from .evaluator import EvaluationInputs, evaluate_run
from .ports import RunUnderEvaluation

VERDICT_KIND = EVALUATION_VERDICT_KIND
REPORT_KIND = EVALUATION_REPORT_KIND
_REPLAY_FIELDS = {"created_at", "created_by", "canonical_digest"}


def evaluation_artifact_id(scenario_id: str, kind: str, mission_id: str, candidate_id: str, run_id: str) -> str:
    """One artifact per run; the ids are hashed because they may contain ':'."""
    key = canonical_digest([mission_id, candidate_id, run_id]).removeprefix("sha256:")
    return sfx_artifact_id(scenario_id, kind, key)


@dataclass(frozen=True, slots=True)
class EvaluationRequest:
    """There is no member for expected values other than the digest-bound truth."""

    mission_id: str
    candidate_id: str
    acceptance_truth: AcceptanceTruth
    engineering_output: EngineeringJobOutput
    evaluated_at: str
    evaluated_by: PrincipalRef


@dataclass(frozen=True, slots=True)
class PersistedEvaluation:
    verdict: ScenarioEvaluationVerdict
    report: ScenarioEvaluationReport
    verdict_ref: str


class ScenarioEvaluationService:
    def __init__(self, records: SfxArtifactStore, runs: RunRecordCheck | None = None) -> None:
        self._records = records
        self._runs = runs or RecordedSandboxRuns(records)
        self._missions = MissionStore(records)

    def evaluate(self, scope: SfxScope, request: EvaluationRequest, run: RunUnderEvaluation) -> PersistedEvaluation:
        """Judge ``run`` once; a second, different result for the same run is a conflict."""
        scope.require(tenant_id=run.tenant_id, workspace_id=run.workspace_id)
        self._runs.require_recorded(scope, run)
        mission = self._missions.mission(scope, run.scenario_id, request.mission_id)
        if mission is None:
            raise SfxNotFound("mission does not exist in the caller scope")
        if not self._missions.candidate_history(scope, run.scenario_id, request.mission_id, request.candidate_id):
            raise SfxNotFound("candidate does not exist in the caller scope")
        ref = run.test_plan_ref
        self._records.require_reference(scope, run.scenario_id, ref)
        plan = self._records.get(scope, ref.artifact_id, ref.version, ScenarioTestPlan)
        if plan is None:
            raise SfxNotFound("test plan does not exist in the caller scope")

        ids = (run.scenario_id, request.mission_id, request.candidate_id, run.run_id)
        verdict_id = evaluation_artifact_id(ids[0], VERDICT_KIND, *ids[1:])
        report_id = evaluation_artifact_id(ids[0], REPORT_KIND, *ids[1:])
        verdict, report = evaluate_run(
            scope,
            EvaluationInputs(
                mission=mission,
                plan=plan,
                acceptance_truth=request.acceptance_truth,
                candidate_id=request.candidate_id,
                engineering_output=request.engineering_output,
                report_artifact_id=report_id,
                evaluated_at=request.evaluated_at,
                evaluated_by=request.evaluated_by,
            ),
            run,
        )
        # Report first: a verdict never exists without its traceability.
        stored = self._records.current(scope, report_id, ScenarioEvaluationReport)
        if stored is None:
            self._records.append_envelope(scope, report)
        elif stored.model_dump(exclude=_REPLAY_FIELDS) != report.model_dump(exclude=_REPLAY_FIELDS):
            raise SfxConflict("this run already has a different evaluation")
        else:
            report = stored
        if self._records.current(scope, verdict_id, ScenarioEvaluationVerdict) is None:
            self._records.publish(
                scope,
                verdict,
                work_item_id=report.work_item_id,
                artifact_id=verdict_id,
                version=1,
                at=datetime.fromisoformat(report.created_at),
                principal_id=report.created_by.principal_id,
            )
        return PersistedEvaluation(verdict=verdict, report=report, verdict_ref=verdict_id)

    def verdict(
        self,
        scope: SfxScope,
        scenario_id: str,
        mission_id: str,
        candidate_id: str,
        run_id: str,
    ) -> ScenarioEvaluationVerdict | None:
        artifact_id = evaluation_artifact_id(scenario_id, VERDICT_KIND, mission_id, candidate_id, run_id)
        return self._records.current(scope, artifact_id, ScenarioEvaluationVerdict)
