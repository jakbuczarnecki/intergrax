# © Artur Czarnecki. All rights reserved.

"""Test-only REF-1 fixtures of the business evaluation; ``FakeRun`` stands in for SFS-W2-06."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agents.scenario_factory import contracts as c
from agents.scenario_factory.canonical import canonical_digest
from agents.scenario_factory.contracts import ArtifactVersionRef
from agents.scenario_factory.evaluation import EvaluationRequest, ScenarioEvaluationService
from agents.scenario_factory.evaluation.ports import BlockedReason, CodeVerdict, ObservationStatus
from agents.scenario_factory.persistence import (
    CandidateIteration,
    MissionRecord,
    MissionStore,
    SfxScope,
)
from agents.scenario_factory.testplan import AcceptanceTruth, CaseInputRef, plan_scenario_tests
from agents.scenario_factory.testplan.models import PlanningRequest
from agents.scenario_factory.tests.persistence.support import Platform
from agents.scenario_factory.tests.ref1_fixtures import DIGEST, HUMAN, NOW, PACKAGE
from agents.scenario_factory.tests.testplan.support import SCOPE as PLANNING_SCOPE
from agents.scenario_factory.tests.testplan.support import input_refs, payload

SCOPE = SfxScope(PLANNING_SCOPE.tenant_id, PLANNING_SCOPE.workspace_id)
OTHER_TENANT = SfxScope("tenant-other", SCOPE.workspace_id)
MISSION_ID = "mission-1"
CANDIDATE_ID = "candidate-1"
GOAL_DIGEST = "sha256:" + "c" * 64


@dataclass(frozen=True)
class FakeObservation:
    case_id: str
    status: ObservationStatus = "COMPLETED"
    output: object | None = None
    evidence_refs: tuple[str, ...] = ("evidence-1",)
    inputs: tuple[CaseInputRef, ...] = ()
    failure_cause: str | None = None


@dataclass(frozen=True)
class FakeRun:
    test_plan_ref: ArtifactVersionRef
    test_plan_digest: str
    observations: tuple[FakeObservation, ...]
    run_id: str = "run-1"
    tenant_id: str = SCOPE.tenant_id
    workspace_id: str = SCOPE.workspace_id
    scenario_id: str = "ref1"
    package_tree_digest: str = DIGEST
    code_verdict: CodeVerdict = "PASSED"
    blocked_reason: BlockedReason | None = None


def engineering_output(tree_digest: str = DIGEST) -> c.EngineeringJobOutput:
    return c.EngineeringJobOutput.model_validate(
        {
            "package": PACKAGE,
            "generated_tree_digest": tree_digest,
            "delivery_manifest_digest": "sha256:" + "d" * 64,
            "evidence_bundle_digest": "sha256:" + "e" * 64,
        }
    )


class AsRecorded:
    """Test double of the run record check: a ``FakeRun`` stands for a recorded run."""

    def require_recorded(self, scope: SfxScope, run: object) -> None:
        return None


@dataclass
class World:
    """Persisted REF-1 mission, candidate and test plan with a run that passes every oracle."""

    service: ScenarioEvaluationService
    plan: c.ScenarioTestPlan
    truth: AcceptanceTruth
    mission: MissionRecord

    def run(self, **overrides: Any) -> FakeRun:
        run = FakeRun(
            test_plan_ref=self.plan.artifact_ref(),
            test_plan_digest=self.plan.canonical_digest,
            observations=tuple(
                FakeObservation(case.test_id, output=case.expected_outcome, inputs=input_refs(case))
                for case in self.plan.test_cases
            ),
        )
        return replace(run, **overrides)

    def with_observation(self, test_id: str, **changes: Any) -> FakeRun:
        run = self.run()
        return replace(
            run,
            observations=tuple(
                replace(item, **changes) if item.case_id == test_id else item for item in run.observations
            ),
        )

    def request(self, **overrides: Any) -> EvaluationRequest:
        request = EvaluationRequest(
            mission_id=MISSION_ID,
            candidate_id=CANDIDATE_ID,
            acceptance_truth=self.truth,
            engineering_output=engineering_output(),
            evaluated_at=NOW,
            evaluated_by=c.PrincipalRef.model_validate(HUMAN),
        )
        return replace(request, **overrides)


def world(tmp_path: Path, backend: str = "in_memory", **oracle: Any) -> World:
    """``oracle`` replaces members of the first criterion's oracle case."""
    records = Platform(backend, tmp_path).open().records
    stated = payload()
    first = stated["acceptance_truth"]["criteria"][0]
    first["oracle"] = {**first["oracle"], **oracle}
    planning = PlanningRequest.model_validate(stated)
    plan = plan_scenario_tests(PLANNING_SCOPE, planning)
    started = datetime(2026, 1, 1, tzinfo=UTC)
    records.open_scenario(SCOPE, work_item_id=plan.work_item_id, principal_id="user-operator", at=started)
    records.append(SCOPE, plan)
    missions = MissionStore(records)
    mission = MissionRecord.sealed(
        tenant_id=SCOPE.tenant_id,
        workspace_id=SCOPE.workspace_id,
        scenario_id=plan.scenario_id,
        mission_id=MISSION_ID,
        lifecycle_phase="GOAL_LOCKED",
        execution_mode="ASSISTED",
        goal_digest=GOAL_DIGEST,
        acceptance_suite_digest=canonical_digest(planning.acceptance_truth),
        created_at=NOW,
        created_by="user-operator",
    )
    missions.append_mission(SCOPE, mission, work_item_id=plan.work_item_id, expected_version=0)
    missions.append_iteration(
        SCOPE,
        CandidateIteration.sealed(
            mission_id=MISSION_ID,
            candidate_id=CANDIDATE_ID,
            candidate_revision=1,
            phase="PLAN",
            goal_digest=GOAL_DIGEST,
        ),
        scenario_id=plan.scenario_id,
        work_item_id=plan.work_item_id,
        principal_id="user-operator",
        at=datetime.fromisoformat(NOW),
    )
    return World(ScenarioEvaluationService(records, AsRecorded()), plan, planning.acceptance_truth, mission)
