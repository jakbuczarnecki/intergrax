# © Artur Czarnecki. All rights reserved.

"""Test-only REF-1 fixtures of the candidate comparison, over the evaluation fixtures."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from agents.scenario_factory import contracts as c
from agents.scenario_factory.candidates import (
    CandidateComparisonService,
    CandidatePlanner,
    ComparisonOutcome,
    ComparisonRequest,
    MetricDeclaration,
    MetricRule,
)
from agents.scenario_factory.persistence import CandidateIteration, MissionRecord, MissionStore
from agents.scenario_factory.safety import GateResult, GateStatus, SafetyGate, SafetyReport
from agents.scenario_factory.tests.evaluation import support as evaluation
from agents.scenario_factory.tests.ref1_fixtures import DIGEST, HUMAN

SCOPE = evaluation.SCOPE
OTHER_TENANT = evaluation.OTHER_TENANT
MISSION_ID = evaluation.MISSION_ID
SCENARIO = "ref1"
DECLARED_AT = "2026-01-15T10:00:00.000000Z"
EVALUATED_AT = "2026-01-15T11:00:00.000000Z"
COMPARED_AT = "2026-01-15T12:00:00.000000Z"
PRINCIPAL = c.PrincipalRef.model_validate(HUMAN)
RULES = (
    MetricRule(metric="acceptance_pass_rate_bp", direction="HIGHER_IS_BETTER", threshold=10000),
    MetricRule(metric="cost_total_minor", direction="LOWER_IS_BETTER", threshold=500),
    MetricRule(metric="runtime_ms_p50", direction="LOWER_IS_BETTER", threshold=2000),
)


def safety(*failed: SafetyGate, tree_digest: str = DIGEST) -> SafetyReport:
    """A gate report as the safety service would return it."""
    return SafetyReport(
        tree_digest=tree_digest,
        results=tuple(
            GateResult(
                gate=gate,
                status=GateStatus.FAILED if gate in failed else GateStatus.PASSED,
                tree_digest=tree_digest,
                findings=(),
                notes=(),
            )
            for gate in SafetyGate
        ),
    )


@dataclass
class Candidates:
    world: evaluation.World
    missions: MissionStore
    service: CandidateComparisonService
    planner: CandidatePlanner
    declaration: MetricDeclaration | None = None

    @property
    def work_item_id(self) -> str:
        return self.world.plan.work_item_id

    def declare(self, rules: tuple[MetricRule, ...] = RULES) -> MetricDeclaration:
        self.declaration = self.service.declare_metrics(
            SCOPE,
            SCENARIO,
            MISSION_ID,
            work_item_id=self.work_item_id,
            rules=rules,
            declared_at=DECLARED_AT,
            declared_by=PRINCIPAL,
        )
        return self.declaration

    def add(self, candidate_id: str, revision: int, **fields: Any) -> None:
        self.missions.append_iteration(
            SCOPE,
            CandidateIteration.sealed(
                mission_id=MISSION_ID,
                candidate_id=candidate_id,
                candidate_revision=revision,
                goal_digest=evaluation.GOAL_DIGEST,
                **fields,
            ),
            scenario_id=SCENARIO,
            work_item_id=self.work_item_id,
            principal_id="user-operator",
            at=datetime.fromisoformat(EVALUATED_AT),
        )

    def evaluate(
        self,
        candidate_id: str,
        *,
        failing: tuple[str, ...] = (),
        counters: dict[str, Any] | None = None,
    ) -> None:
        """Record one evaluated run; ``failing`` test ids return a wrong outcome."""
        if not self.missions.candidate_history(SCOPE, SCENARIO, MISSION_ID, candidate_id):
            self.add(candidate_id, 1, phase="PLAN")
        run = self.world.run(run_id=f"run-{candidate_id}")
        run = replace(
            run,
            observations=tuple(
                replace(item, output="WRONG") if item.case_id in failing else item for item in run.observations
            ),
        )
        result = self.world.service.evaluate(
            SCOPE, self.world.request(candidate_id=candidate_id, evaluated_at=EVALUATED_AT), run
        )
        revision = len(self.missions.candidate_history(SCOPE, SCENARIO, MISSION_ID, candidate_id)) + 1
        self.add(
            candidate_id,
            revision,
            phase="EVALUATED",
            engineering_job_id=f"job-{candidate_id}",
            handoff_request_ref=f"handoff-{candidate_id}",
            verdict_ref=result.verdict_ref,
            cost_counters=counters,
        )

    def request(self, comparison_id: str, gates: dict[str, SafetyReport], **overrides: Any) -> ComparisonRequest:
        assert self.declaration is not None
        request = ComparisonRequest(
            scenario_id=SCENARIO,
            mission_id=MISSION_ID,
            work_item_id=self.work_item_id,
            comparison_id=comparison_id,
            declaration_digest=self.declaration.canonical_digest,
            safety=gates,
            compared_at=COMPARED_AT,
            compared_by=PRINCIPAL,
        )
        return replace(request, **overrides)

    def compare(self, comparison_id: str, gates: dict[str, SafetyReport]) -> ComparisonOutcome:
        return self.service.compare(SCOPE, self.request(comparison_id, gates))

    def mission(self) -> MissionRecord:
        record = self.missions.mission(SCOPE, SCENARIO, MISSION_ID)
        assert record is not None
        return record


def candidates(tmp_path: Path, backend: str = "in_memory") -> Candidates:
    world = evaluation.world(tmp_path, backend)
    # The evaluation world keeps its store private; the fixtures share it on purpose.
    records = world.service._records  # pyright: ignore[reportPrivateUsage]
    return Candidates(world, MissionStore(records), CandidateComparisonService(records), CandidatePlanner(records))


def counters(cost: int, runtime: int) -> dict[str, Any]:
    return {"cost_total_minor": cost, "runtime_ms_p50": runtime}
