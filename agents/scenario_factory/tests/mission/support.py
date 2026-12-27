# © Artur Czarnecki. All rights reserved.

"""REF-1 mission fixtures over the real SFX owners (tests only).

``FakeEngineering``, ``FakeGates``, ``FakeRunner`` and ``AcceptedDelegation`` are test
doubles of the effect owners and of the unsigned external records; none of them is shipped.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from agents.scenario_factory import contracts as c
from agents.scenario_factory.autonomy import (
    AutonomyActivation,
    AutonomyEnvelope,
    AutonomyGrantService,
    GrantRequest,
    UseRequest,
)
from agents.scenario_factory.candidates import CandidateComparisonService, MetricRule
from agents.scenario_factory.canonical import canonical_digest, canonical_json_bytes
from agents.scenario_factory.execution import SandboxRunRecorder
from agents.scenario_factory.execution.models import CaseObservation, SandboxRunResult
from agents.scenario_factory.mission import (
    CandidateWork,
    EngineeringOutcome,
    MissionAddress,
    MissionControlService,
    MissionDriver,
    MissionOrder,
    RunMeasurement,
    StepResult,
)
from agents.scenario_factory.persistence import (
    MissionRecord,
    MissionStore,
    SfxScope,
    sfx_artifact_id,
)
from agents.scenario_factory.safety import (
    GateResult,
    GateStatus,
    RecordedSafetyGates,
    SafetyGate,
    SafetyReport,
)
from agents.scenario_factory.testplan import plan_scenario_tests
from agents.scenario_factory.testplan.models import PlanningRequest
from agents.scenario_factory.tests.blueprint.support import (
    APPROVER,
    TENANT,
    WORK_ITEM,
    WORKSPACE,
    Harness,
    composed,
    evidence,
    principal,
    proposal,
)
from agents.scenario_factory.tests.persistence.support import Platform
from agents.scenario_factory.tests.ref1_fixtures import PACKAGE
from agents.scenario_factory.tests.testplan.support import SCOPE as PLANNING_SCOPE
from agents.scenario_factory.tests.testplan.support import payload

SCOPE = SfxScope(TENANT, WORKSPACE)
OTHER_TENANT = SfxScope("tenant-other", WORKSPACE)
SCENARIO = "ref1"
MISSION = "mission-1"
GOAL = "sha256:" + "a" * 64
ASSET = "asset:ref1/blueprint"
OPENED = datetime(2026, 1, 1, tzinfo=UTC)
START = datetime(2026, 1, 20, tzinfo=UTC)
AUTHOR = c.PrincipalRef(principal_id="user-author", actor_kind="HUMAN")
AGENT = c.PrincipalRef(principal_id="agent-sfx", actor_kind="AGENT")
ADDRESS = MissionAddress(SCENARIO, MISSION, WORK_ITEM)
JOB_COST = 10
RUN_COST = 5
RULES = (MetricRule(metric="acceptance_pass_rate_bp", direction="HIGHER_IS_BETTER", threshold=0),)


class Crash(BaseException):
    """A killed process: no handler of the driver sees it."""


class Clock:
    def __init__(self) -> None:
        #: Later than the mission and the metric declaration.
        self.now = START + timedelta(minutes=1)

    def __call__(self) -> datetime:
        return self.now


class AcceptedDelegation:
    """Stands for signed OD-SEF-R2 and OD-SFX-R2-01 and a SEF-X record; they do not exist."""

    def missing(self, scope: SfxScope, delegation_grant_ref: str | None) -> tuple[str, ...]:
        return ()


def tree_of(candidate_id: str) -> str:
    return canonical_digest(["tree", candidate_id])


class FakeEngineering:
    """One job per candidate; reserves the job use inside the send, as SFS-W3-03 does."""

    currency = "PLN"

    def __init__(self, world: World) -> None:
        self.world = world
        self.submitted: list[str] = []
        self.state = "SUCCEEDED"
        self.cost: int | None = JOB_COST
        self.bound: int | None = JOB_COST
        self.reserve = True
        self.during: list[Any] = []

    def cost_bound(self, scope: SfxScope, work: CandidateWork) -> int | None:
        return self.bound

    def advance(self, scope: SfxScope, work: CandidateWork) -> EngineeringOutcome:
        if work.candidate_id not in self.submitted:
            if self.reserve:
                self.world.grants.authorize(
                    scope,
                    UseRequest(
                        scenario_id=work.order.scenario_id,
                        mission_id=work.order.mission_id,
                        use_id="job-" + work.candidate_id,
                        iteration_id=work.candidate_id,
                        candidate_id=work.candidate_id,
                        effect_class="SEF_JOB_SANDBOX",
                        asset_refs=work.order.asset_refs,
                        goal_digest=GOAL,
                        blueprint_digest=work.order.blueprint_ref.canonical_digest,
                        currency=self.currency,
                        estimated_cost=self.bound,
                    ),
                    actor=work.order.actor,
                )
            self.submitted.append(work.candidate_id)
        self.world.run_hooks(self.during)
        return self._outcome(work)

    def outcome(self, scope: SfxScope, work: CandidateWork) -> EngineeringOutcome | None:
        return self._outcome(work) if work.candidate_id in self.submitted else None

    def _outcome(self, work: CandidateWork) -> EngineeringOutcome:
        output = None
        if self.state == "SUCCEEDED":
            output = c.EngineeringJobOutput.model_validate(
                {
                    "package": PACKAGE,
                    "generated_tree_digest": tree_of(work.candidate_id),
                    "delivery_manifest_digest": "sha256:" + "d" * 64,
                    "evidence_bundle_digest": "sha256:" + "e" * 64,
                }
            )
        return EngineeringOutcome(
            state=self.state,  # type: ignore[arg-type]
            job_id="job-" + work.candidate_id,
            handoff_request_ref=work.order.blueprint_ref,
            output=output,
            cost_minor=None if self.state == "PENDING" else self.cost,
        )


class FakeGates:
    """Records a report with the real recorder."""

    def __init__(self, world: World) -> None:
        self.world = world
        self.failed: tuple[SafetyGate, ...] = ()

    def record(self, scope: SfxScope, work: CandidateWork, output: c.EngineeringJobOutput) -> None:
        tree = output.generated_tree_digest
        report = SafetyReport(
            tree_digest=tree,
            results=tuple(
                GateResult(
                    gate=gate,
                    status=GateStatus.FAILED if gate in self.failed else GateStatus.PASSED,
                    tree_digest=tree,
                    findings=(),
                    notes=(),
                )
                for gate in SafetyGate
            ),
        )
        self.world.safety.record(
            scope,
            report,
            package_tree_digest=tree,
            scenario_id=work.order.scenario_id,
            work_item_id=work.order.work_item_id,
            created_by=work.order.actor,
            created_at=self.world.clock().strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        )


class Source:
    """Test double of the trusted measurement SHA source."""

    def measurement_sha(self) -> str:
        return "a" * 40


class FakeRunner:
    """Answers every oracle; ``failing`` test ids answer wrongly."""

    currency = "PLN"

    def __init__(self, world: World) -> None:
        self.world = world
        self.runs: list[str] = []
        self.failing: set[str] = set()
        self.cost: int | None = RUN_COST
        self.bound: int | None = RUN_COST
        self.blocked_reason: str | None = None
        self.error: BaseException | None = None
        self.during: list[Any] = []

    def cost_bound(self, scope: SfxScope, work: CandidateWork) -> int | None:
        return self.bound

    def run(self, scope: SfxScope, work: CandidateWork, output: c.EngineeringJobOutput) -> RunMeasurement:
        self.runs.append(work.candidate_id)
        self.world.run_hooks(self.during)
        if self.error is not None:
            raise self.error
        plan = self.world.plan
        observations = tuple(
            CaseObservation(
                case_id=case.test_id,
                status="COMPLETED",
                output_json=canonical_json_bytes(
                    "WRONG" if case.test_id in self.failing else case.expected_outcome
                ).decode("utf-8"),
                evidence_refs=("evidence-1",),
            )
            for case in sorted(plan.test_cases, key=lambda item: item.test_id)
        )
        result = SandboxRunResult.sealed(
            run_id="run-" + work.candidate_id,
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            scenario_id=work.order.scenario_id,
            blueprint_digest=work.order.blueprint_ref.canonical_digest,
            test_plan_ref=plan.artifact_ref(),
            test_plan_digest=plan.canonical_digest,
            package_tree_digest=output.generated_tree_digest,
            sandbox_profile_digest="sha256:" + "f" * 64,
            result_label=None,
            code_verdict="BLOCKED" if self.blocked_reason else "PASSED",
            blocked_reason=self.blocked_reason,
            observations=observations,
            evidence_refs=("evidence-1",),
        )
        # The real runner records every run; the evaluation accepts only a recorded one.
        recorder = SandboxRunRecorder(
            records=self.world.records, clock=self.world.clock, source=Source(), recorded_by=work.order.actor
        )
        work_item_id = work.order.work_item_id
        start = recorder.start(scope, scenario_id=result.scenario_id, run_id=result.run_id, work_item_id=work_item_id)
        recorder.record(scope, start, result, work_item_id=work_item_id)
        return RunMeasurement(result=result, runtime_ms_p50=100, cost_minor=self.cost)


class World:
    """One approved blueprint, test plan, metric declaration and autonomous mission."""

    def __init__(
        self,
        kind: str,
        root: Path,
        *,
        enabled: bool = True,
        execution_mode: str = "BOUNDED_AUTONOMOUS",
        grant: bool = True,
        **envelope: Any,
    ) -> None:
        self.clock = Clock()
        self.platform = Platform(kind, root)
        self.records = self.platform.open().records
        self.records.open_scenario(SCOPE, work_item_id=WORK_ITEM, principal_id=AUTHOR.principal_id, at=OPENED)
        planning = PlanningRequest.model_validate(payload())
        self.truth = planning.acceptance_truth
        self.plan = plan_scenario_tests(PLANNING_SCOPE, planning)
        self.records.append(SCOPE, self.plan)

        fields = dict(composed().blueprint)
        del fields["canonical_digest"]
        fields.update(artifact_id=sfx_artifact_id(SCENARIO, "blueprint"), scenario_id=SCENARIO, version=1)
        self.blueprint = c.ScenarioBlueprint.sealed(**fields)
        self.records.append(SCOPE, self.blueprint)

        self.missions = MissionStore(self.records)
        self.missions.append_mission(
            SCOPE,
            MissionRecord.sealed(
                tenant_id=TENANT,
                workspace_id=WORKSPACE,
                scenario_id=SCENARIO,
                mission_id=MISSION,
                lifecycle_phase="ENVELOPE_APPROVED",
                execution_mode=execution_mode,
                goal_digest=GOAL,
                acceptance_suite_digest=canonical_digest(self.truth),
                created_at=START,
                created_by=AUTHOR.principal_id,
            ),
            work_item_id=WORK_ITEM,
            expected_version=0,
        )
        self.declaration = CandidateComparisonService(self.records).declare_metrics(
            SCOPE,
            SCENARIO,
            MISSION,
            work_item_id=WORK_ITEM,
            rules=RULES,
            declared_at="2026-01-20T00:00:00.000000Z",
            declared_by=AUTHOR,
        )
        harness = Harness()
        approval = harness.service.approve(
            approval_kind="BLUEPRINT_APPROVAL",
            artifact=self.blueprint,
            reviewed_digest=self.blueprint.canonical_digest,
            version_ref=harness.publish(self.blueprint),
            decision_proposal=proposal(),
            approver=evidence(),
            principal=principal(),
            contributors=(AUTHOR,),
        )
        self.grants = AutonomyGrantService(
            records=self.records,
            missions=self.missions,
            approvals=harness.service,
            activation=AutonomyActivation(bounded_autonomous_enabled=enabled),
            clock=self.clock,
        )
        if grant:
            values: dict[str, Any] = {
                "tenant_id": TENANT,
                "mission_id": MISSION,
                "goal_digest": GOAL,
                "blueprint_digest_pin": self.blueprint.canonical_digest,
                "approval_ref": approval.binding_id,
                "max_iterations": 3,
                "max_parallel_candidates": 1,
                "cost_budget": {"currency": "PLN", "max_amount": 100},
                "mission_deadline": START + timedelta(hours=8),
                "allowed_asset_refs": [ASSET],
                "allowed_effect_classes": ["CW_WRITE", "SANDBOX_RUN", "SEF_JOB_SANDBOX"],
                "deny_egress": True,
                "stop_on_stagnation_rounds": 2,
            }
            values.update(envelope)
            self.grants.record(
                SCOPE,
                GrantRequest.sealed(
                    tenant_id=TENANT,
                    scenario_id=SCENARIO,
                    envelope=AutonomyEnvelope.sealed(**values),
                    approval=approval,
                    blueprint_ref=self.blueprint.artifact_ref(),
                    proposed_by=AGENT,
                    expires_at=START + timedelta(hours=4),
                ),
                approver=evidence(),
                principal=principal(),
                contributors=(AUTHOR,),
            )
        self.safety = RecordedSafetyGates(self.records)
        self.engineering = FakeEngineering(self)
        self.gates = FakeGates(self)
        self.runner = FakeRunner(self)
        self.order = MissionOrder(
            scenario_id=SCENARIO,
            mission_id=MISSION,
            work_item_id=WORK_ITEM,
            blueprint_ref=self.blueprint.artifact_ref(),
            test_plan_ref=self.plan.artifact_ref(),
            acceptance_truth=self.truth,
            metric_declaration_digest=self.declaration.canonical_digest,
            asset_refs=(ASSET,),
            actor=AGENT,
        )
        self.driver = self.new_driver()
        self.control = MissionControlService(
            records=self.records, grants=self.grants, delegation=AcceptedDelegation(), clock=self.clock
        )

    def new_driver(self, *, accepted: bool = True) -> MissionDriver:
        """A fresh process: everything it knows comes from the stores."""
        return MissionDriver(
            records=self.records,
            grants=self.grants,
            engineering=self.engineering,
            gates=self.gates,
            safety=self.safety,
            runner=self.runner,
            delegation=AcceptedDelegation() if accepted else None,
            clock=self.clock,
        )

    def run_hooks(self, hooks: list[Any]) -> None:
        while hooks:
            hooks.pop(0)()

    def step(self) -> StepResult:
        return self.driver.step(SCOPE, self.order)

    def steps(self, count: int) -> list[StepResult]:
        return [self.step() for _ in range(count)]

    def drive(self, limit: int = 40) -> StepResult:
        for _ in range(limit):
            result = self.step()
            if result.action in ("STOPPED", "IDLE"):
                return result
        raise AssertionError("the mission did not stop")

    def first_test(self) -> str:
        return sorted(case.test_id for case in self.plan.test_cases)[0]

    def mission(self) -> MissionRecord:
        record = self.missions.mission(SCOPE, SCENARIO, MISSION)
        assert record is not None
        return record

    def uses(self) -> list[tuple[str, str, int | None]]:
        grant = self.grants.read(SCOPE, SCENARIO, MISSION)
        return [(use.effect_class, use.state, use.measured_cost) for use in grant.uses]

    def revoke(self) -> None:
        self.control.revoke(SCOPE, ADDRESS, reason="stop", approver=evidence(APPROVER), principal=principal())

    def close(self) -> None:
        self.platform.close()
