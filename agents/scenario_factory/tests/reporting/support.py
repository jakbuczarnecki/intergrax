# © Artur Czarnecki. All rights reserved.

"""REF-1 recorded run, evaluated by the real evaluation service, over test doubles.

Test doubles: the platform evidence owner (``FakeEvidence``), the approval authority
(``Approvals``) and the sandbox run record, built here instead of by SFS-W2-06. In the run
every case completes; only ``REF1-O-01:wrong_total`` answers ``ACCEPTED`` instead of
``MISMATCH_DETECTED``, so the code passes and the business result fails.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agents.scenario_factory import contracts as c
from agents.scenario_factory.canonical import canonical_digest, canonical_json_bytes
from agents.scenario_factory.engineering.tree_digest import generated_tree_digest
from agents.scenario_factory.evaluation import EvaluationRequest, ScenarioEvaluationService
from agents.scenario_factory.execution import (
    CaseObservation,
    SandboxRunRecorder,
    SandboxRunResult,
)
from agents.scenario_factory.persistence import (
    CandidateIteration,
    MissionRecord,
    MissionStore,
    SfxArtifactStore,
    SfxScope,
)
from agents.scenario_factory.reporting import (
    BusinessRunReport,
    PackageRequest,
    PackageSource,
    RecordedRunFacts,
    ResolvedEvidence,
    RunReportRequest,
    ScenarioRunReporter,
)
from agents.scenario_factory.testplan import parse_planning_request, plan_scenario_tests
from agents.scenario_factory.tests.persistence.support import Platform
from agents.scenario_factory.tests.ref1_fixtures import DIGEST, HUMAN, NOW, PACKAGE, SHA, payloads
from agents.scenario_factory.tests.testplan.support import SCOPE as PLANNING_SCOPE
from agents.scenario_factory.tests.testplan.support import blueprint, input_refs, payload, specification

SCOPE = SfxScope(PLANNING_SCOPE.tenant_id, PLANNING_SCOPE.workspace_id)
OTHER_TENANT = SfxScope("tenant-other", SCOPE.workspace_id)
MISSION_ID = "mission-1"
CANDIDATE_ID = "candidate-1"
RUN_ID = "sfx-run-1"
GOAL_DIGEST = "sha256:" + "c" * 64
WRONG_CASE = "REF1-O-01:wrong_total"
TIMING_REF = "test-evidence:timing"
SHA_REF = "test-evidence:measurement-sha"
TREE = {
    "applications/invoice_matching_scenario/main.py": b"def match() -> str:\n    return 'ACCEPTED'\n",
    "applications/invoice_matching_scenario/README.md": b"# REF-1 sandbox application\n",
}


def case_ref(test_id: str) -> str:
    return "intergrax-run:" + test_id.replace(":", "-")


@dataclass
class FakeEvidence:
    """Holds every reference unless listed in ``missing``; ``tenant_id`` owns them."""

    tenant_id: str = SCOPE.tenant_id
    missing: set[str] = field(default_factory=set)
    facts: RecordedRunFacts | None = None

    def resolve(self, *, tenant_id: str, workspace_id: str, evidence_ref: str) -> ResolvedEvidence | None:
        if evidence_ref in self.missing:
            return None
        return ResolvedEvidence(evidence_ref, self.tenant_id, canonical_digest(evidence_ref))

    def run_facts(self, *, tenant_id: str, workspace_id: str, scenario_id: str, run_id: str) -> RecordedRunFacts | None:
        return self.facts


class Approvals:
    def __init__(self) -> None:
        self.refuse = False

    def require_valid(self, approval: Any, artifact: Any, *, approval_kind: str, contributors: Any) -> None:
        if self.refuse:
            raise ValueError("no valid approval")


def run_facts(**overrides: Any) -> RecordedRunFacts:
    facts = RecordedRunFacts(
        tenant_id=SCOPE.tenant_id,
        run_id=RUN_ID,
        started_at=NOW,
        finished_at="2026-01-15T09:31:00.000000Z",
        timing_evidence_ref=TIMING_REF,
        measurement_sha=SHA,
        measurement_sha_evidence_ref=SHA_REF,
        measurements=c.RunMeasurements(
            latency_p50_ms=None,
            latency_p95_ms=None,
            throughput_per_minute=None,
            tokens_total=None,
            cost_minor_units=None,
            currency=None,
        ),
        measurements_evidence_ref=None,
    )
    return replace(facts, **overrides)


class Source:
    """Test double of the trusted measurement SHA source."""

    def measurement_sha(self) -> str:
        return SHA


@dataclass
class World:
    records: SfxArtifactStore
    evidence: FakeEvidence
    blueprint: c.ScenarioBlueprint
    plan: c.ScenarioTestPlan
    run: SandboxRunResult
    package_root: Path
    approval: c.ScenarioApprovalRef

    def report_request(self, **overrides: Any) -> RunReportRequest:
        request = RunReportRequest(
            mission_id=MISSION_ID,
            candidate_id=CANDIDATE_ID,
            blueprint_ref=self.blueprint.artifact_ref(),
            run=self.run,
            created_at=NOW,
            created_by=c.PrincipalRef.model_validate(HUMAN),
        )
        return replace(request, **overrides)

    def report(self, scope: SfxScope = SCOPE, **overrides: Any) -> BusinessRunReport:
        reporter = ScenarioRunReporter(records=self.records, evidence=self.evidence)
        return reporter.report(scope, self.report_request(**overrides))

    def package_request(self, **overrides: Any) -> PackageRequest:
        request = PackageRequest(
            report=self.report(),
            approval=self.approval,
            contributors=(),
            package_root=self.package_root,
            scenario_origin="REFERENCE",
            sealed_digests=frozenset(),
            sources=(PackageSource("match.json", b'{"invoice":"INV-1"}', "SYNTHETIC"),),
        )
        return replace(request, **overrides)


def world(tmp_path: Path) -> World:
    package_root = tmp_path / "tree"
    for name, content in TREE.items():
        (package_root / name).parent.mkdir(parents=True, exist_ok=True)
        (package_root / name).write_bytes(content)
    tree = generated_tree_digest(package_root)

    records = Platform("in_memory", tmp_path).open().records
    design = blueprint(specification(), artifact_id="sfx:ref1:blueprint")
    fields = payload()
    planning = parse_planning_request({**fields, "blueprint": design})
    plan = plan_scenario_tests(PLANNING_SCOPE, planning)
    at = datetime(2026, 1, 1, tzinfo=UTC)
    records.open_scenario(SCOPE, work_item_id=plan.work_item_id, principal_id="user-operator", at=at)
    records.append(SCOPE, design)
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

    observations = tuple(
        CaseObservation(
            case_id=case.test_id,
            status="COMPLETED",
            output_json=canonical_json_bytes(
                "ACCEPTED" if case.test_id == WRONG_CASE else case.expected_outcome
            ).decode("utf-8"),
            evidence_refs=(case_ref(case.test_id),),
            inputs=input_refs(case),
        )
        for case in plan.test_cases
    )
    run = SandboxRunResult.sealed(
        run_id=RUN_ID,
        tenant_id=SCOPE.tenant_id,
        workspace_id=SCOPE.workspace_id,
        scenario_id=plan.scenario_id,
        blueprint_digest=design.canonical_digest,
        test_plan_ref=plan.artifact_ref(),
        test_plan_digest=plan.canonical_digest,
        package_tree_digest=tree,
        sandbox_profile_digest=DIGEST,
        result_label="SCAFFOLD_NOT_A_POC",
        code_verdict="PASSED",
        blocked_reason=None,
        observations=observations,
        evidence_refs=(),
    )
    recorder = SandboxRunRecorder(
        records=records,
        clock=lambda: datetime.fromisoformat(NOW),
        source=Source(),
        recorded_by=c.PrincipalRef.model_validate(HUMAN),
    )
    start = recorder.start(SCOPE, scenario_id=run.scenario_id, run_id=run.run_id, work_item_id=plan.work_item_id)
    recorder.record(SCOPE, start, run, work_item_id=plan.work_item_id)
    ScenarioEvaluationService(records).evaluate(
        SCOPE,
        EvaluationRequest(
            mission_id=MISSION_ID,
            candidate_id=CANDIDATE_ID,
            acceptance_truth=planning.acceptance_truth,
            engineering_output=c.EngineeringJobOutput.model_validate(
                {
                    "package": PACKAGE,
                    "generated_tree_digest": tree,
                    "delivery_manifest_digest": None,
                    "evidence_bundle_digest": None,
                }
            ),
            evaluated_at=NOW,
            evaluated_by=c.PrincipalRef.model_validate(HUMAN),
        ),
        run,
    )
    approval = c.ScenarioApprovalRef.sealed(
        **{
            **payloads()[c.ScenarioApprovalRef],
            "tenant_id": SCOPE.tenant_id,
            "workspace_id": SCOPE.workspace_id,
            "work_item_id": design.work_item_id,
            "approval_kind": "BLUEPRINT_APPROVAL",
            "approved_artifact_digest": design.canonical_digest,
        }
    )
    evidence = FakeEvidence(facts=run_facts())
    return World(records, evidence, design, plan, run, package_root, approval)
