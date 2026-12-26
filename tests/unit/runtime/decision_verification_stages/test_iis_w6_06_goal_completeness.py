# © Artur Czarnecki. All rights reserved.

"""IIS-W6-06: each mandatory criterion is verified by Decision Verification or refused."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import UTC, datetime

import pytest
from intergrax.contracts.accepted_goal import (
    AcceptedGoal,
    GoalCriterionId,
    GoalRevisionRef,
    GoalSuccessCriterion,
    mint_accepted_goal_id,
)
from intergrax.contracts.actor_identity import ActorKind
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.decision_identity import DecisionExecutionLineage
from intergrax.contracts.decision_record import CandidateDecision
from intergrax.contracts.decision_verification import (
    validate_verification_finding_code,
    validate_verification_requirement_code,
)
from intergrax.contracts.decision_verification_stage import (
    VerificationStageExecutionClass,
    VerificationStageRegistration,
    verification_stage_registry,
)
from intergrax.contracts.domain_verification import (
    DomainVerificationOutcome,
    DomainVerifierId,
    domain_verification_failed,
    domain_verification_passed,
)
from intergrax.contracts.execution_identity import mint_attempt_id, mint_execution_id
from intergrax.runtime.decision_verification import VerificationPipeline
from intergrax.runtime.decision_verification_stages.domain import (
    DOMAIN_VERIFICATION_STAGE_KIND,
    IndependentDomainVerificationStage,
)
from intergrax.runtime.decision_verification_stages.structural import (
    NonEmptyTextStructuralValidator,
    StructuralVerificationStage,
)
from intergrax.runtime.nexus.execution.graph_builder import plan_to_execution_graph
from intergrax.runtime.nexus.orchestration import graph_runner
from intergrax.runtime.nexus.orchestration.goal_completion import (
    CriterionStatus,
    EvidenceRefusal,
    GoalCriterionArtifact,
    GoalProjectionBindingError,
    UnresolvedGoalEvidence,
    project_goal_completion,
    verify_goal_criteria,
)
from intergrax.runtime.nexus.planning.task_planner import NexusPlan, PlanStep
from intergrax.runtime.task.task import Task, TaskContext
from intergrax.runtime.task.task_state import TaskState
from testing_support.builder import canonical_run_id_for_tests, canonical_task_id_for_tests

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_TENANT = "tenant-1"
_KEY = GoalCriterionId("totals-match")
_PLAN = "plan-2"


class _Summary:
    def extract(self, content: AgentExecutionResult) -> str:
        return content.summary or ""


@dataclass(frozen=True, slots=True)
class _Oracle:
    """Judges the structured output, not what the agent says about itself."""

    verifier_id: DomainVerifierId = DomainVerifierId("totals-oracle")

    def is_available(self) -> bool:
        return True

    def verify(self, candidate: CandidateDecision[AgentExecutionResult]) -> DomainVerificationOutcome:
        if candidate.artifact.content.structured_data.get("total") == 42:
            return domain_verification_passed()
        return domain_verification_failed(
            requirement_code=validate_verification_requirement_code("totals"),
            finding_code=validate_verification_finding_code("totals.mismatch"),
            message="totals differ",
        )


def _pipeline(*, domain_required: bool = True, oracle: _Oracle = _Oracle()):
    structural = StructuralVerificationStage(
        validators=(NonEmptyTextStructuralValidator(extractor=_Summary(), field_label="summary"),)
    )
    domain = IndependentDomainVerificationStage(
        verifier=oracle, execution_class=VerificationStageExecutionClass.DETERMINISTIC
    )
    return VerificationPipeline(
        registry=verification_stage_registry(
            (
                VerificationStageRegistration(kind=structural.kind, stage=structural, required=True),
                VerificationStageRegistration(kind=domain.kind, stage=domain, required=domain_required),
            )
        )
    )


@dataclass(frozen=True, slots=True)
class _Verifiers:
    pipeline: object

    def resolve(self, verification_ref: str):
        return self.pipeline if verification_ref == "check:totals" else None


def _goal(*, verification_ref: str = "check:totals", statement: str = "totals match") -> AcceptedGoal:
    return AcceptedGoal(
        goal_id=mint_accepted_goal_id(),
        tenant_id=_TENANT,
        revision=1,
        parent=None,
        objective="reconcile",
        success_criteria=(
            GoalSuccessCriterion(
                criterion_id=_KEY,
                statement=statement,
                mandatory=True,
                verification_stage_kind=DOMAIN_VERIFICATION_STAGE_KIND,
                verification_ref=verification_ref,
                evidence_expectation="ledger totals",
            ),
        ),
        constraints=(),
        scope_refs=(),
        input_refs=(),
        budget_ref="budget:1",
        policy_refs=(),
        accepted_by_kind=ActorKind.USER,
        accepted_by_actor_id="user-1",
        accepted_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


def _execution() -> DecisionExecutionLineage:
    return DecisionExecutionLineage(
        task_id=canonical_task_id_for_tests("w6-06"),
        run_id=canonical_run_id_for_tests("w6-06"),
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
    )


def _artifact(execution, *, total: int = 42, agent_id: str = "producer", plan_id: str = _PLAN):
    return GoalCriterionArtifact(
        criterion_id=_KEY,
        execution=execution,
        plan_id=plan_id,
        result=AgentExecutionResult(
            agent_id=agent_id,
            run_id=execution.run_id,
            status=AgentExecutionStatus.COMPLETED,
            summary="all totals match",
            structured_data={"total": total},
        ),
    )


async def _complete(goal, execution, artifacts, *, pipeline=None, current: GoalRevisionRef | None = None):
    reader = await verify_goal_criteria(
        goal=goal,
        goal_ref=goal.revision_ref,
        current_goal_ref=current or goal.revision_ref,
        tenant_id=_TENANT,
        execution=execution,
        current_plan_id=_PLAN,
        artifacts=artifacts,
        verifiers=_Verifiers(pipeline or _pipeline()),
    )
    return project_goal_completion(
        goal=goal,
        goal_ref=goal.revision_ref,
        tenant_id=_TENANT,
        execution=execution,
        execution_state=TaskState.VALIDATING,
        evidence=reader.read(goal_ref=goal.revision_ref, execution=execution),
    )


@pytest.mark.asyncio
async def test_verified_artifact_completes_the_goal() -> None:
    goal, execution = _goal(), _execution()

    projection = await _complete(goal, execution, [_artifact(execution)])

    assert projection.verified
    assert projection.criteria[0].evidence_refs


@pytest.mark.asyncio
async def test_agent_claim_does_not_outweigh_the_oracle() -> None:
    goal, execution = _goal(), _execution()

    projection = await _complete(goal, execution, [_artifact(execution, total=41)])

    assert projection.criteria[0].status is CriterionStatus.NOT_SATISFIED
    assert projection.blocker == "totals differ"


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("missing", EvidenceRefusal.MISSING_ARTIFACT),
        ("stale_plan", EvidenceRefusal.STALE_PLAN),
        ("foreign_execution", EvidenceRefusal.FOREIGN_EXECUTION),
        ("self", EvidenceRefusal.SELF_VERIFICATION),
        ("no_verifier", EvidenceRefusal.NO_VERIFIER),
        ("optional_oracle", EvidenceRefusal.INCOMPATIBLE_VERIFIER),
        ("revised_goal", EvidenceRefusal.STALE_REVISION),
    ],
)
@pytest.mark.asyncio
async def test_unusable_evidence_is_refused_with_its_reason(case: str, reason: EvidenceRefusal) -> None:
    goal = _goal(verification_ref="check:other" if case == "no_verifier" else "check:totals")
    execution = _execution()
    artifacts = [_artifact(execution)]
    pipeline, current = None, None
    if case == "missing":
        artifacts = []
    elif case == "stale_plan":
        artifacts = [_artifact(execution, plan_id="plan-1")]
    elif case == "foreign_execution":
        artifacts = [_artifact(replace(execution, attempt_id=mint_attempt_id()))]
    elif case == "self":
        artifacts = [_artifact(execution, agent_id="totals-oracle")]
    elif case == "optional_oracle":
        pipeline = _pipeline(domain_required=False)
    elif case == "revised_goal":
        current = GoalRevisionRef(goal_id=goal.goal_id, revision=2, digest=goal.digest)

    projection = await _complete(goal, execution, artifacts, pipeline=pipeline, current=current)

    assert not projection.verified
    assert projection.criteria[0].status is CriterionStatus.UNKNOWN
    assert [item.reason for item in projection.criteria[0].refused] == [reason]


@pytest.mark.asyncio
async def test_weakened_criterion_is_rejected_before_verification() -> None:
    goal, execution = _goal(), _execution()
    weakened = replace(goal, success_criteria=(replace(goal.success_criteria[0], statement="totals roughly match"),))

    with pytest.raises(GoalProjectionBindingError):
        await verify_goal_criteria(
            goal=weakened,
            goal_ref=goal.revision_ref,
            current_goal_ref=goal.revision_ref,
            tenant_id=_TENANT,
            execution=execution,
            current_plan_id=_PLAN,
            artifacts=[_artifact(execution)],
            verifiers=_Verifiers(_pipeline()),
        )


@pytest.mark.asyncio
async def test_result_of_a_superseded_plan_revision_does_not_satisfy_the_criterion() -> None:
    goal, execution = _goal(), _execution()

    evidence = await verify_goal_criteria(
        goal=goal,
        goal_ref=goal.revision_ref,
        current_goal_ref=goal.revision_ref,
        tenant_id=_TENANT,
        execution=execution,
        current_plan_id=_PLAN,
        current_plan_revision=1,
        artifacts=[_artifact(execution)],
        verifiers=_Verifiers(_pipeline()),
    )

    assert [item.reason for item in evidence.records] == [EvidenceRefusal.STALE_PLAN]


@pytest.mark.asyncio
@pytest.mark.parametrize(("graph_revision", "stale"), [(0, False), (1, True)])
async def test_graph_run_offers_results_only_for_the_revision_the_graph_is_at(
    monkeypatch: pytest.MonkeyPatch, graph_revision: int, stale: bool
) -> None:
    """A plan of revision 0 over a graph already at revision 1 holds superseded results."""
    goal, execution = _goal(), _execution()
    monkeypatch.setattr(graph_runner, "_active_decision_lineage", lambda task: execution)
    task = Task(tenant_id=_TENANT, user_id="user-1", message="reconcile", context=TaskContext())
    plan = NexusPlan(
        plan_id=_PLAN,
        task_id=task.task_id,
        classification="single_agent",
        steps=[PlanStep(step_id="s", agent_id="producer", capability="totals", description="reconcile")],
    )
    graph = plan_to_execution_graph(plan)
    graph.nodes[0].execution_result = _artifact(execution).result
    graph.plan_revision = graph_revision
    binding = graph_runner.GoalRunBinding(goal, goal.revision_ref, _Verifiers(_pipeline()), lambda: goal.revision_ref)

    request = await graph_runner._verify_goal(task, binding, plan, graph)

    records = request.evidence.read(goal_ref=goal.revision_ref, execution=execution)
    assert (records[0] == UnresolvedGoalEvidence(_KEY, f"criterion:{_KEY}", EvidenceRefusal.STALE_PLAN)) is stale
