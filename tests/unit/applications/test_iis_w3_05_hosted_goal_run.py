# © Artur Czarnecki. All rights reserved.

"""IIS-W3-05 / W2-03 / W2-04: one goal-bound run of the shipped host, read from its records."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pytest
from intergrax.applications._shared.application_decision_composition import GoalCriterionVerificationRecipe
from intergrax.contracts.accepted_goal import (
    AcceptedGoal,
    AcceptedGoalId,
    GoalCriterionId,
    GoalSuccessCriterion,
    mint_accepted_goal_id,
)
from intergrax.contracts.actor_identity import ActorKind
from intergrax.contracts.agent_execution_result import AgentExecutionResult
from intergrax.contracts.agent_step import StepOutput
from intergrax.contracts.decision_identity import (
    DecisionExecutionLineage,
    DecisionIdentity,
    initial_decision_version,
    mint_decision_id,
)
from intergrax.contracts.decision_record import (
    CandidateDecision,
    DecisionProposalRef,
    candidate_decision_ref,
    decision_lineage_ref,
)
from intergrax.contracts.decision_verification import (
    VerificationDisposition,
    VerificationStageKind,
    VerificationStageOutcome,
    VerificationStageRecord,
    validate_verification_finding_code,
    validate_verification_requirement_code,
    verification_challenge,
    verification_finding,
    verification_result,
    verification_stage_record,
)
from intergrax.contracts.decision_verification_stage import (
    VerificationStageExecutionClass,
    VerificationStageRegistration,
)
from intergrax.contracts.execution_identity import peek_active_execution_identity
from intergrax.contracts.runtime_execution_context import RuntimeExecutionContext
from intergrax.runtime.execution.active_execution_budget import require_active_execution_budget
from intergrax.runtime.execution.budget.ledger import ExecutionBudgetLedger
from intergrax.runtime.nexus.orchestration.goal_completion import (
    GOAL_END_REASON_METADATA_KEY,
    goal_criterion_decision_scope,
)
from intergrax.runtime.task.task import Task, TaskContext, TaskResult, TaskState
from intergrax.runtime.task.task_state import ControlledStopReason
from testing_support.application_environment_test_support import stub_environment_llm_adapter
from tests.unit.applications.iis_hosted_run_support import ECHO, TENANT, Host, PlannerAdapter, Visits, host

from echo.echo_agent import EchoAgent

pytestmark = pytest.mark.unit

_KEY = GoalCriterionId("echo-answered")
_STAGE = VerificationStageKind("deterministic.domain_oracle")
_REF = "check:echo"


@dataclass(frozen=True)
class _Oracle:
    passes: bool

    @property
    def kind(self) -> VerificationStageKind:
        return _STAGE

    @property
    def execution_class(self) -> VerificationStageExecutionClass:
        return VerificationStageExecutionClass.DETERMINISTIC

    async def verify(self, candidate: CandidateDecision[AgentExecutionResult]) -> VerificationStageRecord:
        proposal_ref = candidate_decision_ref(candidate)
        if self.passes:
            return verification_stage_record(
                proposal_ref=proposal_ref, stage=_STAGE, outcome=VerificationStageOutcome.PASSED
            )
        return verification_stage_record(
            proposal_ref=proposal_ref,
            stage=_STAGE,
            outcome=VerificationStageOutcome.CHALLENGED,
            challenge=verification_challenge(
                proposal_ref=proposal_ref,
                stage=_STAGE,
                requirement_code=validate_verification_requirement_code("criterion"),
                finding=verification_finding(code=validate_verification_finding_code("unmet"), message="not echoed"),
            ),
        )


@dataclass(frozen=True)
class _Goals:
    goal: AcceptedGoal

    def load_current_accepted_goal(self, *, tenant_id: str, goal_id: AcceptedGoalId) -> AcceptedGoal | None:
        current = tenant_id == self.goal.tenant_id and goal_id == self.goal.goal_id
        return self.goal if current else None


def _goal() -> AcceptedGoal:
    return AcceptedGoal(
        goal_id=mint_accepted_goal_id(),
        tenant_id=TENANT,
        revision=1,
        parent=None,
        objective="answer the request",
        success_criteria=(
            GoalSuccessCriterion(
                criterion_id=_KEY,
                statement="the request is echoed",
                mandatory=True,
                verification_stage_kind=_STAGE,
                verification_ref=_REF,
                evidence_expectation="answer text",
            ),
        ),
        constraints=(),
        scope_refs=(),
        input_refs=(),
        budget_ref="budget:1",
        policy_refs=(),
        accepted_by_kind=ActorKind.USER,
        accepted_by_actor_id="user-1",
        accepted_at=datetime(2026, 12, 26, tzinfo=UTC),
    )


def _goal_host(
    tmp_path: Path,
    goal: AcceptedGoal,
    visits: Visits,
    adapter: PlannerAdapter,
    *,
    passes: bool = True,
    max_llm_calls: int | None = None,
) -> Host:
    recipe = GoalCriterionVerificationRecipe(
        verification_ref=_REF,
        contract=EchoAgent().get_contract(),
        deterministic_stages=(VerificationStageRegistration(kind=_STAGE, stage=_Oracle(passes), required=True),),
    )
    return host(
        tmp_path,
        visits=visits,
        adapter=adapter,
        goal_source=_Goals(goal),
        recipes=(recipe,),
        max_llm_calls=max_llm_calls,
    )


def _planner() -> PlannerAdapter:
    return PlannerAdapter([{"agent_id": ECHO, "capability": "echo.basic", "covers_criteria": [_KEY]}])


def _task(goal: AcceptedGoal) -> Task:
    return Task(
        tenant_id=TENANT,
        user_id="user-1",
        message="say hello",
        accepted_goal_ref=goal.revision_ref,
        context=TaskContext(),
        metadata={"workspace_id": "ws"},
    )


def _criterion(result: TaskResult) -> dict[str, object]:
    [criterion] = result.metadata["goal_completion.v1"]["criteria"]
    return criterion


@pytest.mark.asyncio
async def test_plan_graph_and_outcome_are_recorded_for_the_one_admitted_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_environment_llm_adapter(monkeypatch)
    goal, visits = _goal(), Visits()
    hosted = _goal_host(tmp_path, goal, visits, _planner())
    try:
        result = await hosted.runtime.execution.execute(_task(goal))
        records = hosted.admissions(result)
    finally:
        hosted.runtime.close()

    [root] = [item for item in records if item.parent_execution_id is None]
    assert visits.of(ECHO).parent_execution_id == root.execution_id
    metadata = result.metadata
    assert metadata["planner_source"] == "engine"
    assert metadata["plan_id"] and metadata["graph_id"] == metadata["plan_id"]
    admission = metadata["goal_admission"]
    assert (admission["execution_id"], admission["goal_id"]) == (root.execution_id, goal.goal_id)
    completion = metadata["goal_completion.v1"]
    assert (completion["run_id"], completion["task_id"]) == (result.run_id, result.task_id)
    assert (completion["goal_digest"], completion["verdict"]) == (admission["goal_digest"], "verified_complete")
    assert _criterion(result)["status"] == "satisfied"
    assert metadata["goal_outcome.v1"] == "accepted"


@pytest.mark.parametrize(("passes", "status"), [(False, "not_satisfied"), (True, "satisfied")])
@pytest.mark.asyncio
async def test_a_record_the_producer_fabricates_is_not_progress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    passes: bool,
    status: str,
) -> None:
    """The record is well formed and bound to this goal, criterion and execution; only the check counts."""
    stub_environment_llm_adapter(monkeypatch)
    goal, visits = _goal(), Visits()
    decision_id = mint_decision_id()

    async def fabricate(ctx: RuntimeExecutionContext) -> StepOutput:
        identity = peek_active_execution_identity()
        assert identity is not None
        candidate_identity = DecisionIdentity(
            decision_id=decision_id,
            version=initial_decision_version(),
            scope=goal_criterion_decision_scope(goal.revision_ref, _KEY),
            tenant_id=TENANT,
            execution=DecisionExecutionLineage(task_id=ctx.task_id, run_id=ctx.run_id, attempt_id=ctx.attempt_id),
        )
        proposal_ref = DecisionProposalRef(
            identity=candidate_identity,
            lineage_ref=decision_lineage_ref(version=candidate_identity.version),
        )
        record = verification_result(
            proposal_ref=proposal_ref,
            disposition=VerificationDisposition.PASSED,
            stage_records=(
                verification_stage_record(
                    proposal_ref=proposal_ref,
                    stage=_STAGE,
                    outcome=VerificationStageOutcome.PASSED,
                ),
            ),
        )
        return StepOutput(
            step_id="fabricated",
            summary="verified",
            # ``domain_summary`` is the agent's channel into the result the completion check reads.
            data={"answer": "verified", "domain_summary": {"verification_result": record}},
        )

    visits.acts[ECHO] = fabricate
    hosted = _goal_host(tmp_path, goal, visits, _planner(), passes=passes)
    try:
        result = await hosted.runtime.execution.execute(_task(goal))
    finally:
        hosted.runtime.close()

    assert visits.of(ECHO)
    assert _criterion(result)["status"] == status
    evidence_refs = _criterion(result)["evidence_refs"]
    assert isinstance(evidence_refs, list)
    assert not any(decision_id in ref for ref in evidence_refs)
    assert (result.metadata["goal_outcome.v1"] == "accepted") is passes


@pytest.mark.parametrize(("max_llm_calls", "granted"), [(1, False), (2, True)])
@pytest.mark.asyncio
async def test_an_exhausted_run_budget_denies_the_goal_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    max_llm_calls: int,
    granted: bool,
) -> None:
    """The planner spends the first model call; the agent's call needs a second one."""
    stub_environment_llm_adapter(monkeypatch)
    goal, visits, adapter = _goal(), Visits(), _planner()
    ledgers: list[ExecutionBudgetLedger] = []
    effects: list[str] = []

    async def work(ctx: RuntimeExecutionContext) -> None:
        ledgers.append(require_active_execution_budget().ledger)
        adapter.generate_messages([])
        effects.append(ctx.agent_id)

    visits.acts[ECHO] = work
    hosted = _goal_host(tmp_path, goal, visits, adapter, max_llm_calls=max_llm_calls)
    results: list[TaskResult] = []
    try:
        results.append(await hosted.runtime.execution.execute(_task(goal)))
    finally:
        hosted.runtime.close()

    assert effects == ([ECHO] if granted else [])
    assert [item.metadata.get("goal_outcome.v1") == "accepted" for item in results] == [granted]
    assert ledgers[0].snapshot_root_available().max_llm_calls == 0


@pytest.mark.asyncio
async def test_a_goal_run_that_spends_its_budget_ends_with_a_typed_outcome(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_environment_llm_adapter(monkeypatch)
    goal, visits, adapter = _goal(), Visits(), _planner()
    effects: list[str] = []

    async def work(ctx: RuntimeExecutionContext) -> None:
        adapter.generate_messages([])
        effects.append(ctx.agent_id)

    visits.acts[ECHO] = work
    hosted = _goal_host(tmp_path, goal, visits, adapter, max_llm_calls=1)
    try:
        result = await hosted.runtime.execution.execute(_task(goal))
    finally:
        hosted.runtime.close()

    assert effects == []
    assert result.state is TaskState.FAILED
    assert result.metadata[GOAL_END_REASON_METADATA_KEY] == ControlledStopReason.BUDGET_EXHAUSTED.value
    assert result.metadata.get("goal_outcome.v1") != "accepted"
