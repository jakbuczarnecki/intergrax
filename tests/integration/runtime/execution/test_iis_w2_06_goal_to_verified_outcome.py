# © Artur Czarnecki. All rights reserved.

"""IIS-W2-06: one accepted goal through the shared host path to a verified outcome."""

from __future__ import annotations

import errno
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from intergrax.applications._shared.application_decision_composition import (
    GoalCriterionSemanticRecipe,
    GoalCriterionVerificationRecipe,
    compose_goal_criterion_verifiers,
)
from intergrax.applications._shared.harness_host_runtime import (
    HarnessHostRuntime,
    build_harness_host_runtime,
    consume_goal,
)
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.contracts.accepted_goal import (
    AcceptedGoal,
    AcceptedGoalId,
    GoalCriterionId,
    GoalSuccessCriterion,
    mint_accepted_goal_id,
)
from intergrax.contracts.actor_identity import ActorKind
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.decision_identity import DecisionExecutionLineage
from intergrax.contracts.decision_record import CandidateDecision, candidate_decision_ref
from intergrax.contracts.decision_verification import (
    VerificationStageKind,
    VerificationStageOutcome,
    VerificationStageRecord,
    verification_stage_record,
)
from intergrax.contracts.decision_verification_stage import (
    VerificationStageExecutionClass,
    VerificationStageRegistration,
)
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    peek_active_execution_identity,
)
from intergrax.contracts.execution_request import ExecutionCapability
from intergrax.contracts.goal_consumption import (
    GOAL_COMPLETION_KEY,
    GOAL_OUTCOME_KEY,
    GoalConsumptionRequest,
    GoalConsumptionStatus,
)
from intergrax.contracts.semantic_verification import resolved_semantic_rubric, semantic_rubric_ref
from intergrax.runtime.cancellation.coordinator import CancellationCoordinator
from intergrax.runtime.decision_verification_stages.independence import EvaluatorIdentity, SemanticEvaluator
from intergrax.runtime.execution import host_task
from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest
from intergrax.runtime.execution.decision_finalization_composition import default_decision_finalization_persistence
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from intergrax.runtime.nexus.agents.agent_engine import AgentEngine
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.nexus.orchestration.goal_completion import (
    GOAL_END_REASON_METADATA_KEY,
    GoalCriterionArtifact,
    project_goal_completion,
    verify_goal_criteria,
)
from intergrax.runtime.task.task import Task, TaskContext
from intergrax.runtime.task.task_contract import TaskExecutionOptions, TaskLongRunningOptions
from intergrax.runtime.task.task_state import ControlledStopReason, TaskState
from intergrax.tools.providers.eval.contracts import EvalJudgeInput, EvalJudgeOutput
from testing_support.builder import canonical_run_id_for_tests, canonical_task_id_for_tests
from testing_support.nexus_hitl_test_agent import NexusBasicHitlTestAgent, prepare_nexus_hitl_resume_task

from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.integration]

_TENANT = "tenant-goal"
_KEY = GoalCriterionId("echo-answered")
_STAGE = VerificationStageKind("deterministic.domain_oracle")
_REF = "check:echo"


@dataclass(frozen=True)
class _EchoOracle:
    """Deterministic check: the artifact carries the echoed answer."""

    @property
    def kind(self) -> VerificationStageKind:
        return _STAGE

    @property
    def execution_class(self) -> VerificationStageExecutionClass:
        return VerificationStageExecutionClass.DETERMINISTIC

    async def verify(self, candidate: CandidateDecision[AgentExecutionResult]) -> VerificationStageRecord:
        assert "echo:" in candidate.artifact.content.summary
        return verification_stage_record(
            proposal_ref=candidate_decision_ref(candidate),
            stage=_STAGE,
            outcome=VerificationStageOutcome.PASSED,
        )


async def _denied_act(self, step_ctx, reasoning):
    """The effect of the step is refused; no result may count as evidence."""
    raise PermissionError("effect denied by policy")


class _SamePartyJudge:
    def is_available(self) -> bool:
        return True

    def judge(self, params: EvalJudgeInput) -> EvalJudgeOutput:
        return EvalJudgeOutput(rubric_id=params.rubric_id, score=1.0, passed=True, reasons=[])


@dataclass(frozen=True)
class _Producer:
    identity: EvaluatorIdentity

    def resolve(self, candidate):
        return self.identity


@dataclass
class _Goals:
    goal: AcceptedGoal

    def load_current_accepted_goal(self, *, tenant_id: str, goal_id: AcceptedGoalId) -> AcceptedGoal | None:
        if tenant_id != self.goal.tenant_id or goal_id != self.goal.goal_id:
            return None
        return self.goal


def _goal(stage: str = _STAGE) -> AcceptedGoal:
    return AcceptedGoal(
        goal_id=mint_accepted_goal_id(),
        tenant_id=_TENANT,
        revision=1,
        parent=None,
        objective="answer the request",
        success_criteria=(
            GoalSuccessCriterion(
                criterion_id=_KEY,
                statement="the request is echoed",
                mandatory=True,
                verification_stage_kind=VerificationStageKind(stage),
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


def _oracle_recipe() -> GoalCriterionVerificationRecipe:
    return GoalCriterionVerificationRecipe(
        verification_ref=_REF,
        contract=EchoAgent().get_contract(),
        deterministic_stages=(VerificationStageRegistration(kind=_STAGE, stage=_EchoOracle(), required=True),),
    )


def _host(
    tmp_path: Path,
    goal: AcceptedGoal | None,
    *,
    recipes: tuple[GoalCriterionVerificationRecipe, ...] = (),
    binding: AgentBinding | None = None,
    run_retries: int = 0,
    checkpoint_store: SQLiteTaskCheckpointStore | None = None,
) -> HarnessHostRuntime:
    manifest = ApplicationManifest.lab(
        app_id="goal_outcome_test",
        name="Goal Outcome Test",
        route_prefix="/v1/goal_outcome_test",
        env_prefix="GOAL_OUTCOME_TEST_",
        agents=[binding or AgentBinding.mount(EchoAgent, contract_id="echo", capabilities=["echo.basic"])],
    )
    environment = ApplicationEnvironmentProfile.lab_defaults(profile_id="goal_outcome_test.lab")
    orchestration = environment.orchestration_profile.model_copy(update={"max_run_retries": run_retries})
    return build_harness_host_runtime(
        manifest,
        environment.model_copy(update={"orchestration_profile": orchestration}),
        tenant_id=_TENANT,
        use_in_memory_trace=True,
        checkpoints_db_path=tmp_path / "checkpoints.db",
        checkpoint_store=checkpoint_store,
        accepted_goal_source=None if goal is None else _Goals(goal),
        goal_criterion_recipes=recipes,
    )


def _request(goal: AcceptedGoal) -> GoalConsumptionRequest:
    return GoalConsumptionRequest(goal=goal, message="hello", user_id="user-1", workspace_id="ws-1")


async def _consume(tmp_path: Path, goal: AcceptedGoal, **kwargs):
    runtime = _host(tmp_path, goal, **kwargs)
    try:
        return await consume_goal(runtime.execution, _request(goal))
    finally:
        runtime.close()


@pytest.mark.asyncio
async def test_goal_reaches_a_verified_result_without_a_model(tmp_path: Path) -> None:
    result = await _consume(tmp_path, _goal(), recipes=(_oracle_recipe(),))

    assert result.status is GoalConsumptionStatus.VERIFIED
    assert result.verified_criteria == (_KEY,)
    assert result.unmet_criteria == ()
    assert result.plan_id
    assert result.cost.total_tokens is None


@pytest.mark.asyncio
async def test_missing_verification_evidence_is_incomplete(tmp_path: Path) -> None:
    result = await _consume(tmp_path, _goal())

    assert result.status is GoalConsumptionStatus.INCOMPLETE
    assert result.unmet_criteria == (_KEY,)


@pytest.mark.asyncio
async def test_denied_effect_never_verifies_the_goal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(EchoAgent, "act", _denied_act)

    result = await _consume(tmp_path, _goal(), recipes=(_oracle_recipe(),))

    assert result.status is not GoalConsumptionStatus.VERIFIED
    assert result.unmet_criteria == (_KEY,)


async def _execute_goal_task(tmp_path: Path, goal: AcceptedGoal, task: Task):
    runtime = _host(tmp_path, goal, recipes=(_oracle_recipe(),))
    try:
        return await runtime.execution.execute(task)
    finally:
        runtime.close()


def _goal_task(goal: AcceptedGoal) -> Task:
    return Task(
        tenant_id=_TENANT,
        user_id="user-1",
        message="hello",
        metadata={"workspace_id": "ws-1"},
        accepted_goal_ref=goal.revision_ref,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["denied", "cancelled"])
async def test_every_end_of_a_goal_run_reports_its_unmet_criteria(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ending: str
) -> None:
    goal = _goal()
    task = _goal_task(goal)
    if ending == "denied":
        monkeypatch.setattr(EchoAgent, "act", _denied_act)
    else:
        CancellationCoordinator.request(task, reason="user")

    result = await _execute_goal_task(tmp_path, goal, task)

    completion = result.metadata[GOAL_COMPLETION_KEY]
    assert completion["verdict"] == "incomplete"
    assert completion["remaining_criteria"] == [_KEY]
    assert completion["execution_state"] == result.state.value
    assert result.metadata[GOAL_END_REASON_METADATA_KEY]
    assert result.metadata[GOAL_OUTCOME_KEY] != "accepted"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "stop_reason"),
    [
        (PermissionError("effect denied by policy"), ControlledStopReason.DENIED),
        (PermissionError(errno.EACCES, "file is not writable"), ControlledStopReason.AWAITING_RECONCILIATION),
    ],
    ids=["policy_denial", "os_error"],
)
async def test_permission_error_kind_decides_the_stop_and_the_effect_is_not_repeated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: PermissionError, stop_reason: ControlledStopReason
) -> None:
    calls: list[str] = []

    async def act(self, step_ctx, reasoning):
        calls.append("act")
        raise error

    monkeypatch.setattr(EchoAgent, "act", act)
    goal = _goal()
    task = _goal_task(goal)

    result = await _execute_goal_task(tmp_path, goal, task)

    assert calls == ["act"]
    assert result.state is TaskState.FAILED
    assert result.metadata[GOAL_END_REASON_METADATA_KEY] == stop_reason.value
    assert result.metadata[GOAL_OUTCOME_KEY] != "accepted"


@pytest.mark.asyncio
async def test_producer_cannot_verify_itself(tmp_path: Path) -> None:
    producer = EvaluatorIdentity("echo", "profile-p", "openai", "model-p")
    recipe = GoalCriterionVerificationRecipe(
        verification_ref=_REF,
        contract=EchoAgent().get_contract(),
        semantic=GoalCriterionSemanticRecipe(
            rubric=resolved_semantic_rubric(
                ref=semantic_rubric_ref(rubric_id="echo", version=1),
                criteria=("the answer echoes the request",),
                min_score=0.5,
                provenance_ref="test.rubric",
            ),
            evaluators=(SemanticEvaluator(_SamePartyJudge(), producer),),
            producer_identity=_Producer(producer),
        ),
    )

    result = await _consume(tmp_path, _goal("semantic"), recipes=(recipe,))

    assert result.status is not GoalConsumptionStatus.VERIFIED
    assert result.unmet_criteria == (_KEY,)


@pytest.mark.asyncio
async def test_restarted_commit_keeps_one_authoritative_outcome(tmp_path: Path) -> None:
    goal = _goal()
    execution = DecisionExecutionLineage(
        task_id=canonical_task_id_for_tests("w2-06"),
        run_id=canonical_run_id_for_tests("w2-06"),
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
    )
    reader = await verify_goal_criteria(
        goal=goal,
        goal_ref=goal.revision_ref,
        current_goal_ref=goal.revision_ref,
        tenant_id=_TENANT,
        execution=execution,
        current_plan_id="plan-1",
        artifacts=(
            GoalCriterionArtifact(
                criterion_id=_KEY,
                execution=execution,
                plan_id="plan-1",
                result=AgentExecutionResult(
                    agent_id="echo",
                    run_id=execution.run_id,
                    status=AgentExecutionStatus.COMPLETED,
                    summary="echo: hello",
                ),
            ),
        ),
        verifiers=compose_goal_criterion_verifiers((_oracle_recipe(),)),
    )
    projection = project_goal_completion(
        goal=goal,
        goal_ref=goal.revision_ref,
        tenant_id=_TENANT,
        execution=execution,
        execution_state=TaskState.VALIDATING,
        evidence=reader.read(goal_ref=goal.revision_ref, execution=execution),
    )

    def commit(state: TaskState) -> str | None:
        # A new store over the same file stands for a restarted process.
        loop = SimpleNamespace(
            _goal_finalization=default_decision_finalization_persistence(tmp_path / "checkpoints.db"),
        )
        task = SimpleNamespace(state=state, tenant_id=_TENANT)
        return NexusLoop._commit_goal_outcome(loop, task, projection)  # noqa: SLF001

    first = commit(TaskState.COMPLETED)
    second = commit(TaskState.FAILED)

    assert first == "accepted"
    assert second == first


class ApprovedEchoAgent(NexusBasicHitlTestAgent, EchoAgent):
    """Echo roster agent that asks for one human approval before it completes."""

    def __init__(self) -> None:
        super().__init__(
            agent_id="echo",
            capability="echo.basic",
            step_summary="echo: hello",
            extended_human_approval=True,
        )


@pytest.mark.asyncio
async def test_paused_goal_run_commits_no_outcome_and_is_accepted_after_resume(tmp_path: Path) -> None:
    goal = _goal()
    options = TaskExecutionOptions(long_running=TaskLongRunningOptions(enabled=True, notify_channel="log"))
    task = _goal_task(goal).model_copy(update={"options": options})
    run_id = mint_run_id()
    # The echo contract stays; only the built instance asks for the approval.
    binding = AgentBinding.mount(
        EchoAgent, contract_id="echo", capabilities=["echo.basic"], factory=lambda ctx, bound: ApprovedEchoAgent()
    )
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "pause.db")
    runtime = _host(tmp_path, goal, recipes=(_oracle_recipe(),), binding=binding, checkpoint_store=store)
    try:
        paused = await runtime.execution.execute(task, run_id=run_id)

        assert paused.state is TaskState.WAITING_FOR_HUMAN
        assert paused.metadata[GOAL_COMPLETION_KEY]["remaining_criteria"] == [_KEY]
        assert paused.metadata[GOAL_END_REASON_METADATA_KEY]
        assert GOAL_OUTCOME_KEY not in paused.metadata

        checkpoint = store.get_latest(paused.task_id, _TENANT)
        assert checkpoint is not None and checkpoint.runtime is not None
        token = paused.summary.resume_token
        resume = _goal_task(goal).model_copy(
            update={
                "task_id": paused.task_id,
                "options": TaskExecutionOptions(long_running=TaskLongRunningOptions(enabled=True, resume_token=token)),
                "metadata": {"workspace_id": "ws-1", "human_approved": True, "resume_token": token},
            }
        )
        prepare_nexus_hitl_resume_task(resume, loaded=checkpoint, run_id=run_id, human_approved=True)
        completed = await runtime.execution.execute(
            resume, run_id=run_id, attempt_id=checkpoint.runtime.attempt_id, resume_checkpoint=checkpoint
        )
    finally:
        runtime.close()

    assert completed.state is TaskState.COMPLETED
    assert completed.metadata[GOAL_COMPLETION_KEY]["remaining_criteria"] == []
    assert completed.metadata[GOAL_OUTCOME_KEY] == "accepted"


@pytest.mark.asyncio
@pytest.mark.parametrize(("goal_bound", "expected_attempts"), [(False, 2), (True, 1)], ids=["no_goal", "goal_bound"])
async def test_run_retry_through_the_shared_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, goal_bound: bool, expected_attempts: int
) -> None:
    attempts: list[str] = []
    run_step_agent = AgentEngine.run_with_result

    async def fail_first_attempt(self: AgentEngine, request: RuntimeRequest) -> AgentExecutionResult:
        result = await run_step_agent(self, request)
        identity = peek_active_execution_identity()
        assert identity is not None
        if identity[1] not in attempts:
            attempts.append(identity[1])
        if identity[1] != attempts[0]:
            return result
        return AgentExecutionResult(
            agent_id=result.agent_id,
            run_id=result.run_id,
            status=AgentExecutionStatus.FAILED,
            summary="",
            errors=["transient"],
        )

    monkeypatch.setattr(AgentEngine, "run_with_result", fail_first_attempt)
    goal = _goal()
    if not goal_bound:
        # Only an orchestration run has a run retry; a plain agent request does not reach the graph.
        monkeypatch.setattr(
            host_task,
            "resolve_task_execution_capabilities",
            lambda task, **kwargs: frozenset({ExecutionCapability.ORCHESTRATION}),
        )
    task = (
        _goal_task(goal)
        if goal_bound
        else Task(
            tenant_id=_TENANT,
            user_id="user-1",
            message="hello",
            metadata={"workspace_id": "ws-1"},
            context=TaskContext(capability="echo.basic"),
        )
    )
    runtime = _host(tmp_path, goal if goal_bound else None, run_retries=1)
    try:
        result = await runtime.execution.execute(task)
    finally:
        runtime.close()

    assert len(attempts) == expected_attempts
    assert result.state is (TaskState.FAILED if goal_bound else TaskState.COMPLETED)
    if goal_bound:
        assert result.metadata[GOAL_COMPLETION_KEY]["remaining_criteria"] == [_KEY]


@pytest.mark.asyncio
async def test_task_without_a_goal_behaves_as_before(tmp_path: Path) -> None:
    runtime = _host(tmp_path, None)
    try:
        result = await runtime.execution.execute(Task(tenant_id=_TENANT, user_id="user-1", message="hello"))
    finally:
        runtime.close()

    assert result.state is TaskState.COMPLETED
    assert GOAL_COMPLETION_KEY not in result.metadata
    assert GOAL_OUTCOME_KEY not in result.metadata
