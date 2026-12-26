# © Artur Czarnecki. All rights reserved.

"""HW-B: a host opts in to learning; only an accepted, verified outcome feeds anything."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from intergrax.applications._shared import learning_loop_wiring
from intergrax.applications._shared.learning_loop_wiring import HostLearningLoop, PatternPublication
from intergrax.contracts.accepted_goal import (
    AcceptedGoal,
    GoalCriterionId,
    GoalSuccessCriterion,
    mint_accepted_goal_id,
)
from intergrax.contracts.actor_identity import ActorKind
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.decision_identity import DecisionExecutionLineage
from intergrax.contracts.decision_record import CandidateDecision
from intergrax.contracts.decision_resolution import DecisionResolution
from intergrax.contracts.decision_verification_stage import (
    VerificationStageExecutionClass,
    VerificationStageRegistration,
    verification_stage_registry,
)
from intergrax.contracts.domain_verification import (
    DomainVerificationOutcome,
    DomainVerifierId,
    domain_verification_passed,
)
from intergrax.contracts.execution_identity import mint_attempt_id, mint_execution_id
from intergrax.contracts.goal_consumption import GOAL_COMPLETION_KEY, GOAL_OUTCOME_KEY
from intergrax.runtime.adaptive.signal_collector import SignalCollector
from intergrax.runtime.adaptive.signal_store import SQLiteSignalStore
from intergrax.runtime.decision_verification import VerificationPipeline
from intergrax.runtime.decision_verification_stages.domain import (
    DOMAIN_VERIFICATION_STAGE_KIND,
    IndependentDomainVerificationStage,
)
from intergrax.runtime.decision_verification_stages.structural import (
    NonEmptyTextStructuralValidator,
    StructuralVerificationStage,
)
from intergrax.runtime.metrics.export import RunMetricsExport
from intergrax.runtime.nexus.orchestration.goal_completion import (
    GoalCriterionArtifact,
    project_goal_completion,
    verify_goal_criteria,
)
from intergrax.runtime.replay.metrics import ExecutionMetrics
from intergrax.runtime.task.task import Task, TaskResult, TaskState
from intergrax.runtime.task.task_result_authoritative_exposure_defaults import (
    terminal_task_result_exposure_no_decision_gate,
)
from testing_support.builder import canonical_run_id_for_tests, canonical_task_id_for_tests

pytestmark = pytest.mark.unit

_TENANT = "tenant-1"
_KEY = GoalCriterionId("totals-match")


class _Summary:
    def extract(self, content: AgentExecutionResult) -> str:
        return content.summary or ""


class _Oracle:
    verifier_id = DomainVerifierId("totals-oracle")

    def is_available(self) -> bool:
        return True

    def verify(self, candidate: CandidateDecision[AgentExecutionResult]) -> DomainVerificationOutcome:
        return domain_verification_passed()


class _Verifiers:
    def resolve(self, verification_ref: str) -> VerificationPipeline[AgentExecutionResult]:
        structural = StructuralVerificationStage(
            validators=(NonEmptyTextStructuralValidator(extractor=_Summary(), field_label="summary"),)
        )
        domain = IndependentDomainVerificationStage(
            verifier=_Oracle(), execution_class=VerificationStageExecutionClass.DETERMINISTIC
        )
        return VerificationPipeline(
            registry=verification_stage_registry(
                tuple(
                    VerificationStageRegistration(kind=stage.kind, stage=stage, required=True)
                    for stage in (structural, domain)
                )
            )
        )


def _goal() -> AcceptedGoal:
    return AcceptedGoal(
        goal_id=mint_accepted_goal_id(),
        tenant_id=_TENANT,
        revision=1,
        parent=None,
        objective="reconcile",
        success_criteria=(
            GoalSuccessCriterion(
                criterion_id=_KEY,
                statement="totals match",
                mandatory=True,
                verification_stage_kind=DOMAIN_VERIFICATION_STAGE_KIND,
                verification_ref="check:totals",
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


class _Execution:
    """Stands for the host execution: verifies through the composed verifiers, as the runtime does."""

    def __init__(self, loop: HostLearningLoop, goal: AcceptedGoal, *, resolution: str, state: TaskState) -> None:
        self.verifiers = loop.observe(_Verifiers())
        self.goal = goal
        self.resolution = resolution
        self.state = state
        self.result: TaskResult | None = None

    async def execute(self, task: Task, **_: object) -> TaskResult:
        lineage = DecisionExecutionLineage(
            task_id=task.task_id,
            run_id=canonical_run_id_for_tests("hw-b"),
            attempt_id=mint_attempt_id(),
            execution_id=mint_execution_id(),
        )
        evidence = await verify_goal_criteria(
            goal=self.goal,
            goal_ref=self.goal.revision_ref,
            current_goal_ref=self.goal.revision_ref,
            tenant_id=_TENANT,
            execution=lineage,
            current_plan_id="plan-1",
            artifacts=[
                GoalCriterionArtifact(
                    criterion_id=_KEY,
                    execution=lineage,
                    plan_id="plan-1",
                    result=AgentExecutionResult(
                        agent_id="producer",
                        run_id=lineage.run_id,
                        status=AgentExecutionStatus.COMPLETED,
                        summary="all totals match",
                    ),
                )
            ],
            verifiers=self.verifiers,
        )
        projection = project_goal_completion(
            goal=self.goal,
            goal_ref=self.goal.revision_ref,
            tenant_id=_TENANT,
            execution=lineage,
            execution_state=TaskState.COMPLETED,
            evidence=evidence.records,
        )
        self.result = TaskResult(
            task_id=task.task_id,
            run_id=lineage.run_id,
            state=self.state,
            agent_id="producer",
            metadata={GOAL_COMPLETION_KEY: projection.to_metadata(), GOAL_OUTCOME_KEY: self.resolution},
            authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
        )
        return self.result


class _Publisher:
    def __init__(self, error: Exception | None = None) -> None:
        self.calls: list[dict[str, object]] = []
        self.error = error

    def publish(self, **arguments: object) -> tuple[tuple[()], tuple[()]]:
        self.calls.append(arguments)
        if self.error is not None:
            raise self.error
        return (), ()


def _metrics(persisted: object, *, agent_id: str | None) -> RunMetricsExport:
    return RunMetricsExport(
        run_id=canonical_run_id_for_tests("hw-b"),
        tenant_id=_TENANT,
        agent_id=agent_id,
        duration_ms=12,
        event_count=3,
        cost=0.1,
        total_tokens=10,
        llm_usage={},
        trace_summary={},
        behavioral=ExecutionMetrics(
            step_count=1,
            total_llm_calls=1,
            total_tool_calls=1,
            total_artifacts=0,
            total_tokens=10,
            duration=0.012,
            tool_steps_ratio=1.0,
            llm_steps_ratio=1.0,
        ),
    )


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SQLiteSignalStore:
    monkeypatch.setattr(learning_loop_wiring, "export_run_metrics", _metrics)
    return SQLiteSignalStore(tmp_path / "signals.db")


def _loop(
    store: SQLiteSignalStore, goal: AcceptedGoal, publisher: _Publisher, *, held_out: bool = False
) -> HostLearningLoop:
    return HostLearningLoop(
        tenant_id=_TENANT,
        adaptive=SimpleNamespace(signal_collector=SignalCollector(store=store, application_id="app")),
        goals=SimpleNamespace(load_current_accepted_goal=lambda **_: goal),
        is_held_out=lambda task: held_out,
        publication=PatternPublication(
            publisher=publisher,
            min_support=2,
            max_contradictions=0,
            ngram_size=2,
            retention=timedelta(days=1),
            scan_limit=10,
            excluded_signal_ids=frozenset,
        ),
    )


async def _execute(
    loop: HostLearningLoop,
    goal: AcceptedGoal,
    *,
    resolution: str = DecisionResolution.ACCEPTED.value,
    state: TaskState = TaskState.COMPLETED,
) -> None:
    inner = _Execution(loop, goal, resolution=resolution, state=state)
    traces = SimpleNamespace(read_run=lambda run_id, tenant_id: object())
    task = Task(
        task_id=canonical_task_id_for_tests("hw-b"),
        tenant_id=_TENANT,
        user_id="user-1",
        message="reconcile",
        accepted_goal_ref=goal.revision_ref,
    )

    result = await loop.execution(inner, traces=traces).execute(task)

    assert result is inner.result


def test_nothing_configured_returns_the_host_objects_unchanged() -> None:
    loop = HostLearningLoop(tenant_id=_TENANT)
    planner, verifiers, execution = object(), object(), object()

    assert loop.planner(planner) is planner
    assert loop.observe(verifiers) is verifiers
    assert loop.execution(execution, traces=object()) is execution
    assert loop.recommender(qualification=object(), proposal_builder=object()) is None


@pytest.mark.asyncio
async def test_accepted_verified_outcome_feeds_and_publishes(store: SQLiteSignalStore) -> None:
    goal, publisher = _goal(), _Publisher()

    await _execute(_loop(store, goal, publisher), goal)

    assert len(store.list_signals(tenant_id=_TENANT, limit=10)) == 1
    assert len(publisher.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("resolution", "state", "held_out"),
    [
        (DecisionResolution.UNRESOLVED.value, TaskState.COMPLETED, False),
        (DecisionResolution.ACCEPTED.value, TaskState.FAILED, False),
        (DecisionResolution.ACCEPTED.value, TaskState.COMPLETED, True),
    ],
)
async def test_unaccepted_failed_or_held_out_run_feeds_nothing(
    store: SQLiteSignalStore, resolution: str, state: TaskState, held_out: bool
) -> None:
    goal, publisher = _goal(), _Publisher()

    await _execute(_loop(store, goal, publisher, held_out=held_out), goal, resolution=resolution, state=state)

    assert store.list_signals(tenant_id=_TENANT, limit=10) == []
    assert publisher.calls == []


@pytest.mark.asyncio
async def test_failure_in_learning_does_not_fail_the_run(store: SQLiteSignalStore) -> None:
    goal = _goal()

    await _execute(_loop(store, goal, _Publisher(error=OSError("memory down"))), goal)

    assert len(store.list_signals(tenant_id=_TENANT, limit=10)) == 1


def test_broken_experience_composition_keeps_the_host_planner() -> None:
    def broken(inner: object) -> object:
        raise ValueError("bad configuration")

    planner = object()

    assert HostLearningLoop(tenant_id=_TENANT, experience=broken).planner(planner) is planner
