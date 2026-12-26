# © Artur Czarnecki. All rights reserved.

"""IIS-W7-01: only an independently verified outcome becomes AHI advisory input, once."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pytest
from intergrax.applications._shared.verified_outcome_feed_wiring import FeedRefusal, VerifiedOutcomeFeed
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
    GoalProjectionRequest,
    VerifiedGoalEvidence,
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


@dataclass(frozen=True, slots=True)
class _Oracle:
    verifier_id: DomainVerifierId = DomainVerifierId("totals-oracle")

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


class _BrokenStore(SQLiteSignalStore):
    def append(self, signal: object) -> None:
        raise OSError("intake unavailable")


@dataclass(frozen=True, slots=True)
class _Run:
    task: Task
    result: TaskResult
    goal_request: GoalProjectionRequest
    execution: DecisionExecutionLineage
    metrics: RunMetricsExport

    def feed(self, feed: VerifiedOutcomeFeed, **overrides: object):
        arguments: dict[str, object] = {
            "task": self.task,
            "result": self.result,
            "goal_request": self.goal_request,
            "execution": self.execution,
            "run_metrics": self.metrics,
        }
        arguments.update(overrides)
        return feed.feed(**arguments)


async def _run(*, agent_id: str = "producer") -> _Run:
    goal = AcceptedGoal(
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
    execution = DecisionExecutionLineage(
        task_id=canonical_task_id_for_tests("w7-01"),
        run_id=canonical_run_id_for_tests("w7-01"),
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
    )
    artifact = GoalCriterionArtifact(
        criterion_id=_KEY,
        execution=execution,
        plan_id="plan-1",
        result=AgentExecutionResult(
            agent_id=agent_id,
            run_id=execution.run_id,
            status=AgentExecutionStatus.COMPLETED,
            summary="all totals match",
        ),
    )
    evidence = await verify_goal_criteria(
        goal=goal,
        goal_ref=goal.revision_ref,
        current_goal_ref=goal.revision_ref,
        tenant_id=_TENANT,
        execution=execution,
        current_plan_id="plan-1",
        artifacts=[artifact],
        verifiers=_Verifiers(),
    )
    task = Task(
        task_id=execution.task_id,
        tenant_id=_TENANT,
        user_id="user-1",
        message="reconcile",
        accepted_goal_ref=goal.revision_ref,
    )
    return _Run(
        task=task,
        result=TaskResult(
            task_id=task.task_id,
            run_id=execution.run_id,
            state=TaskState.COMPLETED,
            agent_id=agent_id,
            authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
        ),
        goal_request=GoalProjectionRequest(goal=goal, goal_ref=goal.revision_ref, evidence=evidence),
        execution=execution,
        metrics=RunMetricsExport(
            run_id=execution.run_id,
            tenant_id=_TENANT,
            agent_id=agent_id,
            duration_ms=12,
            event_count=3,
            cost=0.02,
            total_tokens=40,
            behavioral=ExecutionMetrics(
                step_count=1,
                total_llm_calls=1,
                total_tool_calls=0,
                total_artifacts=0,
                total_tokens=40,
                duration=0.012,
                tool_steps_ratio=0.0,
                llm_steps_ratio=1.0,
            ),
        ),
    )


def _feed(tmp_path: Path, *, tenant_id: str = _TENANT) -> tuple[VerifiedOutcomeFeed, SQLiteSignalStore]:
    store = SQLiteSignalStore(db_path=tmp_path / "signals.db")
    return VerifiedOutcomeFeed(SignalCollector(store, application_id="app"), tenant_id=tenant_id), store


@pytest.mark.asyncio
async def test_a_verified_outcome_is_one_scoped_signal_with_provenance(tmp_path: Path) -> None:
    run = await _run()
    feed, store = _feed(tmp_path)

    outcome = run.feed(feed)

    (signal,) = store.list_signals(tenant_id=_TENANT)
    assert outcome.refusal is None
    assert outcome.signal_id == signal.signal_id
    assert (signal.run_id, signal.total_tokens) == (run.execution.run_id, 40)
    assert outcome.provenance is not None
    assert outcome.provenance.execution_id == run.execution.execution_id
    assert outcome.provenance.evidence_refs
    assert outcome.provenance.plan_revision is None


@pytest.mark.asyncio
async def test_a_resumed_run_does_not_feed_the_outcome_again(tmp_path: Path) -> None:
    run = await _run()
    feed, store = _feed(tmp_path)
    run.feed(feed)

    again = run.feed(_feed(tmp_path)[0])

    assert again.refusal is FeedRefusal.ALREADY_FED
    assert len(store.list_signals()) == 1


@pytest.mark.asyncio
async def test_unverified_incomplete_and_self_verified_outcomes_are_refused(tmp_path: Path) -> None:
    run = await _run()
    self_verified = await _run(agent_id="totals-oracle")
    feed, store = _feed(tmp_path)
    no_evidence = GoalProjectionRequest(
        goal=run.goal_request.goal,
        goal_ref=run.goal_request.goal_ref,
        evidence=VerifiedGoalEvidence(()),
    )
    failed = run.result.model_copy(update={"state": TaskState.FAILED})

    assert run.feed(feed, goal_request=no_evidence).refusal is FeedRefusal.UNVERIFIED
    assert run.feed(feed, result=failed).refusal is FeedRefusal.INCOMPLETE
    assert self_verified.feed(feed).refusal is FeedRefusal.SELF_VERIFIED
    assert store.list_signals() == []


@pytest.mark.asyncio
async def test_an_outcome_of_a_replaced_goal_is_revoked(tmp_path: Path) -> None:
    run = await _run()
    other = await _run()
    feed, store = _feed(tmp_path)

    assert run.feed(feed, task=other.task).refusal is FeedRefusal.REVOKED
    assert store.list_signals() == []


@pytest.mark.asyncio
async def test_cross_tenant_signals_are_refused(tmp_path: Path) -> None:
    run = await _run()
    foreign_metrics = RunMetricsExport(
        run_id=run.execution.run_id, tenant_id="tenant-2", agent_id=None, duration_ms=1, event_count=0
    )

    assert run.feed(_feed(tmp_path, tenant_id="tenant-2")[0]).refusal is FeedRefusal.CROSS_TENANT
    feed, store = _feed(tmp_path)
    assert run.feed(feed, run_metrics=foreign_metrics).refusal is FeedRefusal.CROSS_TENANT
    assert store.list_signals() == []


@pytest.mark.asyncio
async def test_unknown_measurements_are_not_stored_as_zero(tmp_path: Path) -> None:
    run = await _run()
    feed, store = _feed(tmp_path)

    assert run.feed(feed, run_metrics=None).refusal is FeedRefusal.MEASUREMENTS_UNKNOWN
    assert store.list_signals() == []


@pytest.mark.asyncio
async def test_a_failing_intake_is_reported_and_leaves_the_result(tmp_path: Path) -> None:
    run = await _run()
    store = _BrokenStore(db_path=tmp_path / "signals.db")
    before = run.result.model_dump(mode="json")

    outcome = run.feed(VerifiedOutcomeFeed(SignalCollector(store), tenant_id=_TENANT))

    assert outcome.refusal is FeedRefusal.INTAKE_FAILED
    assert run.result.model_dump(mode="json") == before
