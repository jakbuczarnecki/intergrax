# © Artur Czarnecki. All rights reserved.

"""
Let a host switch on the learning-loop pieces (IIS-W7-01..W7-04), each one by explicit opt-in.

Composition only. The verification results of a goal-bound run are observed through the
pipeline's own observer seam and read back once by the verified outcome feed; only a run whose
goal outcome the runtime accepted can feed anything, and only a fed outcome can publish a
pattern. Nothing here applies a recommendation or promotes a version (IIS-W7-06 stays
uncalled), and no failure of learning reaches the run.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta

from intergrax.applications._shared.adaptive_wiring import ApplicationAdaptiveWiring
from intergrax.applications._shared.optimization_recommendation_wiring import (
    OptimizationRecommender,
    StrategyQualification,
)
from intergrax.applications._shared.strategy_pattern_wiring import StrategyPatternPublisher
from intergrax.applications._shared.verified_outcome_feed_wiring import (
    VerifiedOutcomeFeedResult,
    wire_verified_outcome_feed,
)
from intergrax.contracts.agent_execution_result import AgentExecutionResult
from intergrax.contracts.decision_identity import DecisionExecutionLineage
from intergrax.contracts.decision_record import CandidateDecision
from intergrax.contracts.decision_resolution import DecisionResolution
from intergrax.contracts.decision_verification import VerificationResult
from intergrax.contracts.decision_verification_stage import VerificationStageRecord, VerificationStageRegistration
from intergrax.contracts.execution_identity import AttemptId, ExecutionId, RunId
from intergrax.contracts.goal_consumption import GOAL_COMPLETION_KEY, GOAL_OUTCOME_KEY
from intergrax.contracts.run_budget import RunBudget
from intergrax.contracts.run_trace_store import RunTraceReader
from intergrax.runtime.adaptive.proposal_builder import ProposalBuilder
from intergrax.runtime.decision_verification import VerificationPipeline
from intergrax.runtime.decision_verification_observability import VerificationObserver
from intergrax.runtime.execution.authority.goal_binding import AcceptedGoalSource
from intergrax.runtime.execution.host_task import HostTaskExecutionPort
from intergrax.runtime.long_running.models import TaskCheckpoint
from intergrax.runtime.metrics.export import RunMetricsExport, export_run_metrics
from intergrax.runtime.nexus.orchestration.goal_completion import (
    GoalCriterionVerifierResolver,
    GoalProjectionRequest,
    VerifiedGoalEvidence,
)
from intergrax.runtime.nexus.planning.nexus_planner_protocol import NexusTaskPlannerProtocol
from intergrax.runtime.task.task import Task, TaskResult, TaskState

_LOGGER = logging.getLogger(__name__)
# Memory bound for runs that verified but never returned through this loop; the oldest is dropped.
_MAX_PENDING_EXECUTIONS = 256


@dataclass(frozen=True, slots=True)
class PatternPublication:
    """How patterns are published after a fed outcome. Every limit is the caller's (U-07)."""

    publisher: StrategyPatternPublisher
    min_support: int
    max_contradictions: int
    ngram_size: int
    retention: timedelta
    scan_limit: int
    # Signals that must not support a pattern: revoked ones and held-out evidence.
    excluded_signal_ids: Callable[[], frozenset[str]]


class _EvidenceCapture:
    """Verification results by the execution they were produced in; not a store."""

    def __init__(self) -> None:
        self._pending: OrderedDict[DecisionExecutionLineage, list[VerificationResult]] = OrderedDict()

    def add(self, execution: DecisionExecutionLineage, result: VerificationResult) -> None:
        self._pending.setdefault(execution, []).append(result)
        while len(self._pending) > _MAX_PENDING_EXECUTIONS:
            self._pending.popitem(last=False)

    def take(self, execution: DecisionExecutionLineage) -> tuple[VerificationResult, ...]:
        return tuple(self._pending.pop(execution, ()))


class _CapturingObserver:
    """Records each completed verification and forwards every signal to the pipeline's observer."""

    def __init__(self, capture: _EvidenceCapture, inner: VerificationObserver[AgentExecutionResult] | None) -> None:
        self._capture = capture
        self._inner = inner

    def verification_started(self, candidate: CandidateDecision[AgentExecutionResult], *, stage_count: int) -> None:
        if self._inner is not None:
            self._inner.verification_started(candidate, stage_count=stage_count)

    def stage_completed(
        self,
        candidate: CandidateDecision[AgentExecutionResult],
        registration: VerificationStageRegistration[AgentExecutionResult],
        record: VerificationStageRecord,
    ) -> None:
        if self._inner is not None:
            self._inner.stage_completed(candidate, registration, record)

    def stage_unavailable(
        self,
        candidate: CandidateDecision[AgentExecutionResult],
        registration: VerificationStageRegistration[AgentExecutionResult],
        *,
        required: bool,
    ) -> None:
        if self._inner is not None:
            self._inner.stage_unavailable(candidate, registration, required=required)

    def probabilistic_skipped(
        self, candidate: CandidateDecision[AgentExecutionResult], *, skipped_stage_count: int
    ) -> None:
        if self._inner is not None:
            self._inner.probabilistic_skipped(candidate, skipped_stage_count=skipped_stage_count)

    def verification_completed(
        self,
        candidate: CandidateDecision[AgentExecutionResult],
        result: VerificationResult,
        *,
        executed_stage_count: int,
        challenged_stage_count: int,
    ) -> None:
        self._capture.add(candidate.identity.execution, result)
        if self._inner is not None:
            self._inner.verification_completed(
                candidate,
                result,
                executed_stage_count=executed_stage_count,
                challenged_stage_count=challenged_stage_count,
            )


@dataclass(frozen=True, slots=True)
class _CapturingVerifiers:
    inner: GoalCriterionVerifierResolver
    capture: _EvidenceCapture

    def resolve(self, verification_ref: str) -> VerificationPipeline[AgentExecutionResult] | None:
        pipeline = self.inner.resolve(verification_ref)
        if pipeline is None:
            return None
        return replace(pipeline, observer=_CapturingObserver(self.capture, pipeline.observer))


class HostLearningLoop:
    """One host's opted-in learning pieces; a piece that is not configured does not exist."""

    def __init__(
        self,
        *,
        tenant_id: str,
        adaptive: ApplicationAdaptiveWiring | None = None,
        goals: AcceptedGoalSource | None = None,
        is_held_out: Callable[[Task], bool] | None = None,
        publication: PatternPublication | None = None,
        experience: Callable[[NexusTaskPlannerProtocol], NexusTaskPlannerProtocol] | None = None,
        run_budget: RunBudget | None = None,
    ) -> None:
        """
        ``adaptive`` with signal collection switches the feed on and then needs ``goals`` and
        ``is_held_out``. ``experience`` wraps the host planner, normally with
        ``ExperienceAwarePlanner`` of the host's scope.
        """
        self._collector = None if adaptive is None else adaptive.signal_collector
        self._feed = None if adaptive is None else wire_verified_outcome_feed(adaptive, tenant_id=tenant_id)
        if self._feed is not None and (goals is None or is_held_out is None):
            raise ValueError("the verified outcome feed requires goals and is_held_out")
        if publication is not None and self._feed is None:
            raise ValueError("pattern publication requires the verified outcome feed")
        self._goals = goals
        self._is_held_out = is_held_out
        self._publication = publication
        self._experience = experience
        self._run_budget = run_budget
        self._capture = _EvidenceCapture()

    def planner(self, inner: NexusTaskPlannerProtocol) -> NexusTaskPlannerProtocol:
        if self._experience is None:
            return inner
        try:
            return self._experience(inner)
        except Exception:
            _LOGGER.exception("experience reuse could not be composed; planning without it")
            return inner

    def observe(self, verifiers: GoalCriterionVerifierResolver) -> GoalCriterionVerifierResolver:
        return verifiers if self._feed is None else _CapturingVerifiers(verifiers, self._capture)

    def execution(self, inner: HostTaskExecutionPort, *, traces: RunTraceReader) -> HostTaskExecutionPort:
        """The host execution that learns from each finished run; ``inner`` itself without a feed."""
        return inner if self._feed is None else _LearningExecution(inner, self, traces)

    def recommender(
        self, *, qualification: StrategyQualification, proposal_builder: ProposalBuilder
    ) -> OptimizationRecommender | None:
        """An explicit host call that only proposes; ``None`` without signal collection."""
        if self._collector is None:
            return None
        return OptimizationRecommender(
            signal_store=self._collector.store,
            qualification=qualification,
            proposal_builder=proposal_builder,
        )

    def learn(self, task: Task, result: TaskResult, *, traces: RunTraceReader) -> VerifiedOutcomeFeedResult | None:
        """Offer one finished run; ``None`` when nothing was offered. Never raises."""
        try:
            return self._learn(task, result, traces)
        except Exception:
            _LOGGER.exception("learning from task %s failed", task.task_id)
            return None

    def _learn(self, task: Task, result: TaskResult, traces: RunTraceReader) -> VerifiedOutcomeFeedResult | None:
        completion = result.metadata.get(GOAL_COMPLETION_KEY)
        if self._feed is None or not isinstance(completion, dict):
            return None
        execution = DecisionExecutionLineage(
            task_id=completion["task_id"],
            run_id=completion["run_id"],
            attempt_id=completion["attempt_id"],
            execution_id=completion["execution_id"],
        )
        # Taken for every run, so a refused one leaves nothing behind.
        records = self._capture.take(execution)
        goal_ref = task.accepted_goal_ref
        if (
            goal_ref is None
            or result.state is not TaskState.COMPLETED
            or result.metadata.get(GOAL_OUTCOME_KEY) != DecisionResolution.ACCEPTED.value
            or self._is_held_out(task)
        ):
            return None
        goal = self._goals.load_current_accepted_goal(tenant_id=task.tenant_id, goal_id=goal_ref.goal_id)
        if goal is None:
            return None
        outcome = self._feed.feed(
            task=task,
            result=result,
            goal_request=GoalProjectionRequest(
                goal=goal, goal_ref=goal.revision_ref, evidence=VerifiedGoalEvidence(records)
            ),
            execution=execution,
            run_metrics=_run_metrics(traces, task, result),
            run_budget=self._run_budget,
        )
        if outcome.signal_id is not None:
            self._publish()
        return outcome

    def _publish(self) -> None:
        publication = self._publication
        if publication is None:
            return
        _, refused = publication.publisher.publish(
            min_support=publication.min_support,
            max_contradictions=publication.max_contradictions,
            ngram_size=publication.ngram_size,
            retention=publication.retention,
            scan_limit=publication.scan_limit,
            revoked_signal_ids=publication.excluded_signal_ids(),
            at=datetime.now(UTC),
        )
        if refused:
            _LOGGER.info("strategy patterns refused: %s", refused)


def _run_metrics(traces: RunTraceReader, task: Task, result: TaskResult) -> RunMetricsExport | None:
    """``None`` when the trace cannot be read, which the feed refuses as unmeasured."""
    try:
        return export_run_metrics(traces.read_run(result.run_id, task.tenant_id), agent_id=result.agent_id)
    except Exception:
        _LOGGER.warning("run metrics of task %s are unavailable", task.task_id, exc_info=True)
        return None


@dataclass(frozen=True, slots=True)
class _LearningExecution:
    """``HostTaskExecutionPort`` that returns exactly what the wrapped execution returned."""

    inner: HostTaskExecutionPort
    loop: HostLearningLoop
    traces: RunTraceReader

    async def execute(
        self,
        task: Task,
        *,
        run_id: RunId | None = None,
        attempt_id: AttemptId | None = None,
        execution_id: ExecutionId | None = None,
        resume_checkpoint: TaskCheckpoint | None = None,
        restore_existing_execution: bool = False,
    ) -> TaskResult:
        result = await self.inner.execute(
            task,
            run_id=run_id,
            attempt_id=attempt_id,
            execution_id=execution_id,
            resume_checkpoint=resume_checkpoint,
            restore_existing_execution=restore_existing_execution,
        )
        self.loop.learn(task, result, traces=self.traces)
        return result
