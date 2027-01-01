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
from collections.abc import Callable
from dataclasses import dataclass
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
from intergrax.contracts.decision_identity import DecisionExecutionLineage
from intergrax.contracts.decision_resolution import DecisionResolution
from intergrax.contracts.execution_identity import AttemptId, ExecutionId, RunId
from intergrax.contracts.goal_consumption import GOAL_COMPLETION_KEY, GOAL_OUTCOME_KEY
from intergrax.contracts.run_budget import RunBudget
from intergrax.contracts.run_trace_store import RunTraceReader
from intergrax.runtime.adaptive.proposal_builder import ProposalBuilder
from intergrax.runtime.execution.authority.goal_binding import AcceptedGoalSource
from intergrax.runtime.execution.experience_aware_planner import HostTaskPlanner
from intergrax.runtime.execution.host_goal_runtime import (
    GoalVerificationCapture,
    GoalVerifiers,
    verified_goal_request,
)
from intergrax.runtime.execution.host_task import HostTaskExecutionPort
from intergrax.runtime.execution.verified_outcome_feed import VerifiedOutcomeFeed
from intergrax.runtime.long_running.models import TaskCheckpoint
from intergrax.runtime.metrics.export import RunMetricsExport, export_run_metrics
from intergrax.runtime.task.task import Task, TaskResult, TaskState

_LOGGER = logging.getLogger(__name__)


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


@dataclass(frozen=True, slots=True)
class _OutcomeFeeding:
    """The verified outcome feed with the inputs it cannot run without."""

    feed: VerifiedOutcomeFeed
    goals: AcceptedGoalSource
    is_held_out: Callable[[Task], bool]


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
        experience: Callable[[HostTaskPlanner], HostTaskPlanner] | None = None,
        run_budget: RunBudget | None = None,
    ) -> None:
        """
        ``adaptive`` with signal collection switches the feed on and then needs ``goals`` and
        ``is_held_out``. ``experience`` wraps the host planner, normally with
        ``ExperienceAwarePlanner`` of the host's scope.
        """
        self._collector = None if adaptive is None else adaptive.signal_collector
        feed = None if adaptive is None else wire_verified_outcome_feed(adaptive, tenant_id=tenant_id)
        self._feeding: _OutcomeFeeding | None = None
        if feed is not None:
            if goals is None or is_held_out is None:
                raise ValueError("the verified outcome feed requires goals and is_held_out")
            self._feeding = _OutcomeFeeding(feed=feed, goals=goals, is_held_out=is_held_out)
        if publication is not None and self._feeding is None:
            raise ValueError("pattern publication requires the verified outcome feed")
        self._publication = publication
        self._experience = experience
        self._run_budget = run_budget
        self._capture = GoalVerificationCapture()

    def planner(self, inner: HostTaskPlanner) -> HostTaskPlanner:
        if self._experience is None:
            return inner
        try:
            return self._experience(inner)
        except Exception:
            _LOGGER.exception("experience reuse could not be composed; planning without it")
            return inner

    def observe(self, verifiers: GoalVerifiers) -> GoalVerifiers:
        return verifiers if self._feeding is None else self._capture.observe(verifiers)

    def execution(self, inner: HostTaskExecutionPort, *, traces: RunTraceReader) -> HostTaskExecutionPort:
        """The host execution that learns from each finished run; ``inner`` itself without a feed."""
        return inner if self._feeding is None else _LearningExecution(inner, self, traces)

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
        feeding = self._feeding
        if feeding is None or not isinstance(completion, dict):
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
            or feeding.is_held_out(task)
        ):
            return None
        goal = feeding.goals.load_current_accepted_goal(tenant_id=task.tenant_id, goal_id=goal_ref.goal_id)
        if goal is None:
            return None
        outcome = feeding.feed.feed(
            task=task,
            result=result,
            goal_request=verified_goal_request(goal, records),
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
    if result.run_id is None:
        return None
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
