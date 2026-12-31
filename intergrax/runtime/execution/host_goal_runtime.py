# © Artur Czarnecki. All rights reserved.

"""What a host composes around the engine's accepted-goal runtime."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Protocol, runtime_checkable

from intergrax.contracts.accepted_goal import AcceptedGoal
from intergrax.contracts.agent_execution_result import AgentExecutionResult
from intergrax.contracts.decision_identity import DecisionExecutionLineage
from intergrax.contracts.decision_record import CandidateDecision
from intergrax.contracts.decision_verification import VerificationResult
from intergrax.contracts.decision_verification_stage import VerificationStageRecord, VerificationStageRegistration
from intergrax.runtime.decision_verification import VerificationPipeline
from intergrax.runtime.decision_verification_observability import VerificationObserver
from intergrax.runtime.execution.authority.goal_binding import AcceptedGoalSource
from intergrax.runtime.execution.decision_finalization_persistence import DecisionFinalizationPersistence
from intergrax.runtime.nexus.orchestration.goal_completion import (
    GoalCriterionVerifierResolver,
    GoalProjectionRequest,
    VerifiedGoalEvidence,
)

# Memory bound for runs that verified but never returned through this loop; the oldest is dropped.
_MAX_PENDING_EXECUTIONS = 256

# The verifier resolver a host hands to the goal runtime.
type GoalVerifiers = GoalCriterionVerifierResolver


@runtime_checkable
class GoalRuntimeHost(Protocol):
    """An orchestration backend that can run accepted goals."""

    def apply_goal_runtime(
        self,
        *,
        source: AcceptedGoalSource,
        verifiers: GoalVerifiers | None = None,
        finalization: DecisionFinalizationPersistence | None = None,
    ) -> None: ...


class _ExecutionResults:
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

    def __init__(self, capture: _ExecutionResults, inner: VerificationObserver[AgentExecutionResult] | None) -> None:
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
    capture: _ExecutionResults

    def resolve(self, verification_ref: str) -> VerificationPipeline[AgentExecutionResult] | None:
        pipeline = self.inner.resolve(verification_ref)
        if pipeline is None:
            return None
        return replace(pipeline, observer=_CapturingObserver(self.capture, pipeline.observer))


class GoalVerificationCapture:
    """Keeps each run's verification results, by wrapping the verifiers the goal runtime resolves."""

    def __init__(self) -> None:
        self._results = _ExecutionResults()

    def observe(self, verifiers: GoalVerifiers) -> GoalVerifiers:
        return _CapturingVerifiers(verifiers, self._results)

    def take(self, execution: DecisionExecutionLineage) -> tuple[VerificationResult, ...]:
        return self._results.take(execution)


def verified_goal_request(goal: AcceptedGoal, records: Sequence[VerificationResult]) -> GoalProjectionRequest:
    """The projection request of a goal over the verification results observed in its run."""
    return GoalProjectionRequest(goal=goal, goal_ref=goal.revision_ref, evidence=VerifiedGoalEvidence(tuple(records)))
