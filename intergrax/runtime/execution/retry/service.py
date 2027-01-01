# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Canonical execution-attempt retry orchestration (NPSC-5E/R1)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from intergrax.contracts.attempt_lifecycle import (
    AttemptLifecycleError,
    AttemptTransitionReason,
)
from intergrax.contracts.autonomous_work.obstacle_recovery import RecoveryStrategy
from intergrax.contracts.child_execution_context_inheritance import ChildExecutionContextInheritancePort
from intergrax.contracts.execution_continuation import ExecutionContinuationIdentity
from intergrax.contracts.execution_identity import (
    AttemptId,
    RunId,
    TaskId,
    peek_active_execution_id,
    peek_active_execution_identity,
    peek_active_parent_execution_id,
    rebind_active_attempt_for_retry,
)
from intergrax.contracts.execution_lineage import (
    ExecutionLineageAttemptClosureKind,
    ExecutionLineagePersistence,
)
from intergrax.contracts.execution_reliability.failure_classification_contract import (
    ExecutionFailureContext,
)
from intergrax.contracts.execution_retry import (
    BackoffPolicyConfig,
    ExecutionFailureClassification,
    ExecutionFailureKind,
    ExecutionRecoverySelection,
    ExecutionRetryAction,
    ExecutionRetryEligibilityRequest,
    ExecutionRetryEligibilityResult,
    ObstacleClass,
    ObstacleDisposition,
    ObstacleRecoverability,
    ObstacleUncertainty,
)
from intergrax.contracts.progress_verdict import ProgressAction, ProgressVerdict
from intergrax.contracts.resilience_policy import FailureClass, ResiliencePolicy
from intergrax.runtime.execution.active_execution_budget import peek_active_execution_budget
from intergrax.runtime.execution.active_execution_continuation_store import (
    peek_active_execution_continuation_state_store,
)
from intergrax.runtime.execution.attempt_lifecycle.durability_policy import (
    DURABLE_ATTEMPT_LIFECYCLE_REQUIRED_MSG,
)
from intergrax.runtime.execution.attempt_lifecycle.service import (
    AttemptLifecycleService,
)
from intergrax.runtime.execution.authority.goal_binding import peek_active_goal_binding
from intergrax.runtime.execution.continuation.progress_gate import load_pending_for_execution_progress
from intergrax.runtime.execution.lineage.seal import seal_lineage_attempt
from intergrax.runtime.execution.reliability.default_failure_classifier import (
    default_execution_failure_classifier,
    obstacle_disposition,
    resolve_obstacle,
)
from intergrax.runtime.execution.retry.backoff import (
    backoff_config_from_resilience_policy,
    compute_backoff_delay,
)
from intergrax.runtime.execution.retry.policy import (
    evaluate_execution_retry_eligibility,
)
from intergrax.runtime.execution.retry.root_attempt import open_retry_attempt_root_execution

_DENIALS = frozenset(
    {
        ExecutionFailureKind.GOVERNANCE_DENIED,
        ExecutionFailureKind.AUTHORITY_DENIED,
        ExecutionFailureKind.TRUST_DENIED,
    }
)
_CONSIDERED = (
    RecoveryStrategy.RETRY,
    RecoveryStrategy.REPLAN,
    RecoveryStrategy.WAIT,
    RecoveryStrategy.ESCALATE,
    RecoveryStrategy.STOP,
)
# Dimensions without which no further attempt can do any work.
_BUDGET_DIMENSIONS = ("max_total_tokens", "max_llm_calls", "max_wall_time_seconds")


def classify_retry_failure(
    *,
    reason: str,
    failure_class: FailureClass | None = None,
    signal: Enum | BaseException | None = None,
    timeout: bool = False,
    policy_blocked: bool = False,
    has_unknown_side_effect: bool = False,
) -> ExecutionFailureClassification:
    """Retry projection of one failure: the canonical classifier plus the obstacle routing."""
    obstacle = None if signal is None else resolve_obstacle(signal)
    safe_stop = None if obstacle is None else obstacle.safe_stop
    context = ExecutionFailureContext(
        reason=reason,
        failure_class=failure_class,
        timeout=timeout,
        policy_blocked=policy_blocked or safe_stop in _DENIALS,
        resource_exhausted=safe_stop is ExecutionFailureKind.BUDGET_EXHAUSTED,
        dependency_unavailable=obstacle is not None
        and obstacle.recoverability is ObstacleRecoverability.OWNER_BOUNDED_RECOVERY
        and obstacle.uncertainty is ObstacleUncertainty.TRANSIENT,
        has_unknown_side_effect=has_unknown_side_effect
        or (obstacle is not None and obstacle.recoverability is ObstacleRecoverability.RECONCILE_BEFORE_ANY_ACTION),
    )
    projection = default_execution_failure_classifier().classify(context).retry_projection
    if projection is None:
        raise RuntimeError("failure classifier returned no retry projection")
    return projection


def _exhausted_budget_dimensions() -> tuple[str, ...]:
    """Read the existing ledger of the active execution; never allocates or raises a limit."""
    state = peek_active_execution_budget()
    if state is None:
        return ()
    if state.reservation_allowance is None:
        remaining = state.ledger.snapshot_root_available()
    else:
        remaining = state.ledger.snapshot_reservation_remaining(state.execution_id)
    exhausted = []
    for name, value in zip(
        _BUDGET_DIMENSIONS,
        (remaining.max_total_tokens, remaining.max_llm_calls, remaining.max_wall_time_seconds),
        strict=True,
    ):
        if value is not None and value <= 0:
            exhausted.append(name)
    if state.ledger.cost_admission_error(state.execution_id) is not None:
        exhausted.append("cost")
    return tuple(exhausted)


def _obstacle_for(
    classification: ExecutionFailureClassification,
    *,
    signal: Enum | BaseException | None,
    budget_exhausted: bool,
    progress: ProgressVerdict | None,
) -> ObstacleDisposition | None:
    if signal is not None:
        return resolve_obstacle(signal)
    if classification.has_unknown_side_effect:
        return obstacle_disposition(ObstacleClass.UNCERTAIN_EXTERNAL_EFFECT)
    if budget_exhausted or classification.kind is ExecutionFailureKind.BUDGET_EXHAUSTED:
        return obstacle_disposition(ObstacleClass.EXHAUSTED_BUDGET)
    if progress is not None and progress.kind is not None:
        return resolve_obstacle(progress.kind)
    return None


def select_execution_recovery(
    request: ExecutionRetryEligibilityRequest,
    *,
    signal: Enum | BaseException | None = None,
    progress: ProgressVerdict | None = None,
    identical_failure: bool = False,
) -> ExecutionRecoverySelection:
    """Choose an authorized recovery strategy; only ``RETRY`` lets an attempt repeat.

    Compensation is never chosen here: it stays with the execution-reliability authorization.
    """
    classification = request.classification
    budget = _exhausted_budget_dimensions()
    obstacle = _obstacle_for(classification, signal=signal, budget_exhausted=bool(budget), progress=progress)
    eligibility = evaluate_execution_retry_eligibility(request)
    safe_stop = None if obstacle is None else obstacle.safe_stop
    recoverability = None if obstacle is None else obstacle.recoverability

    if classification.kind in _DENIALS or safe_stop in _DENIALS:
        chosen = RecoveryStrategy.STOP
        why = "denied: stays denied, no other identity, tool or agent"
    elif request.cancelled or request.terminal_outcome is not None:
        chosen, why = RecoveryStrategy.STOP, "cancelled_or_terminal"
    elif budget or ExecutionFailureKind.BUDGET_EXHAUSTED in (classification.kind, safe_stop):
        chosen, why = RecoveryStrategy.STOP, "budget_exhausted: a limit is never raised"
    elif classification.has_unknown_side_effect:
        chosen, why = RecoveryStrategy.WAIT, "reconcile_first: external effect unknown"
    elif progress is not None and progress.action is not ProgressAction.CONTINUE:
        chosen = RecoveryStrategy.REPLAN if progress.action is ProgressAction.ALTERNATIVE else RecoveryStrategy.STOP
        why = progress.reason or "non_progress"
    elif recoverability is ObstacleRecoverability.RECONCILE_BEFORE_ANY_ACTION:
        chosen, why = RecoveryStrategy.WAIT, "reconcile_first: owner state unsettled"
    elif recoverability is ObstacleRecoverability.NOT_RECOVERABLE:
        chosen, why = RecoveryStrategy.STOP, "obstacle_not_recoverable"
    else:
        blocked = None
        if eligibility.action is not ExecutionRetryAction.RETRY:
            blocked = eligibility.reason
        elif identical_failure:
            blocked = "identical_retry_without_changed_condition"
        elif obstacle is not None and obstacle.uncertainty is ObstacleUncertainty.TERMINAL:
            blocked = "identical_retry_cannot_clear_this_obstacle"
        if blocked is None:
            chosen, why = RecoveryStrategy.RETRY, "bounded_retry_available"
        elif blocked == "max_attempts_exhausted":
            chosen = RecoveryStrategy.STOP if obstacle is None else RecoveryStrategy.ESCALATE
            why = blocked
        elif identical_failure or obstacle is not None:
            chosen, why = RecoveryStrategy.REPLAN, blocked
        else:
            chosen, why = RecoveryStrategy.STOP, blocked

    evidence = [
        f"reason={classification.reason}",
        f"kind={classification.kind.value}",
        f"attempt={request.attempt_number}/{request.max_attempts}",
    ]
    if obstacle is not None:
        evidence.append(f"owner={obstacle.owner.value}; required_evidence={obstacle.evidence}")
    if budget:
        evidence.append(f"exhausted_budget={','.join(budget)}")
    return ExecutionRecoverySelection(
        obstacle=obstacle,
        classification=classification,
        chosen=chosen,
        refused=tuple((strategy, why) for strategy in _CONSIDERED if strategy is not chosen),
        evidence=tuple(evidence),
    )


@dataclass(frozen=True, slots=True)
class ExecutionAttemptRetryTransitionResult:
    """Successful canonical attempt retry transition."""

    run_id: RunId
    previous_attempt_id: AttemptId
    active_attempt_id: AttemptId
    generation: int
    eligibility: ExecutionRetryEligibilityResult


class ExecutionAttemptRetryService:
    """
    Canonical execution-attempt retry authority seam.

    Policy answers MAY retry; AttemptLifecycleService performs attempt transition.
    """

    __slots__ = ("_attempt_lifecycle", "_lineage_persistence", "_production_mode")

    def __init__(
        self,
        attempt_lifecycle: AttemptLifecycleService,
        *,
        lineage_persistence: ExecutionLineagePersistence | None = None,
        production_mode: bool = False,
    ) -> None:
        self._attempt_lifecycle = attempt_lifecycle
        self._lineage_persistence = lineage_persistence
        self._production_mode = production_mode

    def evaluate_eligibility(
        self,
        request: ExecutionRetryEligibilityRequest,
    ) -> ExecutionRetryEligibilityResult:
        return evaluate_execution_retry_eligibility(request)

    def select_recovery(
        self,
        request: ExecutionRetryEligibilityRequest,
        *,
        signal: Enum | BaseException | None = None,
        progress: ProgressVerdict | None = None,
        identical_failure: bool = False,
    ) -> ExecutionRecoverySelection:
        return select_execution_recovery(
            request,
            signal=signal,
            progress=progress,
            identical_failure=identical_failure,
        )

    def compute_backoff(
        self,
        *,
        attempt_number: int,
        resilience_policy: ResiliencePolicy | None = None,
        config: BackoffPolicyConfig | None = None,
        retry_after_seconds: float | None = None,
    ) -> float:
        resolved = config or (
            backoff_config_from_resilience_policy(resilience_policy)
            if resilience_policy is not None
            else BackoffPolicyConfig()
        )
        return compute_backoff_delay(
            attempt_number=attempt_number,
            config=resolved,
            retry_after_seconds=retry_after_seconds,
        )

    def transition_for_retry(
        self,
        *,
        tenant_id: str,
        task_id: TaskId,
        run_id: RunId,
        expected_attempt_id: AttemptId,
        request: ExecutionRetryEligibilityRequest,
        signal: Enum | BaseException | None = None,
        progress: ProgressVerdict | None = None,
        identical_failure: bool = False,
        context_inheritance: ChildExecutionContextInheritancePort | None = None,
    ) -> ExecutionAttemptRetryTransitionResult | None:
        selection = self.select_recovery(
            request,
            signal=signal,
            progress=progress,
            identical_failure=identical_failure,
        )
        if selection.chosen is not RecoveryStrategy.RETRY:
            return None
        eligibility = self.evaluate_eligibility(request)

        if self._production_mode:
            self._attempt_lifecycle.require_durable()

        previous_execution_id = peek_active_execution_id()
        # A goal binding and a parent edge name the execution id. Nothing re-establishes either for a
        # new one, so such an execution is not retried in place.
        if previous_execution_id is not None and (
            peek_active_goal_binding() is not None or peek_active_parent_execution_id() is not None
        ):
            return None

        # A pending pause names the previous root; a new root would run past it.
        store = peek_active_execution_continuation_state_store()
        if (
            store is not None
            and previous_execution_id is not None
            and load_pending_for_execution_progress(
                store=store,
                identity=ExecutionContinuationIdentity(
                    task_id=task_id,
                    run_id=run_id,
                    attempt_id=expected_attempt_id,
                    execution_id=previous_execution_id,
                ),
            )
            is not None
        ):
            return None

        try:
            transition = self._attempt_lifecycle.transition_to_next_attempt(
                tenant_id=tenant_id,
                run_id=run_id,
                expected_attempt_id=expected_attempt_id,
                reason=AttemptTransitionReason.RETRY,
            )
        except AttemptLifecycleError as exc:
            if str(exc) == DURABLE_ATTEMPT_LIFECYCLE_REQUIRED_MSG:
                raise
            return None
        except Exception:
            return None

        if self._lineage_persistence is not None:
            seal_lineage_attempt(
                self._lineage_persistence,
                tenant_id=tenant_id,
                task_id=task_id,
                run_id=run_id,
                attempt_id=expected_attempt_id,
                closure_kind=ExecutionLineageAttemptClosureKind.RETRY_SUPERSEDED,
            )

        if peek_active_execution_identity() is not None:
            rebound = rebind_active_attempt_for_retry(
                run_id=transition.run_id,
                attempt_id=transition.active_attempt_id,
            )
            if rebound != transition.active_attempt_id:
                return None
            if previous_execution_id is not None:
                open_retry_attempt_root_execution(
                    run_id=transition.run_id,
                    attempt_id=transition.active_attempt_id,
                    task_id=task_id,
                    previous_execution_id=previous_execution_id,
                    context_inheritance=context_inheritance,
                )

        return ExecutionAttemptRetryTransitionResult(
            run_id=transition.run_id,
            previous_attempt_id=transition.previous_attempt_id,
            active_attempt_id=transition.active_attempt_id,
            generation=transition.generation,
            eligibility=eligibility,
        )
