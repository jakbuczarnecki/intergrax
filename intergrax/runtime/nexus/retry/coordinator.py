# © Artur Czarnecki. All rights reserved.
# Intergrax framework — proprietary and confidential.

"""Retry facade for run-level and graph-level retries (Phase Q+-N.3, §31.1)."""

from __future__ import annotations

from dataclasses import dataclass

from intergrax.contracts.autonomous_work.obstacle_recovery import RecoveryStrategy
from intergrax.contracts.execution_identity import AttemptId, RunId
from intergrax.contracts.execution_phase import ExecutionPhase
from intergrax.contracts.execution_retry import ExecutionRecoverySelection, ExecutionRetryEligibilityRequest
from intergrax.contracts.progress_verdict import ProgressVerdict
from intergrax.contracts.resilience_policy import FailureClass
from intergrax.runtime.events.runtime_event import RuntimeEvent, RuntimeEventType
from intergrax.runtime.events.trace_bridge import runtime_event_from_task_state
from intergrax.runtime.execution.retry.service import classify_retry_failure, select_execution_recovery
from intergrax.runtime.nexus.errors.error_codes import RuntimeErrorCode
from intergrax.runtime.nexus.retry.retry_types import RetryRecord
from intergrax.runtime.task.task import Task

_POLICY_CODES = frozenset({RuntimeErrorCode.POLICY_ERROR, RuntimeErrorCode.PERMISSION_ERROR})
_FAILURE_CLASS_BY_CODE = {
    RuntimeErrorCode.USER_ERROR: FailureClass.USER_ERROR,
    RuntimeErrorCode.POLICY_ERROR: FailureClass.POLICY_ERROR,
    RuntimeErrorCode.PERMISSION_ERROR: FailureClass.POLICY_ERROR,
    RuntimeErrorCode.DEPENDENCY_ERROR: FailureClass.DEPENDENCY_ERROR,
    RuntimeErrorCode.QUALITY_ERROR: FailureClass.QUALITY_ERROR,
    RuntimeErrorCode.VALIDATION_ERROR: FailureClass.QUALITY_ERROR,
}


@dataclass(frozen=True, slots=True)
class RetryCoordinator:
    """Unifies run retry policy checks and ``RETRY_SCHEDULED`` runtime events."""

    max_run_retries: int
    retry_run_on: frozenset[RuntimeErrorCode]

    def should_retry_run(
        self,
        *,
        attempt: int,
        error_code: RuntimeErrorCode,
    ) -> bool:
        if error_code not in self.retry_run_on or attempt >= self.max_run_retries:
            return False
        selection = self.select_run_recovery(attempt=attempt, error_code=error_code)
        return selection.chosen is RecoveryStrategy.RETRY

    def select_run_recovery(
        self,
        *,
        attempt: int,
        error_code: RuntimeErrorCode,
        failure_class: FailureClass | None = None,
        policy_blocked: bool = False,
        has_unknown_side_effect: bool = False,
        failure: str = "",
        previous_failure: str | None = None,
        progress: ProgressVerdict | None = None,
    ) -> ExecutionRecoverySelection:
        """Recovery choice for a failed run; ``failure`` fingerprints what failed this time."""
        signal = error_code if error_code is RuntimeErrorCode.STALLED else None
        classification = classify_retry_failure(
            reason=error_code.value,
            failure_class=failure_class or _FAILURE_CLASS_BY_CODE.get(error_code, FailureClass.RUNTIME_ERROR),
            signal=signal,
            timeout=error_code is RuntimeErrorCode.TIMEOUT,
            policy_blocked=policy_blocked or error_code in _POLICY_CODES,
            has_unknown_side_effect=has_unknown_side_effect,
        )
        return select_execution_recovery(
            ExecutionRetryEligibilityRequest(
                classification=classification,
                attempt_number=attempt + 1,
                max_attempts=self.max_run_retries + 1,
            ),
            signal=signal,
            progress=progress,
            identical_failure=previous_failure is not None and previous_failure == failure,
        )

    @staticmethod
    def build_scheduled_event(
        task: Task,
        *,
        run_id: RunId,
        attempt_id: AttemptId,
        attempt: int,
        max_retries: int,
        reason: str,
        scope: str,
        alternate_agent_id: str | None = None,
    ) -> RuntimeEvent:
        return runtime_event_from_task_state(
            task,
            run_id=run_id,
            attempt_id=attempt_id,
            message=f"retry scheduled ({scope}): {reason}",
        ).model_copy(
            update={
                "event_type": RuntimeEventType.RETRY_SCHEDULED,
                "phase": ExecutionPhase.RETRY_HANDLING,
                "payload": {
                    "scope": scope,
                    "attempt": attempt,
                    "max_retries": max_retries,
                    "reason": reason,
                    "alternate_agent_id": alternate_agent_id,
                },
            }
        )

    @staticmethod
    def build_started_event(
        task: Task,
        *,
        run_id: RunId,
        attempt_id: AttemptId,
        scope: str,
        retry_ordinal: int,
        reason: str = "",
    ) -> RuntimeEvent:
        return runtime_event_from_task_state(
            task,
            run_id=run_id,
            attempt_id=attempt_id,
            message=f"retry started ({scope})",
        ).model_copy(
            update={
                "event_type": RuntimeEventType.RETRY_STARTED,
                "phase": ExecutionPhase.RETRY_HANDLING,
                "payload": {
                    "scope": scope,
                    "retry_ordinal": retry_ordinal,
                    "reason": reason,
                },
            }
        )

    def scheduled_event_for_run_retry(
        self,
        task: Task,
        *,
        run_id: RunId,
        attempt_id: AttemptId,
        attempt: int,
        error_code: RuntimeErrorCode,
    ) -> RuntimeEvent:
        return self.build_scheduled_event(
            task,
            run_id=run_id,
            attempt_id=attempt_id,
            attempt=attempt,
            max_retries=self.max_run_retries,
            reason=error_code.value,
            scope="run",
        )

    def scheduled_event_for_agent_retry(
        self,
        task: Task,
        *,
        run_id: RunId,
        attempt_id: AttemptId,
        record: RetryRecord,
    ) -> RuntimeEvent:
        return self.build_scheduled_event(
            task,
            run_id=run_id,
            attempt_id=attempt_id,
            attempt=record.attempt,
            max_retries=0,
            reason=record.reason,
            scope="agent",
            alternate_agent_id=record.alternate_agent_id,
        )
