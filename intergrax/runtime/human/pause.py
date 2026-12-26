# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Human-in-the-loop pause projection, evidence, and compatibility helpers (§42.9, §42.38).

GR-5-R3: canonical pause/resume lifecycle authority is
:class:`intergrax.contracts.execution_continuation.ExecutionContinuationPort`.
``HumanPauseCoordinator`` projects canonical continuation onto Task/Human state and
records human evidence — it does **not** own lifecycle truth.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import uuid4

from pydantic import BaseModel, Field

from intergrax.contracts.agent_decision import HumanRequest
from intergrax.contracts.agent_execution_result import AgentExecutionResult
from intergrax.contracts.execution_continuation import (
    ExecutionContinuationError,
    ExecutionContinuationErrorCode,
    ExecutionContinuationLifecycleState,
    ExecutionContinuationLookup,
    ExecutionContinuationPort,
    ExecutionHumanVerdict,
    PendingExecutionContinuation,
    execution_continuation_resolution_command_for_pending_human_verdict,
)
from intergrax.contracts.execution_continuation_projection import (
    ExecutionContinuationCanonicalProjectionApplyError,
    ExecutionContinuationProjectionError,
    ExecutionContinuationProjectionResult,
    ExecutionContinuationProjectionSink,
    ExecutionContinuationProjectionStatus,
)
from intergrax.contracts.execution_identity import (
    peek_active_execution_id,
    peek_active_execution_identity,
    require_active_execution_id,
    require_active_execution_identity,
    validate_attempt_id,
    validate_execution_id,
)
from intergrax.contracts.execution_interrupt import ExecutionInterrupt
from intergrax.contracts.human_approver import HumanApproverEvidence
from intergrax.contracts.task_metadata_keys import (
    ESCALATION_CHAIN_KEY,
    ESCALATION_LEVEL_KEY,
    ESCALATION_TARGET_KEY,
    GOVERNANCE_HUMAN_REQUEST_KEY,
    GOVERNANCE_INTERRUPT_KEY,
    GOVERNANCE_PAUSE_KEY,
    HUMAN_APPROVED_KEY,
    HUMAN_DECISION_KEY,
    HUMAN_ESCALATED_KEY,
    HUMAN_REJECTED_KEY,
    HUMAN_RESPONSE_KEY,
    TaskMetadataKey,
)
from intergrax.runtime.human.escalation import answer_binding_violation
from intergrax.runtime.human.models import HumanResponseVerdict
from intergrax.runtime.human.request_contract import HumanTimeoutCoordinator
from intergrax.runtime.human.response_parser import parse_human_response
from intergrax.runtime.human.resume_rotation import resume_root_rotated as _resume_root_rotated
from intergrax.runtime.interrupts.handler import (
    DEFAULT_HUMAN_WAIT_SECONDS,
    GovernanceResolution,
    bounded_human_wait,
)
from intergrax.runtime.long_running.resume_planner import timeout_action_to_verdict
from intergrax.runtime.task.execution_continuation_projection import (
    apply_canonical_projection_fields,
    wire_task_execution_continuation_projection_sink,
)
from intergrax.runtime.task.task import Task
from intergrax.runtime.task.task_contract import (
    HumanApprovalResolution,
    TaskPauseRecord,
)
from intergrax.runtime.task.task_state import ControlledStopReason

__all__ = [
    "CONTROLLED_STOP_REASON_KEY",
    "ESCALATION_CHAIN_KEY",
    "ESCALATION_LEVEL_KEY",
    "ESCALATION_TARGET_KEY",
    "GOVERNANCE_HUMAN_REQUEST_KEY",
    "GOVERNANCE_INTERRUPT_KEY",
    "GOVERNANCE_PAUSE_KEY",
    "HUMAN_APPROVED_KEY",
    "HUMAN_DECISION_KEY",
    "HUMAN_ESCALATED_KEY",
    "HUMAN_REJECTED_KEY",
    "HUMAN_RESPONSE_KEY",
    "HumanApprovalResolutionError",
    "HumanPauseCoordinator",
    "PauseRecord",
    "TaskMetadataKey",
    "approved_resolution_for_resume",
]


# Task metadata key holding the typed stop reason of the last canonical continuation state.
CONTROLLED_STOP_REASON_KEY = "controlled_stop_reason"

_STOP_REASON_BY_CONTINUATION_STATE = {
    ExecutionContinuationLifecycleState.WAITING_FOR_HUMAN: ControlledStopReason.WAITING_FOR_HUMAN,
    ExecutionContinuationLifecycleState.ESCALATED: ControlledStopReason.WAITING_FOR_HUMAN,
    ExecutionContinuationLifecycleState.REJECTED: ControlledStopReason.DENIED,
    ExecutionContinuationLifecycleState.CANCELLED: ControlledStopReason.CANCELLED,
}


class HumanApprovalResolutionError(ValueError):
    """Fail-closed human approval resolution against the active pause/request."""


_CLAIM_BY_VERDICT = {
    HumanResponseVerdict.APPROVE: (
        ExecutionHumanVerdict.APPROVE,
        ExecutionContinuationLifecycleState.RESUME_AUTHORIZED,
    ),
    HumanResponseVerdict.REJECT: (
        ExecutionHumanVerdict.REJECT,
        ExecutionContinuationLifecycleState.REJECTED,
    ),
    HumanResponseVerdict.ESCALATE: (
        ExecutionHumanVerdict.ESCALATE,
        ExecutionContinuationLifecycleState.ESCALATED,
    ),
}


@dataclass(frozen=True)
class ClaimedHumanAnswer:
    """An answer consumed by the continuation authority and not yet projected onto the Task."""

    verdict: HumanResponseVerdict
    continuation: PendingExecutionContinuation
    pause_id: str
    human_request_id: str
    attempt_id: str | None
    execution_id: str | None


class UnusableHumanAnswerError(HumanApprovalResolutionError):
    """The answer carries no usable verdict or approver evidence: a client input error."""


class PauseRecord(BaseModel):
    pause_id: str = Field(default_factory=lambda: f"pause_{uuid4().hex[:12]}")
    task_id: str
    human_request_id: str
    reason: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    schema_version: str = "pause_record.v1"


def approved_resolution_for_resume(
    *,
    task_id: str,
    resolution: HumanApprovalResolution | None,
    expected_pause_id: str,
    expected_human_request_id: str,
    run_id: str | None = None,
) -> HumanApprovalResolution | None:
    """Return canonical APPROVE resolution only when it matches the exact lifecycle."""
    if resolution is None:
        return None
    if resolution.verdict is not HumanResponseVerdict.APPROVE:
        return None
    if resolution.task_id != task_id:
        return None
    if resolution.pause_id != expected_pause_id:
        return None
    if resolution.human_request_id != expected_human_request_id:
        return None
    if run_id is not None and resolution.run_id is not None and resolution.run_id != run_id:
        return None
    return resolution


def human_pause_continuation_id(task: Task, request_id: str) -> str:
    """Continuation id of a non-governed human pause, scoped to tenant and task.

    ``HumanRequest.request_id`` is free text chosen by the agent, so it alone cannot name a
    pause. The JSON array keeps the three parts unambiguous.
    """
    scope = json.dumps([task.tenant_id, str(task.task_id), request_id])
    return f"gcr_hr_{hashlib.sha256(scope.encode('utf-8')).hexdigest()}"


class HumanPauseCoordinator:
    """Projects canonical continuation onto Task/Human representation (compatibility facade).

    Legacy graph paths may still call :meth:`apply_pause` without a canonical snapshot;
    that path is non-authoritative and mints local pause identifiers. Canonical GR-5 flows
    must use :meth:`project_continuation` after ``ExecutionContinuationPort`` transitions.
    """

    @staticmethod
    def approved_resolution_for_resume(
        *,
        task_id: str,
        resolution: HumanApprovalResolution | None,
        expected_pause_id: str,
        expected_human_request_id: str,
        run_id: str | None = None,
    ) -> HumanApprovalResolution | None:
        return approved_resolution_for_resume(
            task_id=task_id,
            resolution=resolution,
            expected_pause_id=expected_pause_id,
            expected_human_request_id=expected_human_request_id,
            run_id=run_id,
        )

    @staticmethod
    def project_continuation(
        task: Task,
        pending: PendingExecutionContinuation,
        projection_sink: ExecutionContinuationProjectionSink | None = None,
        *,
        accepted_hitl_resolution: HumanApprovalResolution | None = None,
    ) -> ExecutionContinuationProjectionResult:
        """Project one canonical continuation snapshot onto Task (idempotent per revision)."""
        gov = task.runtime.governance
        earlier = (gov.human_request, gov.human_request_created_at, gov.human_request_expires_at)
        result = HumanPauseCoordinator._apply_projection(
            task,
            pending,
            projection_sink,
            accepted_hitl_resolution=accepted_hitl_resolution,
        )
        reason = _STOP_REASON_BY_CONTINUATION_STATE.get(pending.lifecycle_state)
        if reason is ControlledStopReason.WAITING_FOR_HUMAN:
            HumanPauseCoordinator._bound_wait(task, *earlier)
        if reason is None:
            task.metadata.pop(CONTROLLED_STOP_REASON_KEY, None)
        else:
            task.metadata[CONTROLLED_STOP_REASON_KEY] = reason.value
        return result

    @staticmethod
    def _bound_wait(
        task: Task,
        earlier_request: HumanRequest | None,
        earlier_created_at: str | None,
        earlier_expires_at: str | None,
    ) -> None:
        """Give the canonical wait a deadline; a repeated projection never moves an existing one."""
        gov = task.runtime.governance
        request = gov.human_request
        if request is None:
            return
        bounded = bounded_human_wait(request, default_wait_seconds=DEFAULT_HUMAN_WAIT_SECONDS)
        if earlier_expires_at and earlier_request is not None and earlier_request.request_id == request.request_id:
            gov.human_request = bounded
            gov.human_request_created_at = earlier_created_at
            gov.human_request_expires_at = earlier_expires_at
            task.sync_metadata()
            return
        HumanTimeoutCoordinator.attach_to_task(task, bounded)

    @staticmethod
    def _apply_projection(
        task: Task,
        pending: PendingExecutionContinuation,
        projection_sink: ExecutionContinuationProjectionSink | None,
        *,
        accepted_hitl_resolution: HumanApprovalResolution | None,
    ) -> ExecutionContinuationProjectionResult:
        if projection_sink is not None:
            return projection_sink.project(pending)
        if accepted_hitl_resolution is not None:
            try:
                apply_canonical_projection_fields(
                    task,
                    pending,
                    accepted_hitl_resolution=accepted_hitl_resolution,
                )
            except ExecutionContinuationProjectionError:
                raise
            except Exception as exc:
                raise ExecutionContinuationProjectionError(str(exc)) from exc
            return ExecutionContinuationProjectionResult(
                status=ExecutionContinuationProjectionStatus.APPLIED,
                applied_revision=pending.revision,
            )
        return wire_task_execution_continuation_projection_sink(task).project(pending)

    @staticmethod
    def apply_pause(
        task: Task,
        execution: AgentExecutionResult,
        *,
        pause_id: str | None = None,
    ) -> Task:
        """Legacy/projection helper — does **not** establish canonical PAUSED/WAITING."""
        gov = task.runtime.governance
        if execution.human_request is not None:
            gov.hitl_resolution = None
            gov.governed_continuation_grant = None
            gov.physical_delegation_continuation_grant = None
            HumanTimeoutCoordinator.attach_to_task(task, execution.human_request)
        if execution.execution_interrupt is not None:
            gov.execution_interrupt = execution.execution_interrupt
        if execution.human_request is not None:
            reason = ""
            if execution.agent_decision is not None:
                reason = execution.agent_decision.reason
            resolved_pause_id = pause_id if pause_id is not None else f"pause_{uuid4().hex[:12]}"
            record = PauseRecord(
                pause_id=resolved_pause_id,
                task_id=task.task_id,
                human_request_id=execution.human_request.request_id,
                reason=reason,
            )
            gov.pause_record = TaskPauseRecord(
                pause_id=record.pause_id,
                task_id=record.task_id,
                human_request_id=record.human_request_id,
                reason=record.reason,
                created_at=record.created_at.isoformat(),
                schema_version=record.schema_version,
            )
        if execution.declarative_hitl_pending is not None:
            pending = execution.declarative_hitl_pending
            if gov.pause_record is not None:
                pending = pending.model_copy(
                    update={
                        "human_request_id": gov.pause_record.human_request_id,
                        "pause_id": gov.pause_record.pause_id,
                    }
                )
            gov.declarative_hitl_pending = pending
        gov.paused = True
        task.sync_metadata()
        return task

    @staticmethod
    def apply_resolution(task: Task, resolution: GovernanceResolution) -> Task:
        """Project governance interrupt metadata — does **not** authorize canonical resume."""
        gov = task.runtime.governance
        if resolution.human_request is not None:
            HumanTimeoutCoordinator.attach_to_task(task, resolution.human_request)
        if resolution.interrupt is not None:
            gov.execution_interrupt = resolution.interrupt
        gov.paused = True
        task.sync_metadata()
        return task

    @staticmethod
    def clear_pause(task: Task) -> Task:
        """Clear Task pause projection only — does **not** establish canonical RESUMED."""
        task.runtime.governance.paused = False
        task.sync_metadata()
        return task

    @staticmethod
    def _validate_human_response_inputs(
        task: Task,
        verdict: HumanResponseVerdict,
        *,
        approver: HumanApproverEvidence,
        pause_id: str | None,
        human_request_id: str | None,
        attempt_id: str | None,
        execution_id: str | None,
        require_unresolved_hitl: bool,
    ) -> tuple[str, str, str | None, str | None]:
        gov = task.runtime.governance
        if require_unresolved_hitl and gov.hitl_resolution is not None:
            raise HumanApprovalResolutionError("human approval already resolved")

        pause_record = gov.pause_record
        if pause_record is None:
            raise HumanApprovalResolutionError("no active pause record")

        if pause_record.task_id != task.task_id:
            raise HumanApprovalResolutionError("pause task_id mismatch")

        if verdict is HumanResponseVerdict.UNKNOWN:
            raise UnusableHumanAnswerError("unsupported verdict")

        if approver.tenant_id != task.tenant_id:
            raise HumanApprovalResolutionError("approver tenant_id mismatch")

        if pause_id is None:
            raise HumanApprovalResolutionError("pause_id required")

        if human_request_id is None:
            raise HumanApprovalResolutionError("human_request_id required")

        active_pause_id = pause_record.pause_id
        active_request_id = pause_record.human_request_id

        if pause_id != active_pause_id:
            raise HumanApprovalResolutionError("pause_id mismatch")

        if human_request_id != active_request_id:
            raise HumanApprovalResolutionError("human_request_id mismatch")

        if gov.human_request is not None:
            if gov.human_request.request_id != active_request_id:
                raise HumanApprovalResolutionError("human_request identity mismatch")

        HumanPauseCoordinator.refuse_answer_after_expiry(task, verdict)

        governed = gov.human_request.governed_continuation if gov.human_request is not None else None
        resolved_attempt: str | None = None
        resolved_execution: str | None = None
        if governed is not None:
            has_attempt = attempt_id is not None
            has_execution = execution_id is not None
            if has_attempt != has_execution:
                raise HumanApprovalResolutionError(
                    "attempt_id and execution_id must be supplied together for governed continuation",
                )
            if has_attempt:
                resolved_attempt = str(validate_attempt_id(attempt_id))
                resolved_execution = str(validate_execution_id(execution_id))
                active_identity = peek_active_execution_identity()
                if active_identity is not None:
                    _, active_attempt = active_identity
                    active_execution = peek_active_execution_id()
                    if active_execution is None:
                        raise HumanApprovalResolutionError("active ExecutionId required")
                    if str(active_attempt) != resolved_attempt or str(active_execution) != resolved_execution:
                        raise HumanApprovalResolutionError(
                            "execution identity does not match active execution",
                        )
            else:
                _, active_attempt = require_active_execution_identity()
                active_execution = require_active_execution_id()
                resolved_attempt = str(active_attempt)
                resolved_execution = str(active_execution)
            if str(governed.attempt_id) != resolved_attempt:
                raise HumanApprovalResolutionError("governed continuation attempt_id mismatch")
            if str(governed.execution_id) != resolved_execution:
                resume_root_rotated = _resume_root_rotated(
                    resolved_execution=resolved_execution,
                    governed_run_id=str(governed.run_id),
                    governed_task_id=str(governed.task_id),
                    task_id=task.task_id,
                )
                if not resume_root_rotated:
                    raise HumanApprovalResolutionError(
                        "governed continuation execution_id mismatch",
                    )

        return active_pause_id, active_request_id, resolved_attempt, resolved_execution

    @staticmethod
    def refuse_answer_after_expiry(task: Task, verdict: HumanResponseVerdict) -> None:
        """An expired request is decided only by its configured timeout policy (INV-27).

        From the deadline on (``now >= expires_at``) APPROVE is always refused. REJECT and
        ESCALATE cannot run the effect: they pass when they equal the ``default_on_timeout``
        verdict (this is how the scheduler applies the policy) or when no policy is configured,
        so the request can still be closed. A refusal changes no lifecycle state. A request
        without a deadline never expires.
        """
        human_request = task.runtime.governance.human_request
        if human_request is None or human_request.timeout_seconds is None:
            return
        if not task.runtime.governance.human_request_expires_at:
            if verdict is HumanResponseVerdict.APPROVE:
                raise HumanApprovalResolutionError("human request deadline missing; approve answer refused")
            return
        if not HumanTimeoutCoordinator.is_expired(task):
            return
        action = HumanTimeoutCoordinator.planned_timeout_action(task)
        policy_verdict = None if action is None else timeout_action_to_verdict(action)
        if verdict is not HumanResponseVerdict.APPROVE and policy_verdict in (None, verdict):
            return
        raise HumanApprovalResolutionError(
            f"human request expired; {verdict.value} answer refused",
        )

    @staticmethod
    def _validate_human_response_against_pending(
        pending: PendingExecutionContinuation,
        *,
        pause_id: str,
        human_request_id: str,
    ) -> None:
        if pending.pause_id is None:
            raise HumanApprovalResolutionError("canonical pending pause_id required")
        if pending.human_request_id is None:
            raise HumanApprovalResolutionError("canonical pending human_request_id required")
        if pause_id != pending.pause_id:
            raise HumanApprovalResolutionError("pause_id mismatch")
        if human_request_id != pending.human_request_id:
            raise HumanApprovalResolutionError("human_request_id mismatch")

    @staticmethod
    def _build_human_approval_resolution(
        task: Task,
        verdict: HumanResponseVerdict,
        *,
        approver: HumanApproverEvidence,
        pause_id: str,
        human_request_id: str,
        run_id: str | None,
        attempt_id: str | None,
        execution_id: str | None,
        response_text: str | None,
    ) -> HumanApprovalResolution:
        return HumanApprovalResolution(
            task_id=task.task_id,
            pause_id=pause_id,
            human_request_id=human_request_id,
            verdict=verdict,
            approver=approver,
            resolved_at=datetime.now(UTC).isoformat(),
            run_id=run_id,
            attempt_id=attempt_id,
            execution_id=execution_id,
            response_text=response_text or task.options.human.response_text,
        )

    @staticmethod
    def resolve_human_response(
        task: Task,
        verdict: HumanResponseVerdict,
        *,
        approver: HumanApproverEvidence,
        pause_id: str | None = None,
        human_request_id: str | None = None,
        run_id: str | None = None,
        attempt_id: str | None = None,
        execution_id: str | None = None,
        response_text: str | None = None,
    ) -> HumanApprovalResolution:
        """Record typed human decision evidence on Task — not canonical lifecycle authority."""
        active_pause_id, active_request_id, resolved_attempt, resolved_execution = (
            HumanPauseCoordinator._validate_human_response_inputs(
                task,
                verdict,
                approver=approver,
                pause_id=pause_id,
                human_request_id=human_request_id,
                attempt_id=attempt_id,
                execution_id=execution_id,
                require_unresolved_hitl=True,
            )
        )
        resolution = HumanPauseCoordinator._build_human_approval_resolution(
            task,
            verdict,
            approver=approver,
            pause_id=active_pause_id,
            human_request_id=active_request_id,
            run_id=run_id,
            attempt_id=resolved_attempt,
            execution_id=resolved_execution,
            response_text=response_text,
        )
        gov = task.runtime.governance
        gov.hitl_resolution = resolution
        task.sync_metadata()
        return resolution

    @staticmethod
    def validate_human_answer(
        task: Task,
        verdict: HumanResponseVerdict,
        *,
        approver: HumanApproverEvidence,
        continuation: ExecutionContinuationPort,
        pause_id: str | None = None,
        human_request_id: str | None = None,
        attempt_id: str | None = None,
        execution_id: str | None = None,
    ) -> tuple[PendingExecutionContinuation, str | None, str | None]:
        """Every check that can refuse an answer; changes no lifecycle state.

        Returns the pending continuation and the resolved attempt and execution ids.
        """
        gov = task.runtime.governance
        human_request = gov.human_request
        if human_request is None:
            raise HumanApprovalResolutionError("human_request required for canonical resolution")
        governed = human_request.governed_continuation
        # A pause stored under an earlier id form carries that id in its own task correlation.
        continuation_id = (
            governed.continuation_request_id
            if governed is not None
            else human_pause_continuation_id(task, human_request.request_id)
        )
        try:
            pending = continuation.get_pending(
                ExecutionContinuationLookup(continuation_id=continuation_id),
            )
        except ExecutionContinuationError as exc:
            if exc.code is not ExecutionContinuationErrorCode.NOT_FOUND:
                raise
            # No authority for this pause here: the answer is refused, the task keeps waiting.
            raise HumanApprovalResolutionError("continuation not found") from exc
        if str(pending.identity.task_id) != task.task_id:
            raise HumanApprovalResolutionError("continuation task_id mismatch")
        if (
            pending.lifecycle_state is not ExecutionContinuationLifecycleState.WAITING_FOR_HUMAN
            and not HumanPauseCoordinator._repeats_claimed_answer(
                pending,
                verdict,
                approver=approver,
                pause_id=pause_id,
                human_request_id=human_request_id,
            )
        ):
            # A restored checkpoint can predate the answer; the authority says it is consumed.
            raise HumanApprovalResolutionError("human approval already resolved")
        if pending.governed_correlation is not None:
            gov.human_request = human_request.model_copy(
                update={"governed_continuation": pending.governed_correlation},
            )
        elif human_request.governed_continuation is None:
            raise HumanApprovalResolutionError(
                "governed continuation correlation required for canonical resolution",
            )
        active_pause_id, active_request_id, resolved_attempt, resolved_execution = (
            HumanPauseCoordinator._validate_human_response_inputs(
                task,
                verdict,
                approver=approver,
                pause_id=pause_id,
                human_request_id=human_request_id,
                attempt_id=attempt_id,
                execution_id=execution_id,
                require_unresolved_hitl=True,
            )
        )
        governed = gov.human_request.governed_continuation if gov.human_request is not None else None
        if governed is None:
            governed = pending.governed_correlation
        if governed is None:
            raise HumanApprovalResolutionError(
                "governed continuation correlation required for canonical resolution",
            )
        HumanPauseCoordinator._validate_human_response_against_pending(
            pending,
            pause_id=active_pause_id,
            human_request_id=active_request_id,
        )
        violation = answer_binding_violation(
            human_request,
            run_id=str(pending.identity.run_id),
            goal_ref=task.accepted_goal_ref,
            approver=approver,
        )
        if violation is not None:
            raise HumanApprovalResolutionError(violation)
        return pending, resolved_attempt, resolved_execution

    @staticmethod
    def resolve_human_response_and_apply_canonical(
        task: Task,
        verdict: HumanResponseVerdict,
        *,
        approver: HumanApproverEvidence,
        continuation: ExecutionContinuationPort,
        projection_sink: ExecutionContinuationProjectionSink | None = None,
        pause_id: str | None = None,
        human_request_id: str | None = None,
        run_id: str | None = None,
        attempt_id: str | None = None,
        execution_id: str | None = None,
        response_text: str | None = None,
        claimed: ClaimedHumanAnswer | None = None,
    ) -> PendingExecutionContinuation:
        """Claim the answer unless the caller already did, then project it onto the Task."""
        if claimed is None:
            claimed = HumanPauseCoordinator.claim_human_answer(
                task,
                verdict,
                approver=approver,
                continuation=continuation,
                pause_id=pause_id,
                human_request_id=human_request_id,
                attempt_id=attempt_id,
                execution_id=execution_id,
            )
        elif claimed.verdict is not verdict:
            raise HumanApprovalResolutionError("claimed verdict mismatch")
        updated = claimed.continuation
        accepted_resolution = HumanPauseCoordinator._build_human_approval_resolution(
            task,
            verdict,
            approver=approver,
            pause_id=claimed.pause_id,
            human_request_id=claimed.human_request_id,
            run_id=run_id,
            attempt_id=claimed.attempt_id,
            execution_id=claimed.execution_id,
            response_text=response_text,
        )
        try:
            HumanPauseCoordinator.project_continuation(
                task,
                updated,
                projection_sink=projection_sink,
                accepted_hitl_resolution=accepted_resolution,
            )
        except ExecutionContinuationProjectionError as exc:
            raise ExecutionContinuationCanonicalProjectionApplyError(
                str(exc),
                canonical_snapshot=updated,
            ) from exc
        return updated

    @staticmethod
    def claim_human_answer(
        task: Task,
        verdict: HumanResponseVerdict,
        *,
        approver: HumanApproverEvidence,
        continuation: ExecutionContinuationPort,
        pause_id: str | None = None,
        human_request_id: str | None = None,
        attempt_id: str | None = None,
        execution_id: str | None = None,
    ) -> ClaimedHumanAnswer:
        """Consume the pending answer: one compare-and-swap on the continuation, one winner."""
        pending, resolved_attempt, resolved_execution = HumanPauseCoordinator.validate_human_answer(
            task,
            verdict,
            approver=approver,
            continuation=continuation,
            pause_id=pause_id,
            human_request_id=human_request_id,
            attempt_id=attempt_id,
            execution_id=execution_id,
        )
        claim_of_verdict = _CLAIM_BY_VERDICT.get(verdict)
        if claim_of_verdict is None:
            raise HumanApprovalResolutionError("unsupported verdict for canonical resolution")
        execution_verdict = claim_of_verdict[0]
        if pending.pause_id is None or pending.human_request_id is None:
            raise HumanApprovalResolutionError(
                "canonical pending pause_id and human_request_id required",
            )
        if pending.lifecycle_state is ExecutionContinuationLifecycleState.WAITING_FOR_HUMAN:
            command = execution_continuation_resolution_command_for_pending_human_verdict(
                pending,
                verdict=execution_verdict,
                approver=approver,
                human_request_id=pending.human_request_id,
                resolved_at=datetime.now(UTC).isoformat(),
            )
            updated = continuation.apply_resolution(command)
        else:
            # The same answer again while the run never got past its claim: nothing is rewritten.
            updated = pending
        return ClaimedHumanAnswer(
            verdict=verdict,
            continuation=updated,
            pause_id=pending.pause_id,
            human_request_id=pending.human_request_id,
            attempt_id=resolved_attempt,
            execution_id=resolved_execution,
        )

    @staticmethod
    def _repeats_claimed_answer(
        pending: PendingExecutionContinuation,
        verdict: HumanResponseVerdict,
        *,
        approver: HumanApproverEvidence,
        pause_id: str | None,
        human_request_id: str | None,
    ) -> bool:
        """Whether the stored claim is exactly this answer and nothing has advanced past it.

        ``resume`` moves an approval out of ``RESUME_AUTHORIZED``, so a resumed run never matches.
        A snapshot without the approver never matches.
        """
        claim_of_verdict = _CLAIM_BY_VERDICT.get(verdict)
        return (
            claim_of_verdict is not None
            and pending.human_verdict is claim_of_verdict[0]
            and pending.lifecycle_state is claim_of_verdict[1]
            and pending.approver == approver
            and pending.pause_id is not None
            and pending.pause_id == pause_id
            and pending.human_request_id is not None
            and pending.human_request_id == human_request_id
        )

    @staticmethod
    def verdict_from_task(task: Task) -> HumanResponseVerdict | None:
        raw = task.options.human.verdict
        if not raw:
            return None
        try:
            return HumanResponseVerdict(str(raw))
        except ValueError:
            return HumanResponseVerdict.UNKNOWN

    @staticmethod
    def is_resumed(task: Task) -> bool:
        projected = task.runtime.governance.projected_continuation_lifecycle_state
        if projected is not None:
            return projected == ExecutionContinuationLifecycleState.RESUMED.value
        return task.options.human.is_resumed

    @staticmethod
    def is_approval_granted(task: Task) -> bool:
        """Approval evidence held in runtime-owned state; a caller's answer alone is not one."""
        governance = task.runtime.governance
        projected = governance.projected_continuation_lifecycle_state
        if projected == ExecutionContinuationLifecycleState.RESUMED.value:
            return True
        if projected not in (None, ExecutionContinuationLifecycleState.RESUME_AUTHORIZED.value):
            return False
        resolution = governance.hitl_resolution
        return resolution is not None and resolution.verdict is HumanResponseVerdict.APPROVE

    @staticmethod
    def is_rejected(task: Task) -> bool:
        projected = task.runtime.governance.projected_continuation_lifecycle_state
        if projected is not None:
            return projected == ExecutionContinuationLifecycleState.REJECTED.value
        return task.options.human.is_rejected

    @staticmethod
    def is_escalated(task: Task) -> bool:
        projected = task.runtime.governance.projected_continuation_lifecycle_state
        if projected is not None:
            return projected == ExecutionContinuationLifecycleState.ESCALATED.value
        return task.options.human.is_escalated

    @staticmethod
    def record_human_response(task: Task, response: str) -> Task:
        verdict = parse_human_response(response)
        task.options.human.response_text = response
        task.options.human.verdict = verdict.value
        task.sync_metadata()
        return task

    @staticmethod
    def human_request_from_task(task: Task) -> HumanRequest | None:
        return task.runtime.governance.human_request

    @staticmethod
    def interrupt_from_task(task: Task) -> ExecutionInterrupt | None:
        return task.runtime.governance.execution_interrupt

    @staticmethod
    def escalation_level(task: Task) -> int:
        return task.runtime.governance.escalation_level

    @staticmethod
    def escalation_chain(task: Task) -> list:
        return [step.model_dump() for step in task.runtime.governance.escalation_chain]
