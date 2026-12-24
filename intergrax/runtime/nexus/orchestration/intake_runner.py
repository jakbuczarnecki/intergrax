# © Artur Czarnecki. All rights reserved.
# Intergrax framework — proprietary and confidential.

"""Task intake and HITL preamble (Phase Q+-N.1)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from intergrax.contracts.execution.suspended_operation.reentry import (
    ExecutionSuspendedWorkReentryDisposition,
)
from intergrax.contracts.execution_continuation import (
    ExecutionContinuationError,
    ExecutionContinuationErrorCode,
    ExecutionContinuationIdentity,
)
from intergrax.contracts.execution_identity import ActiveExecutionIdentity
from intergrax.contracts.execution_phase import ExecutionPhase
from intergrax.contracts.human_approver import (
    HumanApproverEvidence,
    human_approval_event_payload,
)
from intergrax.contracts.runtime_event_metric import RuntimeEventMetricScope
from intergrax.contracts.structured_json_value import normalize_structured_json_object
from intergrax.runtime.events.runtime_event import RuntimeEvent, RuntimeEventType
from intergrax.runtime.events.trace_bridge import runtime_event_from_task_notification
from intergrax.runtime.execution.suspended_operation.authorized_resume_reentry import (
    SuspendedOperationClaimAuthorityResumeTelemetry,
    resume_authorized_continuation_with_suspended_work_reentry,
)
from intergrax.runtime.execution.suspended_operation.claim_lifecycle import (
    ExecutionSuspendedWorkClaimLifecycleCoordinator,
)
from intergrax.runtime.execution.suspended_operation.hitl_resume_claim_preparation import (
    discard_prepared_suspended_work_resume_authority,
    prepare_suspended_work_caller_authority_for_hitl_intake,
)
from intergrax.runtime.execution.suspended_operation.resume_authority_transport import (
    ExecutionSuspendedWorkResumeAuthorityTransport,
    ProductionSuspendedWorkAuthorityTelemetry,
)
from intergrax.runtime.human.agent_governance_human_approval_grant import (
    AgentGovernanceHumanApprovalGrantCoordinator,
)
from intergrax.runtime.human.declarative_hitl_grant import (
    DeclarativeHitlGrantCoordinator,
)
from intergrax.runtime.human.governed_continuation_grant import (
    GovernedContinuationGrantCoordinator,
)
from intergrax.runtime.human.hitl_hooks import HumanApprovalHookCoordinator
from intergrax.runtime.human.models import HumanResponseVerdict
from intergrax.runtime.human.pause import (
    ClaimedHumanAnswer,
    HumanApprovalResolutionError,
    HumanPauseCoordinator,
    UnusableHumanAnswerError,
    human_pause_continuation_id,
)
from intergrax.runtime.long_running.coordinator import LongRunningCoordinator
from intergrax.runtime.long_running.persistence_contract import (
    TaskCheckpointPersistence,
)
from intergrax.runtime.nexus.orchestration.hitl_runner import NexusHitlRunner
from intergrax.runtime.nexus.orchestration.human_response import (
    HitlCheckpointRestoreError,
    clear_consumed_human_input,
    normalize_human_response,
    prepare_hitl_resume_after_checkpoint_restore,
)
from intergrax.runtime.nexus.orchestration.internal_continuation_orchestration import (
    InternalOrchestrationContinuation,
    canonical_execution_is_resumed,
    execution_continuation_identity_for_task,
    require_internal_hitl_continuation,
)
from intergrax.runtime.task.task import Task, TaskResult, TaskState
from intergrax.runtime.task.task_lifecycle import TaskLifecycle
from intergrax.runtime.task.task_trace import TaskTraceEmitter

PublishFn = Callable[[RuntimeEvent], Awaitable[None]]
RestoreFn = Callable[[Task], Awaitable[ClaimedHumanAnswer | None]]


@dataclass(slots=True)
class IntakePhaseOutcome:
    early_result: TaskResult | None = None


@dataclass
class NexusIntakeRunner:
    hitl: NexusHitlRunner
    human_hooks: HumanApprovalHookCoordinator
    publish: PublishFn
    restore_long_running: RestoreFn
    execution_identity: ActiveExecutionIdentity | None = None
    hitl_continuation: InternalOrchestrationContinuation | None = None
    task_checkpoint_store: TaskCheckpointPersistence | None = None
    suspended_work_claim_lifecycle: ExecutionSuspendedWorkClaimLifecycleCoordinator | None = None
    suspended_work_resume_authority_transport: ExecutionSuspendedWorkResumeAuthorityTransport | None = None
    suspended_work_authority_telemetry: ProductionSuspendedWorkAuthorityTelemetry | None = None

    def admit_human_answer(self, task: Task) -> ClaimedHumanAnswer | None:
        """Refuse or consume an answer to a restored task before its resume is announced."""
        verdict = HumanPauseCoordinator.verdict_from_task(task)
        if verdict is None or verdict is HumanResponseVerdict.UNKNOWN:
            governance = task.runtime.governance
            resolution = governance.hitl_resolution
            if (
                governance.pause_record is not None
                and resolution is not None
                and resolution.verdict is HumanResponseVerdict.ESCALATE
            ):
                # ESCALATED is terminal for the continuation: no resume leaves it.
                raise HumanApprovalResolutionError("human approval already escalated")
            if governance.pause_record is None or resolution is not None:
                return None
            identity = self._continuation_identity(task)
            if identity is not None and canonical_execution_is_resumed(self.hitl_continuation, identity=identity):
                return None
            raise UnusableHumanAnswerError("answer to a paused task carries no usable verdict")
        try:
            prepare_hitl_resume_after_checkpoint_restore(task)
        except HitlCheckpointRestoreError as exc:
            raise UnusableHumanAnswerError(str(exc)) from exc
        human = task.options.human
        if human.approver is None:
            raise UnusableHumanAnswerError("approver evidence required to answer a paused task")
        identity = self._continuation_identity(task)
        try:
            return HumanPauseCoordinator.claim_human_answer(
                task,
                verdict,
                approver=human.approver,
                continuation=require_internal_hitl_continuation(self.hitl_continuation).port,
                pause_id=human.pause_id,
                human_request_id=human.human_request_id,
                attempt_id=None if identity is None else str(identity.attempt_id),
                execution_id=None if identity is None else str(identity.execution_id),
            )
        except ExecutionContinuationError as exc:
            if exc.code not in (
                ExecutionContinuationErrorCode.ALREADY_RESOLVED,
                ExecutionContinuationErrorCode.STALE_REVISION,
            ):
                raise
            # Another answer consumed the pause between the check and the compare-and-swap.
            raise HumanApprovalResolutionError("human approval already resolved") from exc

    def _continuation_identity(self, task: Task) -> ExecutionContinuationIdentity | None:
        if self.execution_identity is None:
            return None
        run_id, attempt_id = self.execution_identity.require()
        execution_id = self.execution_identity.execution_id
        if execution_id is None:
            return None
        return execution_continuation_identity_for_task(
            task,
            run_id=run_id,
            attempt_id=attempt_id,
            execution_id=execution_id,
        )

    async def run(
        self,
        task: Task,
        *,
        lifecycle: TaskLifecycle,
        trace_emitter: TaskTraceEmitter,
        runtime_event_metric_scope: RuntimeEventMetricScope,
    ) -> IntakePhaseOutcome:
        normalize_human_response(task)
        claimed = await self.restore_long_running(task)
        prepare_hitl_resume_after_checkpoint_restore(task)

        continuation_identity = self._continuation_identity(task)

        if (
            LongRunningCoordinator.is_long_running(task)
            and continuation_identity is not None
            and canonical_execution_is_resumed(
                self.hitl_continuation,
                identity=continuation_identity,
            )
            and task.state in LongRunningCoordinator.paused_states()
        ):
            task.state = TaskState.CREATED
        elif (
            LongRunningCoordinator.is_long_running(task)
            and task.options.long_running.resume_token
            and task.state == TaskState.FAILED
        ):
            task.state = TaskState.CREATED

        verdict = HumanPauseCoordinator.verdict_from_task(task)
        response_pause_id = task.options.human.pause_id
        response_request_id = task.options.human.human_request_id
        approver = task.options.human.approver
        if verdict in {
            HumanResponseVerdict.REJECT,
            HumanResponseVerdict.ESCALATE,
            HumanResponseVerdict.APPROVE,
        }:
            if approver is None:
                raise HitlCheckpointRestoreError("approver evidence missing during HITL checkpoint restore")
        hitl_run_id: str | None = None
        hitl_attempt_id: str | None = None
        if verdict in {
            HumanResponseVerdict.REJECT,
            HumanResponseVerdict.ESCALATE,
            HumanResponseVerdict.APPROVE,
        }:
            if self.execution_identity is None:
                raise RuntimeError("active execution identity required for intake emission")
            hitl_run_id, hitl_attempt_id = self.execution_identity.require()
        if verdict == HumanResponseVerdict.REJECT:
            if approver is None:
                raise HitlCheckpointRestoreError("approver evidence missing during HITL intake")
            reject_approver: HumanApproverEvidence = approver
            discard_prepared_suspended_work_resume_authority(
                task,
                transport=self.suspended_work_resume_authority_transport,
            )
            hitl = require_internal_hitl_continuation(self.hitl_continuation)
            HumanPauseCoordinator.resolve_human_response_and_apply_canonical(
                task,
                HumanResponseVerdict.REJECT,
                approver=reject_approver,
                continuation=hitl.port,
                projection_sink=hitl.projection_sink,
                pause_id=response_pause_id,
                human_request_id=response_request_id,
                run_id=hitl_run_id,
                response_text=task.options.human.response_text,
                claimed=claimed,
            )
            DeclarativeHitlGrantCoordinator.clear_pending_and_grant(task)
            if task.runtime.governance.agent_governance_hitl_pending is not None:
                if self.task_checkpoint_store is None:
                    raise RuntimeError(
                        "task_checkpoint_store required to clear agent governance pending",
                    )
                AgentGovernanceHumanApprovalGrantCoordinator.clear_pending_on_reject_or_escalate(
                    task,
                    checkpoint_store=self.task_checkpoint_store,
                )
            GovernedContinuationGrantCoordinator.clear_grant(task)
            result = await self.hitl.handle_human_rejection(
                task,
                trace_emitter,
                lifecycle,
                runtime_event_metric_scope=runtime_event_metric_scope,
            )
            clear_consumed_human_input(task)
            return IntakePhaseOutcome(early_result=result)
        if verdict == HumanResponseVerdict.ESCALATE:
            if approver is None:
                raise HitlCheckpointRestoreError("approver evidence missing during HITL intake")
            escalate_approver: HumanApproverEvidence = approver
            discard_prepared_suspended_work_resume_authority(
                task,
                transport=self.suspended_work_resume_authority_transport,
            )
            hitl = require_internal_hitl_continuation(self.hitl_continuation)
            HumanPauseCoordinator.resolve_human_response_and_apply_canonical(
                task,
                HumanResponseVerdict.ESCALATE,
                approver=escalate_approver,
                continuation=hitl.port,
                projection_sink=hitl.projection_sink,
                pause_id=response_pause_id,
                human_request_id=response_request_id,
                run_id=hitl_run_id,
                response_text=task.options.human.response_text,
                claimed=claimed,
            )
            DeclarativeHitlGrantCoordinator.clear_pending_and_grant(task)
            if task.runtime.governance.agent_governance_hitl_pending is not None:
                if self.task_checkpoint_store is None:
                    raise RuntimeError(
                        "task_checkpoint_store required to clear agent governance pending",
                    )
                AgentGovernanceHumanApprovalGrantCoordinator.clear_pending_on_reject_or_escalate(
                    task,
                    checkpoint_store=self.task_checkpoint_store,
                )
            GovernedContinuationGrantCoordinator.clear_grant(task)
            result = await self.hitl.handle_human_escalation(
                task,
                trace_emitter,
                lifecycle,
                runtime_event_metric_scope=runtime_event_metric_scope,
            )
            clear_consumed_human_input(task)
            return IntakePhaseOutcome(early_result=result)

        if verdict == HumanResponseVerdict.APPROVE:
            if approver is None:
                raise HitlCheckpointRestoreError("approver evidence missing during HITL intake")
            approve_approver: HumanApproverEvidence = approver
            run_id = hitl_run_id
            attempt_id = hitl_attempt_id
            if run_id is None or attempt_id is None:
                raise RuntimeError("active execution identity required for intake emission")
            hitl = require_internal_hitl_continuation(self.hitl_continuation)
            authorized = HumanPauseCoordinator.resolve_human_response_and_apply_canonical(
                task,
                HumanResponseVerdict.APPROVE,
                approver=approve_approver,
                continuation=hitl.port,
                projection_sink=hitl.projection_sink,
                pause_id=response_pause_id,
                human_request_id=response_request_id,
                run_id=run_id,
                attempt_id=attempt_id,
                execution_id=self.execution_identity.execution_id if self.execution_identity else None,
                response_text=task.options.human.response_text,
                claimed=claimed,
            )
            resolution = task.runtime.governance.hitl_resolution
            assert resolution is not None
            pause_record = task.runtime.governance.pause_record
            declarative_pending = task.runtime.governance.declarative_hitl_pending
            if (
                declarative_pending is not None
                and pause_record is not None
                and declarative_pending.pause_id == pause_record.pause_id
            ):
                DeclarativeHitlGrantCoordinator.create_grant_from_pending(task)
                task.sync_metadata()
            agent_pending = task.runtime.governance.agent_governance_hitl_pending
            if (
                agent_pending is not None
                and pause_record is not None
                and agent_pending.pause_id == pause_record.pause_id
                and self.task_checkpoint_store is not None
            ):
                AgentGovernanceHumanApprovalGrantCoordinator.persist_available_grant_from_human_approve(
                    task,
                    checkpoint_store=self.task_checkpoint_store,
                    approver=approve_approver,
                )
                task.sync_metadata()
            if task.runtime.governance.human_request is not None:
                GovernedContinuationGrantCoordinator.create_grant_from_approval(task)
                task.sync_metadata()
            prepare_suspended_work_caller_authority_for_hitl_intake(
                task,
                hitl=self.hitl_continuation,
                lifecycle=self.suspended_work_claim_lifecycle,
                transport=self.suspended_work_resume_authority_transport,
                telemetry=self.suspended_work_authority_telemetry,
            )
            continuation_id_for_authority: str | None = None
            human_request = task.runtime.governance.human_request
            if human_request is not None:
                governed = human_request.governed_continuation
                if governed is not None:
                    continuation_id_for_authority = governed.continuation_request_id
                else:
                    continuation_id_for_authority = human_pause_continuation_id(task, human_request.request_id)
            claim_authority = None
            if continuation_id_for_authority is not None and self.suspended_work_resume_authority_transport is not None:
                claim_authority = self.suspended_work_resume_authority_transport.take_for_continuation(
                    continuation_id_for_authority,
                )
            resume_telemetry = SuspendedOperationClaimAuthorityResumeTelemetry()
            if self.suspended_work_authority_telemetry is not None:
                self.suspended_work_authority_telemetry.production_resume_attempts += 1
            resumed_continuation, reentry = resume_authorized_continuation_with_suspended_work_reentry(
                task,
                authorized,
                capability=hitl,
                reentry_coordinator=hitl.suspended_work_reentry_coordinator,
                claim_authority=claim_authority,
                authority_telemetry=resume_telemetry,
            )
            if self.suspended_work_authority_telemetry is not None:
                prod = self.suspended_work_authority_telemetry
                prod.authority_refreshes_from_store += resume_telemetry.authority_refreshes_from_store
                if reentry is not None and reentry.tool_result is not None:
                    prod.toolruntime_calls += 1
                if reentry is not None and reentry.disposition is ExecutionSuspendedWorkReentryDisposition.COMPLETED:
                    prod.terminal_writes += 1
            if (
                reentry is not None
                and reentry.disposition is ExecutionSuspendedWorkReentryDisposition.PAUSED_FOR_NEXT_AUTHORITY
            ):
                task.state = TaskState.WAITING_FOR_HUMAN
                task.sync_metadata()
                clear_consumed_human_input(task)
                return IntakePhaseOutcome()
            if (
                LongRunningCoordinator.is_long_running(task)
                and canonical_execution_is_resumed(
                    hitl,
                    identity=resumed_continuation.identity,
                )
                and task.state in LongRunningCoordinator.paused_states()
            ):
                task.state = TaskState.CREATED
            self.hitl.persist_human_decision(
                task,
                HumanResponseVerdict.APPROVE,
                response_text=task.options.human.response_text or "",
            )
            await self.publish(
                runtime_event_from_task_notification(
                    task,
                    run_id=run_id,
                    attempt_id=attempt_id,
                    message="human approval received",
                    event_type=RuntimeEventType.HUMAN_APPROVAL_RECEIVED,
                    phase=ExecutionPhase.HUMAN_APPROVAL,
                    payload_raw=normalize_structured_json_object(
                        human_approval_event_payload(
                            task_id=task.task_id,
                            pause_id=resolution.pause_id,
                            human_request_id=resolution.human_request_id,
                            verdict=HumanResponseVerdict.APPROVE.value,
                            approver=resolution.approver,
                            response_text=task.options.human.response_text,
                        ),
                        field_name="human_approval_payload",
                    ),
                )
            )
            await self.human_hooks.after_response(
                task,
                verdict=HumanResponseVerdict.APPROVE.value,
            )
            clear_consumed_human_input(task)

        return IntakePhaseOutcome()
