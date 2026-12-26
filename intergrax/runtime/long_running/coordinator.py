# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Checkpoint save/restore for long-running Nexus tasks (Phase F.4)."""

from __future__ import annotations

from intergrax.contracts.accepted_goal import GoalRevisionRef
from intergrax.contracts.agent_execution_result import AgentExecutionResult
from intergrax.contracts.execution_capacity_admission import (
    ExecutionCapacityAdmissionPort,
    ExecutionCapacityPermit,
)
from intergrax.contracts.execution_identity import AttemptId, ExecutionId, RunId, TaskId
from intergrax.contracts.execution_lineage import ExecutionLineagePersistence
from intergrax.contracts.recovery_admission import (
    RecoveryAdmissionPort,
    RecoveryAdmissionRequest,
    RecoveryKind,
)
from intergrax.contracts.runtime_policy import PolicyDecision
from intergrax.contracts.task_metadata_keys import TaskMetadataKey
from intergrax.integrations.contracts.base import IntegrationConfigurationError
from intergrax.runtime.cancellation.resume_admission import assert_checkpoint_resumable
from intergrax.runtime.execution.checkpoint_execution_graph_bridge import ExecutionGraph, NexusPlan
from intergrax.runtime.execution.execution_terminal.service import ExecutionTerminalService
from intergrax.runtime.human.models import EscalationOutcome
from intergrax.runtime.long_running.checkpoint_builder import (
    apply_runtime_checkpoint_to_task,
    build_runtime_checkpoint,
    build_task_checkpoint,
)
from intergrax.runtime.long_running.checkpoint_resume_validation import (
    assert_checkpoint_persistable,
    assert_checkpoint_resume_eligible,
    resolve_resume_execution_authority,
)
from intergrax.runtime.long_running.goal_checkpoint import revision_after_goal_appends
from intergrax.runtime.long_running.models import TaskCheckpoint
from intergrax.runtime.long_running.notification import NotificationAdapter, resolve_notification_adapter
from intergrax.runtime.long_running.persistence_contract import (
    TaskCheckpointPersistence,
    TaskCheckpointReader,
)
from intergrax.runtime.long_running.resume_planner import load_resume_checkpoint
from intergrax.runtime.long_running.runtime_checkpoint import RuntimeCheckpoint
from intergrax.runtime.notifications.models import NotificationMessage
from intergrax.runtime.notifications.templates.escalation import build_escalation_notification_message
from intergrax.runtime.notifications.templates.hitl import build_hitl_pause_notification_message
from intergrax.runtime.notifications.templates.partial_result import (
    build_partial_result_notification_message,
)
from intergrax.runtime.resilience.task_resume_recovery_handoff import (
    handoff_task_resume_recovery_start,
)
from intergrax.runtime.task.task import Task, TaskState


def _resolve_long_running_notifier(
    *,
    adapter: NotificationAdapter | None,
    channel: str | None,
) -> tuple[NotificationAdapter, str]:
    if adapter is not None:
        label = (channel or "log").strip().lower() or "log"
        return adapter, label
    if channel is None or not str(channel).strip():
        raise IntegrationConfigurationError(
            "long-running notification requires an injected adapter or explicit notify_channel"
        )
    normalized = str(channel).strip().lower()
    return resolve_notification_adapter(normalized), normalized


def _wants_human_resume(task: Task) -> bool:
    if task.options.human.response_text or task.options.human.verdict:
        return True
    if task.metadata.get(TaskMetadataKey.HUMAN_RESPONSE):
        return True
    if task.metadata.get(TaskMetadataKey.HUMAN_APPROVED):
        return True
    if task.metadata.get(TaskMetadataKey.HUMAN_REJECTED):
        return True
    return False


def _is_rotated_resume_preparation(prepared: RuntimeCheckpoint | None, paused: RuntimeCheckpoint) -> bool:
    """True when ``prepared`` is the active tree of the same run whose root differs from the paused root."""
    if prepared is None or prepared.run_id != paused.run_id:
        return False

    def _root(checkpoint: RuntimeCheckpoint) -> str | None:
        for entry in checkpoint.execution_tree.entries:
            if entry.parent_execution_id is None:
                return str(entry.execution_id)
        return None

    prepared_root = _root(prepared)
    return prepared_root is not None and prepared_root != _root(paused)


# Same value as the planning layer's ``PLAN_REVISION_CONTEXT_METADATA_KEY``.
_PLAN_REVISION_CONTEXT_KEY = "plan_revision_context"


class LongRunningCoordinator:
    """Persists checkpoints and restores tasks on resume."""

    @staticmethod
    async def admit_task_resume_recovery_handoff(
        *,
        tenant_id: str | None,
        task_id: TaskId,
        run_id: RunId,
        attempt_id: AttemptId,
        execution_id: ExecutionId,
        recovery_admission: RecoveryAdmissionPort | None,
        execution_capacity_admission: ExecutionCapacityAdmissionPort | None,
    ) -> ExecutionCapacityPermit | None:
        """W3-C TASK_RESUME start admission handoff before root execution re-entry."""
        return await handoff_task_resume_recovery_start(
            tenant_id=tenant_id,
            task_id=task_id,
            run_id=run_id,
            attempt_id=attempt_id,
            execution_id=execution_id,
            recovery_admission=recovery_admission,
            execution_capacity_admission=execution_capacity_admission,
        )

    @staticmethod
    def recovery_admission_request_for_checkpoint(
        *,
        tenant_id: str | None,
        task_id: TaskId,
        run_id: RunId,
        attempt_id: AttemptId,
    ) -> RecoveryAdmissionRequest:
        """Build one TASK_RESUME admission request from durable resume identity."""
        return RecoveryAdmissionRequest(
            tenant_id=tenant_id,
            task_id=task_id,
            run_id=run_id,
            attempt_id=attempt_id,
            recovery_kind=RecoveryKind.TASK_RESUME,
        )

    @staticmethod
    def is_long_running(task: Task) -> bool:
        return task.options.long_running.enabled

    @staticmethod
    def should_checkpoint(task: Task) -> bool:
        return LongRunningCoordinator.is_long_running(task) and task.options.long_running.checkpoint_on_pause

    @staticmethod
    def restore_if_resuming(
        task: Task,
        store: TaskCheckpointReader,
        *,
        execution_terminal: ExecutionTerminalService | None = None,
        execution_lineage_persistence: ExecutionLineagePersistence | None = None,
        require_durable_lineage: bool = False,
        policy_decision: PolicyDecision | None = None,
    ) -> TaskCheckpoint | None:
        if not LongRunningCoordinator.is_long_running(task):
            if not _wants_human_resume(task):
                return None
            if store.get_latest(task.task_id, task.tenant_id) is None:
                return None
            task.options.long_running.enabled = True

        token = task.options.long_running.resume_token
        if not token:
            raw = task.metadata.get(TaskMetadataKey.RESUME_TOKEN)
            token = str(raw) if raw else None

        checkpoint: TaskCheckpoint | None = None
        if token:
            # A named checkpoint that is missing or unreadable is refused, never skipped.
            checkpoint, _ = load_resume_checkpoint(
                store, task_id=task.task_id, tenant_id=task.tenant_id, resume_token=token
            )
        elif _wants_human_resume(task):
            checkpoint = store.get_latest(task.task_id, task.tenant_id)

        if checkpoint is None:
            return None

        latest = store.get_latest(task.task_id, task.tenant_id)
        assert_checkpoint_resume_eligible(
            checkpoint,
            target_task_id=task.task_id,
            target_tenant_id=task.tenant_id,
            latest_checkpoint=latest,
            execution_terminal=execution_terminal,
            execution_lineage_persistence=execution_lineage_persistence,
            require_durable_lineage=require_durable_lineage,
            current_task=task,
            policy_decision=policy_decision,
        )
        assert_checkpoint_resumable(checkpoint, execution_terminal=execution_terminal)

        token = checkpoint.resume_token

        incoming_human = task.options.human.model_copy(deep=True)
        incoming_authority = task.execution_authority
        restored = Task.model_validate(checkpoint.task_snapshot)
        # A resume that rotated the root execution id already prepared the active execution tree on
        # the task (host resume plan). The snapshot only holds the paused root, so keep the prepared one.
        prepared_runtime = task.runtime.orchestration.runtime_checkpoint
        task.state = restored.state
        task.options = restored.options
        task.runtime = restored.runtime
        task.message = restored.message
        task.agent_id = restored.agent_id
        task.context = restored.context
        # The accepted plan of the paused run; a value supplied with the resume request never counts.
        task.metadata.pop(_PLAN_REVISION_CONTEXT_KEY, None)
        if _PLAN_REVISION_CONTEXT_KEY in restored.metadata:
            task.metadata[_PLAN_REVISION_CONTEXT_KEY] = restored.metadata[_PLAN_REVISION_CONTEXT_KEY]
        task.options.long_running.enabled = True
        task.options.long_running.resume_token = token
        if incoming_human.verdict is not None or incoming_human.response_text is not None:
            task.options.human = incoming_human
        if incoming_authority is not None:
            task.execution_authority = resolve_resume_execution_authority(
                checkpoint,
                task,
            )
        else:
            task.execution_authority = None
        declared_goal = checkpoint.task_snapshot.get("accepted_goal_ref")
        if task.accepted_goal_ref is None and declared_goal is not None:
            task.accepted_goal_ref = GoalRevisionRef(**declared_goal)
        task.runtime.orchestration.checkpoint_id = checkpoint.checkpoint_id
        task.runtime.orchestration.checkpoint_revision = checkpoint.revision
        task.runtime.orchestration.resume_token = checkpoint.resume_token
        task.runtime.orchestration.progress_message = checkpoint.progress_message
        if checkpoint.runtime is not None:
            if _is_rotated_resume_preparation(prepared_runtime, checkpoint.runtime):
                assert prepared_runtime is not None
                apply_runtime_checkpoint_to_task(task, prepared_runtime)
            else:
                apply_runtime_checkpoint_to_task(task, checkpoint.runtime)
        task.sync_metadata()
        return checkpoint

    @staticmethod
    def persist_checkpoint(
        task: Task,
        store: TaskCheckpointPersistence,
        *,
        run_id: str,
        attempt_id: str,
        progress_message: str = "",
        plan: NexusPlan | None = None,
        graph: ExecutionGraph | None = None,
        last_execution: AgentExecutionResult | None = None,
    ) -> TaskCheckpoint:
        expected_revision = task.runtime.orchestration.checkpoint_revision
        runtime = build_runtime_checkpoint(
            task,
            run_id=run_id,
            attempt_id=attempt_id,
            plan=plan,
            graph=graph,
            last_execution=last_execution,
        )
        if task.accepted_goal_ref is not None:
            # The stored goal record is authoritative; a writer holding a fresh or older
            # runtime checkpoint must not drop or replace it (IIS-W2-05).
            latest = store.get_latest(task.task_id, task.tenant_id)
            if latest is not None and latest.runtime is not None and latest.runtime.goal_state is not None:
                runtime = runtime.model_copy(update={"goal_state": latest.runtime.goal_state})
                expected_revision = revision_after_goal_appends(latest, expected_revision)
        assert_checkpoint_persistable(task, runtime)
        existing_token = task.runtime.orchestration.resume_token
        checkpoint = build_task_checkpoint(
            task,
            progress_message=progress_message,
            resume_token=existing_token,
            runtime=runtime,
        )
        saved = store.save(checkpoint, expected_revision=expected_revision)
        task.runtime.orchestration.checkpoint_id = saved.checkpoint_id
        task.runtime.orchestration.checkpoint_revision = saved.revision
        task.runtime.orchestration.resume_token = saved.resume_token
        task.runtime.orchestration.progress_message = progress_message or saved.progress_message
        apply_runtime_checkpoint_to_task(task, runtime)
        task.sync_metadata()
        return saved

    @staticmethod
    def ensure_notifier_configured(task: Task, *, adapter: NotificationAdapter | None = None) -> None:
        """Raise ``IntegrationConfigurationError`` when ``notify_progress`` could not resolve a notifier.

        Pure resolution check with no delivery, so a host can fail closed before it writes any durable state.
        """
        if not LongRunningCoordinator.is_long_running(task):
            return
        _resolve_long_running_notifier(
            adapter=adapter,
            channel=task.options.long_running.notify_channel,
        )

    @staticmethod
    async def notify_progress(
        task: Task,
        *,
        subject: str,
        body: str,
        adapter: NotificationAdapter | None = None,
        extra: dict | None = None,
    ) -> None:
        if not LongRunningCoordinator.is_long_running(task):
            return
        notifier, channel = _resolve_long_running_notifier(
            adapter=adapter,
            channel=task.options.long_running.notify_channel,
        )
        await notifier.notify(
            NotificationMessage(
                channel=channel,
                subject=subject,
                body=body,
                task_id=task.task_id,
                tenant_id=task.tenant_id,
                metadata={
                    "task_state": task.state.value,
                    "resume_token": task.runtime.orchestration.resume_token,
                    "checkpoint_id": task.runtime.orchestration.checkpoint_id,
                    **(extra or {}),
                },
            )
        )

    @staticmethod
    async def notify_partial_result(
        task: Task,
        *,
        progress_message: str,
        partial_payload: dict | None = None,
        last_step_summary: str | None = None,
        adapter: NotificationAdapter | None = None,
    ) -> None:
        if not LongRunningCoordinator.is_long_running(task):
            return
        notifier, channel = _resolve_long_running_notifier(
            adapter=adapter,
            channel=task.options.long_running.notify_channel,
        )
        message = build_partial_result_notification_message(
            task,
            progress_message=progress_message,
            channel=channel,
            partial_payload=partial_payload,
            last_step_summary=last_step_summary,
        )
        await notifier.notify(message)

    @staticmethod
    async def notify_hitl_pause(
        task: Task,
        *,
        progress_message: str,
        adapter: NotificationAdapter | None = None,
    ) -> None:
        if not LongRunningCoordinator.is_long_running(task):
            return
        notifier, channel = _resolve_long_running_notifier(
            adapter=adapter,
            channel=task.options.long_running.notify_channel,
        )
        message = build_hitl_pause_notification_message(
            task,
            progress_message=progress_message,
            channel=channel,
        )
        await notifier.notify(message)

    @staticmethod
    async def notify_escalation(
        task: Task,
        *,
        outcome: EscalationOutcome,
        progress_message: str,
        adapter: NotificationAdapter | None = None,
    ) -> None:
        if not LongRunningCoordinator.is_long_running(task):
            return
        notifier, channel = _resolve_long_running_notifier(
            adapter=adapter,
            channel=task.options.long_running.notify_channel,
        )
        message = build_escalation_notification_message(
            task,
            outcome=outcome,
            progress_message=progress_message,
            channel=channel,
        )
        await notifier.notify(message)

    @staticmethod
    def paused_states() -> frozenset[TaskState]:
        return frozenset(
            {
                TaskState.WAITING_FOR_HUMAN,
                TaskState.WAITING_FOR_RESOURCES,
                TaskState.NEEDS_MORE_INFORMATION,
            }
        )
