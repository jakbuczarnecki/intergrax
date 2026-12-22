# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Long-running checkpoint helpers for NexusLoop (Phase Q-N.1)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Protocol  # noqa: UP035 (COMPAT-X line pin)

from intergrax.contracts.agent_execution_result import AgentExecutionResult
from intergrax.contracts.executed_step_collector import mark_run_resumed
from intergrax.contracts.execution_identity import (
    peek_active_execution_identity,
    validate_attempt_id,
    validate_run_id,
)
from intergrax.contracts.execution_phase import ExecutionPhase
from intergrax.contracts.structured_json_value import normalize_structured_json_object
from intergrax.runtime.events.runtime_event import RuntimeEvent, RuntimeEventType
from intergrax.runtime.events.trace_bridge import runtime_event_from_task_notification
from intergrax.runtime.execution.execution_terminal.service import ExecutionTerminalService
from intergrax.runtime.human.pause import (
    ClaimedHumanAnswer,
    HumanApprovalResolutionError,
    HumanPauseCoordinator,
)
from intergrax.runtime.long_running.checkpoint_resume_validation import (
    CheckpointResumeEligibility,
    CheckpointResumeValidationError,
)
from intergrax.runtime.long_running.coordinator import LongRunningCoordinator
from intergrax.runtime.long_running.notification import NotificationAdapter
from intergrax.runtime.long_running.persistence_contract import (
    TaskCheckpointPersistence,
    TaskCheckpointReader,
)
from intergrax.runtime.nexus.execution.execution_graph import ExecutionGraph
from intergrax.runtime.nexus.planning.task_planner import NexusPlan
from intergrax.runtime.task.task import Task

if TYPE_CHECKING:
    from intergrax.contracts.execution_lineage import ExecutionLineagePersistence


class RuntimeEventPublisher(Protocol):
    async def __call__(self, event: RuntimeEvent, *, task: Task | None = None) -> None: ...


async def maybe_restore_long_running(
    task: Task,
    *,
    checkpoint_store: TaskCheckpointReader | None,
    publish: RuntimeEventPublisher,
    notification_adapter: NotificationAdapter | None,
    run_id: str,
    execution_terminal: ExecutionTerminalService | None = None,
    admit_answer: Callable[[Task], ClaimedHumanAnswer | None] | None = None,
) -> ClaimedHumanAnswer | None:
    if checkpoint_store is None:
        return None
    try:
        restored = LongRunningCoordinator.restore_if_resuming(
            task,
            checkpoint_store,
            execution_terminal=execution_terminal,
        )
    except CheckpointResumeValidationError as exc:
        answered = HumanPauseCoordinator.verdict_from_task(task) is not None
        if not answered or exc.result.eligibility is not CheckpointResumeEligibility.REJECT_TERMINAL:
            raise
        raise HumanApprovalResolutionError("human approval already resolved") from exc
    if restored is None:
        return None
    # Raises before anything announces a resume: a refused answer leaves no trace (AFS-W7-05).
    claimed = None if admit_answer is None else admit_answer(task)
    mark_run_resumed()
    if restored.runtime is not None:
        resolved_attempt_id = restored.runtime.attempt_id
    else:
        active_identity = peek_active_execution_identity()
        if active_identity is None:
            raise RuntimeError("attempt_id required for long-running restore event")
        resolved_attempt_id = active_identity[1]
    validated_run_id = validate_run_id(run_id)
    validated_attempt_id = validate_attempt_id(resolved_attempt_id)
    await publish(
        runtime_event_from_task_notification(
            task,
            run_id=validated_run_id,
            attempt_id=validated_attempt_id,
            message="long-running task restored from checkpoint",
            event_type=RuntimeEventType.RESUMED,
            phase=ExecutionPhase.HUMAN_APPROVAL,
            payload_raw={
                "checkpoint_id": restored.checkpoint_id,
                "resume_token": restored.resume_token,
            },
        ),
        task=task,
    )
    await LongRunningCoordinator.notify_progress(
        task,
        subject="Task resumed",
        body=restored.progress_message or "checkpoint restored",
        adapter=notification_adapter,
    )
    return claimed


async def maybe_checkpoint_long_running(
    task: Task,
    *,
    checkpoint_store: TaskCheckpointPersistence | None,
    publish: RuntimeEventPublisher,
    notification_adapter: NotificationAdapter | None,
    progress_message: str,
    run_id: str,
    attempt_id: str,
    plan: NexusPlan | None = None,
    graph: object | None = None,
    last_execution: AgentExecutionResult | None = None,
    execution_lineage_persistence: ExecutionLineagePersistence | None = None,
) -> None:
    if checkpoint_store is None or not LongRunningCoordinator.should_checkpoint(task):
        return
    graph_obj = graph if isinstance(graph, ExecutionGraph) else None
    checkpoint = LongRunningCoordinator.persist_checkpoint(
        task,
        checkpoint_store,
        run_id=run_id,
        attempt_id=attempt_id,
        progress_message=progress_message,
        plan=plan,
        graph=graph_obj,
        last_execution=last_execution,
    )
    if execution_lineage_persistence is not None:
        from intergrax.runtime.execution.lineage.seal import (
            close_active_lineage_segment_for_resume,
        )

        close_active_lineage_segment_for_resume(execution_lineage_persistence)
    from intergrax.runtime.long_running.partial_results import partial_result_from_checkpoint

    partial = partial_result_from_checkpoint(checkpoint)
    validated_run_id = validate_run_id(run_id)
    validated_attempt_id = validate_attempt_id(attempt_id)
    await publish(
        runtime_event_from_task_notification(
            task,
            run_id=validated_run_id,
            attempt_id=validated_attempt_id,
            message="long-running checkpoint saved",
            event_type=RuntimeEventType.PAUSED,
            phase=ExecutionPhase.HUMAN_APPROVAL,
            payload_raw={
                "checkpoint_id": checkpoint.checkpoint_id,
                "resume_token": checkpoint.resume_token,
                "progress_message": progress_message,
            },
        ),
        task=task,
    )
    await publish(
        runtime_event_from_task_notification(
            task,
            run_id=validated_run_id,
            attempt_id=validated_attempt_id,
            message=progress_message or "task progress",
            event_type=RuntimeEventType.TASK_PROGRESS,
            phase=ExecutionPhase.STEP_EXECUTION,
            payload_raw=normalize_structured_json_object(
                partial.model_dump(mode="json"),
                field_name="task_progress_payload",
            ),
        ),
        task=task,
    )
    if task.runtime.governance.human_request is not None:
        await LongRunningCoordinator.notify_hitl_pause(
            task,
            progress_message=progress_message,
            adapter=notification_adapter,
        )
    else:
        await LongRunningCoordinator.notify_partial_result(
            task,
            progress_message=progress_message,
            partial_payload=partial.partial_payload,
            last_step_summary=partial.last_step_summary,
            adapter=notification_adapter,
        )
