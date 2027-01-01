# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Nexus task result assembly (Phase Q-N.1 decomposition)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from intergrax.contracts.agent_execution_result import AgentExecutionResult
from intergrax.contracts.agent_run_enums import AgentRunStatus
from intergrax.contracts.decision_authoritative_exposure import (
    AuthoritativeDecisionExposure,
)
from intergrax.contracts.run_artifact_bundle import RUN_ARTIFACT_BUNDLE_METADATA_KEY
from intergrax.contracts.runtime_cost import aggregate_execution_metrics
from intergrax.contracts.task_metadata_keys import (
    TaskMetadataKey,
    TaskResultMetadataKey,
)
from intergrax.contracts.validation import ValidationResult
from intergrax.runtime.events.event_bus import RuntimeEventBus
from intergrax.runtime.human.pause import HumanPauseCoordinator
from intergrax.runtime.human.request_contract import human_request_event_payload
from intergrax.runtime.nexus.orchestration.application_run_summary_builder import (
    build_application_run_summary,
)
from intergrax.runtime.nexus.orchestration.goal_completion import (
    GOAL_COMPLETION_METADATA_KEY,
    GoalCompletionProjection,
    GoalProjectionBindingError,
)
from intergrax.runtime.nexus.orchestration.run_artifact_bundle_builder import (
    build_run_artifact_bundle,
)
from intergrax.runtime.nexus.orchestration.workspace_cleanup import (
    cleanup_sandbox_for_task,
    cleanup_shadow_for_task,
    clear_isolation_refs_in_task_env_state,
)
from intergrax.runtime.nexus.planning.task_planner import NexusPlan
from intergrax.runtime.nexus.response.final_response_composer import (
    FinalResponseComposer,
)
from intergrax.runtime.nexus.retry.retry_engine import RetryRecord
from intergrax.runtime.sandbox.manager import SandboxSessionManager
from intergrax.runtime.sandbox.sandbox_runtime import SANDBOX_SESSION_ID_KEY
from intergrax.runtime.task.task import Task, TaskResult
from intergrax.runtime.task.task_contract import (
    TaskExecutionMetrics,
    TaskIsolationSummary,
    TaskOrchestrationSummary,
    TaskResultSummary,
    TaskRetryRecord,
    TaskValidationSummary,
)
from intergrax.runtime.task.task_state import (
    ControlledStopReason,
    TaskState,
    task_states_for_stop_reason,
)
from intergrax.runtime.task.task_trace import TaskTraceEmitter
from intergrax.runtime.workspace.manager import ShadowWorkspaceManager
from intergrax.runtime.workspace.shadow_workspace import SHADOW_WORKSPACE_ID_KEY
from intergrax.utils.time_provider import SystemTimeProvider

if TYPE_CHECKING:
    from intergrax.contracts.execution_identity import RunId


def _unverified_goal_run_status(state: TaskState) -> AgentRunStatus:
    """Run status of a task with an unverified goal; it agrees with the task state."""
    if state is TaskState.CANCELLED:
        return AgentRunStatus.CANCELLED
    waiting = task_states_for_stop_reason(ControlledStopReason.WAITING_FOR_HUMAN)
    if state in waiting or state is TaskState.WAITING_FOR_RESOURCES:
        return AgentRunStatus.PAUSED
    return AgentRunStatus.FAILED


def build_nexus_task_result(
    task: Task,
    trace_emitter: TaskTraceEmitter,
    *,
    answer: str,
    executions: list[AgentExecutionResult],
    validation: ValidationResult,
    plan: NexusPlan | None,
    retry_records: list[RetryRecord],
    graph_id: str,
    composer: FinalResponseComposer,
    event_bus: RuntimeEventBus,
    shadow_manager: ShadowWorkspaceManager,
    sandbox_manager: SandboxSessionManager,
    run_id: RunId | None = None,
    authoritative_decision_exposure: AuthoritativeDecisionExposure[AgentExecutionResult] | None = None,
    runtime_events_count: int | None = None,
    goal_completion: GoalCompletionProjection | None = None,
) -> TaskResult:
    if goal_completion is not None:
        _require_goal_completion_matches(task, goal_completion)
    primary = executions[-1] if executions else None
    composer_meta = composer.compose_metadata(
        executions,
        classification=task.classification or "",
        plan_id=plan.plan_id if plan else "",
        retry_count=len(retry_records),
    )
    execution_metrics = aggregate_execution_metrics(executions)

    gov_human_request = None
    gov = task.runtime.governance
    if gov.human_request is not None:
        gov_human_request = human_request_event_payload(
            gov.human_request,
            created_at_utc=gov.human_request_created_at,
            expires_at_utc=gov.human_request_expires_at,
        )
    elif executions and executions[-1].human_request:
        gov_human_request = human_request_event_payload(
            executions[-1].human_request,
            created_at_utc=SystemTimeProvider.utc_now().isoformat(),
        )

    isolation = TaskIsolationSummary()
    if primary and primary.structured_data.get(SHADOW_WORKSPACE_ID_KEY):
        isolation.shadow_workspace_id = str(primary.structured_data[SHADOW_WORKSPACE_ID_KEY])
        artifact_count = primary.structured_data.get("shadow_artifact_count")
        if artifact_count is not None:
            isolation.shadow_artifact_count = int(artifact_count)

    if primary and primary.structured_data.get(SANDBOX_SESSION_ID_KEY):
        isolation.sandbox_session_id = str(primary.structured_data[SANDBOX_SESSION_ID_KEY])
        operation_count = primary.structured_data.get("sandbox_operation_count")
        if operation_count is not None:
            isolation.sandbox_operation_count = int(operation_count)

    resolved_runtime_events = runtime_events_count if runtime_events_count is not None else 0
    summary = TaskResultSummary(
        validation=TaskValidationSummary(
            valid=validation.valid,
            errors=list(validation.errors),
            warnings=list(validation.warnings),
        ),
        metrics=TaskExecutionMetrics(
            cost=execution_metrics.cost,
            total_tokens=execution_metrics.total_tokens,
            unmeasured_executions=execution_metrics.unmeasured_executions,
            runtime_events=resolved_runtime_events,
            task_trace_events=len(trace_emitter.events),
        ),
        isolation=isolation,
        orchestration=TaskOrchestrationSummary(
            classification=composer_meta.get("classification", ""),
            plan_id=composer_meta.get("plan_id", ""),
            graph_id=graph_id,
            graph_node_count=len(plan.steps) if plan else 0,
            agent_count=composer_meta.get("agent_count", 0),
            agent_ids=list(composer_meta.get("agent_ids") or []),
            retry_count=composer_meta.get("retry_count", 0),
            retries=[
                TaskRetryRecord(
                    attempt=r.attempt,
                    agent_id=r.agent_id,
                    alternate_agent_id=r.alternate_agent_id,
                    reason=r.reason,
                )
                for r in retry_records
            ],
            all_completed=bool(composer_meta.get("all_completed")),
        ),
        escalation_level=HumanPauseCoordinator.escalation_level(task),
        escalation_chain=list(task.runtime.governance.escalation_chain),
        governance_human_request=gov_human_request,
        checkpoint_id=task.runtime.orchestration.checkpoint_id,
        resume_token=task.runtime.orchestration.resume_token,
        progress_message=task.runtime.orchestration.progress_message,
    )

    artifact_bundle = build_run_artifact_bundle(
        task=task,
        graph_id=graph_id,
        executions=executions,
        shadow_manager=shadow_manager,
        sandbox_manager=sandbox_manager,
    )
    bundle_payload = artifact_bundle.model_dump(mode="json")

    cleanup_shadow_for_task(task, executions, shadow_manager=shadow_manager)
    cleanup_sandbox_for_task(task, executions, sandbox_manager=sandbox_manager)
    clear_isolation_refs_in_task_env_state(task)

    task.sync_metadata()
    result = TaskResult(
        task_id=task.task_id,
        run_id=run_id or (primary.run_id if primary else None),
        state=task.state,
        answer=answer,
        agent_id=primary.agent_id if primary else task.agent_id,
        execution_result=primary,
        summary=summary,
        authoritative_decision_exposure=authoritative_decision_exposure,
        metadata=dict(composer_meta),
    )
    for key in (
        TaskMetadataKey.GOVERNANCE_HUMAN_REQUEST,
        TaskMetadataKey.HUMAN_REQUEST_CREATED_AT,
        TaskMetadataKey.HUMAN_REQUEST_EXPIRES_AT,
    ):
        if key in task.metadata:
            result.metadata[key] = task.metadata[key]
    if plan and plan.plan_metadata:
        result.metadata.update(plan.plan_metadata)
    app_summary = build_application_run_summary(
        task_id=task.task_id,
        graph_id=graph_id,
        executions=executions,
    )
    # The last agent result alone must not report an unverified goal as succeeded.
    if (
        goal_completion is not None
        and not goal_completion.verified
        and app_summary.terminal_status is AgentRunStatus.SUCCEEDED
    ):
        app_summary.terminal_status = _unverified_goal_run_status(task.state)
    app_summary.metadata[RUN_ARTIFACT_BUNDLE_METADATA_KEY] = bundle_payload
    result.metadata[TaskResultMetadataKey.APPLICATION_RUN_SUMMARY] = app_summary.model_dump(mode="json")
    result.metadata[TaskResultMetadataKey.RUN_ARTIFACT_BUNDLE] = bundle_payload
    if goal_completion is not None:
        result.metadata[GOAL_COMPLETION_METADATA_KEY] = goal_completion.to_metadata()
    result.sync_metadata()
    return result


def _require_goal_completion_matches(task: Task, goal_completion: GoalCompletionProjection) -> None:
    if (goal_completion.execution.task_id, goal_completion.tenant_id) != (task.task_id, task.tenant_id):
        raise GoalProjectionBindingError("goal completion belongs to another task or tenant")
    if task.state is TaskState.COMPLETED and not goal_completion.verified:
        raise GoalProjectionBindingError("a task with an incomplete goal cannot be reported as completed")


def apply_runtime_events_metric_to_task_result(
    result: TaskResult,
    runtime_events_count: int,
) -> TaskResult:
    """Attach bus-accepted runtime event count to any final ``TaskResult``."""
    if result.summary.metrics.runtime_events == runtime_events_count:
        return result
    metrics = result.summary.metrics.model_copy(
        update={"runtime_events": runtime_events_count},
    )
    summary = result.summary.model_copy(update={"metrics": metrics})
    return result.model_copy(update={"summary": summary})


__all__ = ["apply_runtime_events_metric_to_task_result", "build_nexus_task_result"]
