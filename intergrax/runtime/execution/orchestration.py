# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Orchestration execution backend routed through Nexus (UE-9D)."""

from __future__ import annotations

from typing import Protocol, TypeVar

from intergrax.contracts.admitted_root_governance_identity import AdmittedRootGovernanceIdentity
from intergrax.contracts.delegation_authority import (
    resolve_root_parent_execution_authority,
)
from intergrax.contracts.execution_identity import (
    AttemptId,
    RunId,
    require_active_execution_id,
    require_active_execution_identity,
)
from intergrax.runtime.execution.active_execution_resume import (
    ActiveExecutionResumePlan,
    bind_active_execution_resume_plan,
    reset_active_execution_resume_plan,
)
from intergrax.runtime.execution.authority.goal_admission import (
    attach_goal_admission_evidence,
    goal_refused_task_result,
    goal_workspace_refusal,
    root_goal_admission_refusal,
)
from intergrax.runtime.execution.authority.goal_binding import (
    AcceptedGoalSource,
    GoalAdmissionRefusal,
)
from intergrax.runtime.execution.budget.ledger import ExecutionBudgetLedgerFactory
from intergrax.runtime.execution.decision_lifecycle_host import (
    CanonicalDecisionLifecycleHost,
    DecisionLifecycleHost,
)
from intergrax.runtime.execution.execution_terminal.persistence import (
    terminal_outcome_from_task_state,
)
from intergrax.runtime.execution.failure_evidence.runtime_event_recorder import (
    RuntimeEventExecutionFailureEvidenceRecorder,
)
from intergrax.runtime.execution.host_task_terminal_publisher import (
    HostTaskTerminalPublisher,
)
from intergrax.runtime.execution.identity_authority import RootTaskIdentity
from intergrax.runtime.execution.nexus_host_task_terminal import (
    build_nexus_root_orchestration_terminal_publisher,
)
from intergrax.runtime.execution.protected_work_admission import TaskMetadataCancellationView
from intergrax.runtime.execution.request import ExecutionCapability, ExecutionRequest
from intergrax.runtime.execution.runtime import (
    ExecutionRuntime,
    RootExecutionContext,
    resolve_root_task_identity,
)
from intergrax.runtime.execution.strategy_router import StrategyExecutionRouter
from intergrax.runtime.execution.task_adapter import (
    TaskExecutionInput,
    execution_request_from_task,
)
from intergrax.runtime.human.pause import HumanApprovalResolutionError
from intergrax.runtime.long_running.checkpoint_builder import (
    apply_runtime_checkpoint_to_task,
    build_task_checkpoint_resume_plan,
    prepare_task_for_checkpoint_resume,
)
from intergrax.runtime.long_running.checkpoint_resume_validation import (
    CheckpointResumeEligibility,
    CheckpointResumeValidationError,
    CheckpointResumeValidationResult,
    assert_checkpoint_resume_eligible,
)
from intergrax.runtime.long_running.models import TaskCheckpoint
from intergrax.runtime.long_running.resume_planner import (
    execution_identity_from_checkpoint,
)
from intergrax.runtime.nexus.budget.budget_models import RunBudget
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.task.task import Task, TaskResult, TaskState

_ORCHESTRATION_CAPABILITIES = frozenset({ExecutionCapability.ORCHESTRATION})


def _default_root_decision_lifecycle_host() -> DecisionLifecycleHost:
    return CanonicalDecisionLifecycleHost()


def _assert_task_governance_tenant_alignment(
    task: Task,
    admitted_governance_identity: AdmittedRootGovernanceIdentity | None,
) -> None:
    if admitted_governance_identity is None:
        return
    if admitted_governance_identity.tenant_id != task.tenant_id:
        raise CheckpointResumeValidationError(
            CheckpointResumeValidationResult(
                eligibility=CheckpointResumeEligibility.REJECT_TENANT,
                reason=(
                    "admitted governance tenant mismatch with task tenant: "
                    f"{admitted_governance_identity.tenant_id!r} != {task.tenant_id!r}"
                ),
            ),
        )


def assert_root_execution_resume_checkpoint_admitted(
    task: Task,
    resume_checkpoint: TaskCheckpoint,
    *,
    target_run_id: RunId,
    admitted_governance_identity: AdmittedRootGovernanceIdentity | None = None,
) -> None:
    """Supply Execution context to canonical checkpoint resume eligibility (B3D)."""
    _assert_task_governance_tenant_alignment(task, admitted_governance_identity)
    assert_checkpoint_resume_eligible(
        resume_checkpoint,
        target_task_id=task.task_id,
        target_tenant_id=task.tenant_id,
        target_run_id=target_run_id,
        current_task=task,
    )


OutputT = TypeVar("OutputT")


class NexusOrchestrationPort(Protocol):
    async def handle_task(
        self,
        task: Task,
        *,
        run_id: RunId,
        attempt_id: AttemptId | None = None,
    ) -> TaskResult: ...


class OrchestrationExecutor:
    """Orchestration execution backend behind :class:`ExecutionBoundary`."""

    __slots__ = ("_nexus_loop",)

    def __init__(self, nexus_loop: NexusOrchestrationPort) -> None:
        self._nexus_loop = nexus_loop

    async def execute(self, task: Task) -> TaskResult:
        run_id, attempt_id = require_active_execution_identity()
        require_active_execution_id()

        return await self._nexus_loop.handle_task(
            task,
            run_id=run_id,
            attempt_id=attempt_id,
        )


class _RootTaskTerminalPublishingDelegate:
    """Publish terminal runtime events (and diagnostics) on success or failure."""

    __slots__ = ("_inner", "_terminal_publisher", "_task")

    def __init__(
        self,
        inner: TaskBoundOrchestrationDelegate,
        *,
        terminal_publisher: HostTaskTerminalPublisher,
        task: Task,
    ) -> None:
        self._inner = inner
        self._terminal_publisher = terminal_publisher
        self._task = task

    async def _publish_terminal(self, state: TaskState, *, agent_id: str | None) -> None:
        if terminal_outcome_from_task_state(state) is None:
            return
        run_id, attempt_id = require_active_execution_identity()
        execution_id = require_active_execution_id()
        terminal_task = self._task.model_copy(
            update={"state": state, "agent_id": agent_id or self._task.agent_id},
        )
        await self._terminal_publisher.publish_terminal(
            terminal_task,
            run_id=run_id,
            attempt_id=attempt_id,
            execution_id=execution_id,
        )

    async def execute(
        self,
        request: ExecutionRequest[TaskExecutionInput, TaskResult],
    ) -> TaskResult:
        try:
            result = await self._inner.execute(request)
        except HumanApprovalResolutionError:
            raise  # A refused answer ends nothing: the task still waits for a human.
        except Exception:
            await self._publish_terminal(TaskState.FAILED, agent_id=self._task.agent_id)
            raise
        await self._publish_terminal(result.state, agent_id=result.agent_id)
        return result


class TaskBoundOrchestrationDelegate:
    """Routes canonical orchestration requests to Nexus using the bound root Task."""

    __slots__ = ("_task", "_executor")

    def __init__(self, task: Task, executor: OrchestrationExecutor) -> None:
        self._task = task
        self._executor = executor

    async def execute(
        self,
        request: ExecutionRequest[TaskExecutionInput, TaskResult],
    ) -> TaskResult:
        del request
        return await self._executor.execute(self._task)


async def execute_root_task(
    task: Task,
    *,
    nexus_loop: NexusLoop,
    identity: RootTaskIdentity,
    admitted_governance_identity: AdmittedRootGovernanceIdentity | None = None,
    resume_checkpoint: TaskCheckpoint | None = None,
    ledger_factory: ExecutionBudgetLedgerFactory | None = None,
    run_budget: RunBudget | None = None,
    accepted_goal_source: AcceptedGoalSource | None = None,
) -> TaskResult:
    """execute_root_task: INTERNAL CERTIFIED HARNESS ENTRY (scheduler / resume bridge)."""
    _assert_task_governance_tenant_alignment(task, admitted_governance_identity)
    goal_ref = task.accepted_goal_ref
    goal_refusal = root_goal_admission_refusal(
        task,
        source=accepted_goal_source,
        resume_checkpoint=resume_checkpoint,
    ) or goal_workspace_refusal(task)
    if goal_refusal is None and goal_ref is not None and admitted_governance_identity is None:
        goal_refusal = GoalAdmissionRefusal.WORKSPACE_UNAVAILABLE
    if goal_refusal is not None:
        return goal_refused_task_result(task, identity.run_id, goal_refusal)
    if resume_checkpoint is not None:
        assert_root_execution_resume_checkpoint_admitted(
            task,
            resume_checkpoint,
            target_run_id=identity.run_id,
            admitted_governance_identity=admitted_governance_identity,
        )
    segment_predecessor_root_execution_id = None
    resume_plan_token = None
    if resume_checkpoint is not None and resume_checkpoint.runtime is not None:
        _checkpoint_run_id, checkpoint_attempt_id = execution_identity_from_checkpoint(resume_checkpoint)
        resume_checkpoint.runtime.validate_canonical()
        checkpoint_tree = resume_checkpoint.runtime.execution_tree
        checkpoint_root_execution_id = next(
            entry.execution_id for entry in checkpoint_tree.entries if entry.parent_execution_id is None
        )
        if identity.attempt_id != checkpoint_attempt_id or identity.execution_id != checkpoint_root_execution_id:
            if identity.execution_id != checkpoint_root_execution_id:
                segment_predecessor_root_execution_id = checkpoint_root_execution_id
            resume_plan = build_task_checkpoint_resume_plan(
                task,
                resume_checkpoint,
                active_attempt_id=identity.attempt_id,
                active_root_execution_id=identity.execution_id,
            )
            prepare_task_for_checkpoint_resume(
                task,
                resume_checkpoint,
                active_attempt_id=identity.attempt_id,
                active_root_execution_id=identity.execution_id,
                resume_plan=resume_plan,
            )
            resume_plan_token = bind_active_execution_resume_plan(
                ActiveExecutionResumePlan(plan=resume_plan),
            )
        elif task.runtime.orchestration.runtime_checkpoint is None:
            apply_runtime_checkpoint_to_task(task, resume_checkpoint.runtime)

    request = execution_request_from_task(
        task,
        capabilities=_ORCHESTRATION_CAPABILITIES,
        output_type=TaskResult,
    )
    terminal_publisher = build_nexus_root_orchestration_terminal_publisher(nexus_loop)
    router = StrategyExecutionRouter[
        TaskExecutionInput,
        TaskResult,
        TaskResult,
    ](
        orchestration_executor=_RootTaskTerminalPublishingDelegate(
            TaskBoundOrchestrationDelegate(
                task,
                OrchestrationExecutor(nexus_loop),
            ),
            terminal_publisher=terminal_publisher,
            task=task,
        ),
    )
    failure_recorder = RuntimeEventExecutionFailureEvidenceRecorder(
        nexus_loop.event_bus,
    )
    runtime = ExecutionRuntime[
        ExecutionRequest[TaskExecutionInput, TaskResult],
        TaskResult,
    ](
        router,
        ledger_factory=ledger_factory,
        run_budget=run_budget,
        decision_lifecycle_host=_default_root_decision_lifecycle_host(),
        execution_lineage_persistence=nexus_loop.execution_lineage_persistence,
        failure_evidence_recorder=failure_recorder,
        root_cancellation_view=TaskMetadataCancellationView(
            metadata_source=lambda: task.metadata or {},
        ),
        goal_ref=goal_ref,
    )
    governance_identity = admitted_governance_identity
    tenant_id = task.tenant_id
    root_context = RootExecutionContext(
        run_id=identity.run_id,
        attempt_id=identity.attempt_id,
        execution_id=identity.execution_id,
        authority=resolve_root_parent_execution_authority(task.execution_authority),
        governance_identity=governance_identity,
        tenant_id=tenant_id,
        workspace_id=(governance_identity.workspace_id if governance_identity is not None else None),
        principal_id=(governance_identity.principal_id if governance_identity is not None else None),
        task_id=task.task_id,
        segment_predecessor_root_execution_id=segment_predecessor_root_execution_id,
    )
    try:
        return attach_goal_admission_evidence(
            await runtime.execute(request, root_context),
            goal_ref,
            identity.execution_id,
        )
    finally:
        if resume_plan_token is not None:
            reset_active_execution_resume_plan(resume_plan_token)


__all__ = [
    "NexusOrchestrationPort",
    "OrchestrationExecutor",
    "TaskBoundOrchestrationDelegate",
    "assert_root_execution_resume_checkpoint_admitted",
    "execute_root_task",
    "resolve_root_task_identity",
]
