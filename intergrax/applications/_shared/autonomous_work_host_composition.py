# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Give the Autonomous Work goal path a host on top of :class:`HostTaskExecution`.

Opt-in: without settings nothing is composed. ``build_harness_host_runtime(autonomous_work=...)``
is the caller; the runtime it returns closes the repositories (a failed build leaves them to the
application).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from intergrax.applications._shared.autonomous_work_goal_wiring import compose_autonomous_work_goals
from intergrax.autonomous_work.execution_authority_admission import (
    CollaborativeWorkAuthorityResolverPort,
)
from intergrax.autonomous_work.goal_evaluation_ports import (
    GoalEvaluationCadenceResolver,
    GoalProgressProjectionResolver,
    WorkerGoalEvaluator,
)
from intergrax.autonomous_work.persistence import AutonomousWorkRepositories
from intergrax.autonomous_work.recovery_orchestration_ports import (
    HumanDecisionRequestPort,
    WorkerEscalationPort,
    WorkerRecoveryReplanPort,
)
from intergrax.autonomous_work.worker_budget_ports import (
    ExecutionUsageProvider,
    WorkerBudgetProfileResolver,
)
from intergrax.contracts.admitted_root_governance_identity import AdmittedRootGovernanceIdentity
from intergrax.contracts.execution.execution_terminal_outcome_by_execution_id import (
    ExecutionTerminalOutcomeByExecutionIdReadPort,
    ExecutionTerminalOutcomeByExecutionIdStore,
)
from intergrax.contracts.root_execution_launch import (
    RootExecutionLaunchRequest,
    RootExecutionLaunchResult,
)
from intergrax.integrations.contracts.base import IntegrationConfigurationError
from intergrax.integrations.contracts.document_store import ConditionalDocumentStore
from intergrax.integrations.contracts.document_store_process_durability import (
    document_store_survives_process_restart,
)
from intergrax.runtime.execution.document_store_execution_terminal_outcome_by_execution_id import (
    DocumentStoreExecutionTerminalOutcomeByExecutionIdStore,
)
from intergrax.runtime.execution.execution_terminal_outcome_by_execution_id import (
    InMemoryExecutionTerminalOutcomeByExecutionIdStore,
    build_canonical_execution_outcome_reader,
)
from intergrax.runtime.execution.host_task import HostTaskExecution
from intergrax.runtime.execution.request import ExecutionRequest
from intergrax.runtime.execution.task_adapter import TaskExecutionInput
from intergrax.runtime.task.task import Task, TaskResult

if TYPE_CHECKING:
    from intergrax.applications._shared.autonomous_work_goal_wiring import _AutonomousWorkGoals

type TaskForExecution = Callable[
    [ExecutionRequest[TaskExecutionInput, TaskResult], AdmittedRootGovernanceIdentity],
    Task,
]


@dataclass(frozen=True, slots=True)
class HostAutonomousWorkSettings:
    """What a host must supply to turn persistent goals on; nothing has a default owner."""

    workspace_id: str
    repositories: AutonomousWorkRepositories
    authority_resolver: CollaborativeWorkAuthorityResolverPort
    budget_profile_resolver: WorkerBudgetProfileResolver
    cadence_resolver: GoalEvaluationCadenceResolver
    progress_projection_resolver: GoalProgressProjectionResolver
    goal_evaluator: WorkerGoalEvaluator
    task_for_execution: TaskForExecution
    """Names the host Task that one dispatched request runs under."""
    execution_outcome_read_port: ExecutionTerminalOutcomeByExecutionIdReadPort | None = None
    replan_port: WorkerRecoveryReplanPort | None = None
    human_decision_port: HumanDecisionRequestPort | None = None
    escalation_port: WorkerEscalationPort | None = None
    usage_provider: ExecutionUsageProvider | None = None
    production_mode: bool = True
    clock: Callable[[], datetime] | None = None


class HostTaskRootExecutionLaunchPort:
    """Root launch port for worker dispatch, over the host's own execution."""

    __slots__ = ("_execution", "_task_for_execution")

    def __init__(self, execution: HostTaskExecution, task_for_execution: TaskForExecution) -> None:
        self._execution = execution
        self._task_for_execution = task_for_execution

    async def launch(
        self,
        request: RootExecutionLaunchRequest[ExecutionRequest[TaskExecutionInput, TaskResult]],
    ) -> RootExecutionLaunchResult[TaskResult]:
        task = self._task_for_execution(request.payload, request.admitted_governance_identity)
        return await self._execution.launch_root_execution(task, request)


def resolve_host_execution_outcome_store(
    *,
    settings: HostAutonomousWorkSettings | None,
    document_store: object,
    production_mode: bool,
) -> ExecutionTerminalOutcomeByExecutionIdStore | None:
    """Where the host execution records its endings; ``None`` leaves the outcome port unbound.

    A supplied read port that is itself a store is the one written; a read-only port has its
    own writer. Production never falls back to process-local or non-durable records.
    """
    if settings is None:
        return None
    supplied = settings.execution_outcome_read_port
    if supplied is not None:
        return supplied if isinstance(supplied, ExecutionTerminalOutcomeByExecutionIdStore) else None
    durable_required = production_mode or settings.production_mode
    if isinstance(document_store, ConditionalDocumentStore):
        if durable_required and not document_store_survives_process_restart(document_store):
            return None
        return DocumentStoreExecutionTerminalOutcomeByExecutionIdStore(document_store)
    return None if durable_required else InMemoryExecutionTerminalOutcomeByExecutionIdStore()


def compose_host_autonomous_work(
    *,
    execution: HostTaskExecution,
    tenant_id: str,
    settings: HostAutonomousWorkSettings | None,
) -> _AutonomousWorkGoals[TaskExecutionInput, TaskResult] | None:
    """Compose persistent goals for one host; ``None`` settings keep them off."""
    if settings is None:
        return None
    if settings.task_for_execution is None:
        raise IntegrationConfigurationError("autonomous work requires task_for_execution")
    read_port = settings.execution_outcome_read_port
    if read_port is None:
        read_port = execution.terminal_outcome_store
    return compose_autonomous_work_goals(
        tenant_id=tenant_id,
        workspace_id=settings.workspace_id,
        repositories=settings.repositories,
        authority_resolver=settings.authority_resolver,
        budget_profile_resolver=settings.budget_profile_resolver,
        root_execution_launcher=HostTaskRootExecutionLaunchPort(execution, settings.task_for_execution),
        cadence_resolver=settings.cadence_resolver,
        progress_projection_resolver=settings.progress_projection_resolver,
        goal_evaluator=settings.goal_evaluator,
        production_mode=settings.production_mode,
        clock=settings.clock,
        usage_provider=settings.usage_provider,
        replan_port=settings.replan_port,
        human_decision_port=settings.human_decision_port,
        escalation_port=settings.escalation_port,
        execution_outcome_reader=(None if read_port is None else build_canonical_execution_outcome_reader(read_port)),
    )


__all__ = [
    "HostAutonomousWorkSettings",
    "HostTaskRootExecutionLaunchPort",
    "TaskForExecution",
    "compose_host_autonomous_work",
    "resolve_host_execution_outcome_store",
]
