# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Host task worker execution core for queue-dispatched runs (NPSC-3G)."""

from __future__ import annotations

import asyncio
import concurrent.futures
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from intergrax.contracts.admitted_root_governance_identity import (
    AdmittedRootGovernanceIdentity,
)
from intergrax.contracts.execution_continuation_state_store import (
    ExecutionContinuationStateStore,
)
from intergrax.contracts.execution_identity import AttemptId, TaskId
from intergrax.contracts.host_orchestration_run_retry import HostOrchestrationRunRetrySpec
from intergrax.contracts.run_budget import RunBudget
from intergrax.contracts.runtime_execution_admission import (
    RootExecutionAuthorityAdmissionPort,
)
from intergrax.queueing.worker.registry import (
    mark_background_task_declares_external_side_effects,
    mark_background_task_external_effects_via_runtime_tool_invoker,
)
from intergrax.runtime.background_execution.bootstrap import BackgroundExecutionIdentity
from intergrax.runtime.background_execution.identity_admission import (
    assert_handler_run_id_matches_identity,
    assert_payload_run_id_consistent,
)
from intergrax.runtime.execution.application_environment_context_composition import (
    ContextManager,
)
from intergrax.runtime.execution.budget.ledger import ExecutionBudgetLedgerFactory
from intergrax.runtime.execution.budget.persistence import RunBudgetPersistence
from intergrax.runtime.execution.deadline_authority import ExecutionDeadlineAuthorityResolver
from intergrax.runtime.execution.decision_finalization_persistence import (
    DecisionFinalizationPersistence,
)
from intergrax.runtime.execution.execution_terminal import ExecutionTerminalService
from intergrax.runtime.execution.host_task import HostTaskExecution, HostTaskExecutionPort
from intergrax.runtime.execution.worker_host_task_execution_composition import (
    build_worker_host_task_execution_from_registry,
)
from intergrax.runtime.human.persistence_contract import HumanDecisionPersistence
from intergrax.runtime.long_running.coordinator import LongRunningCoordinator
from intergrax.runtime.long_running.models import TaskCheckpoint
from intergrax.runtime.long_running.persistence_contract import (
    TaskCheckpointPersistence,
)
from intergrax.runtime.long_running.resume_planner import (
    execution_identity_from_checkpoint,
)
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.host_tenant_gate import TenantBoundHostTaskExecution
from intergrax.runtime.task.task import Task
from intergrax.runtime.task.task_run_bridge import (
    task_from_execution_request,
    task_result_to_payload,
)
from intergrax.runtime.task.worker_payload import decode_execution_request
from intergrax.tools.execution_models import ToolExecutionError, ToolExecutionResult
from intergrax.utils.egress_http_clients import submit_in_context

TaskEnricher = Callable[[Task], Task]


def _run_coro_sync(coro):
    """Run async host execution work from Celery's synchronous worker handler."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        return submit_in_context(executor, asyncio.run, coro).result()


class NexusTaskWorkerOutput(BaseModel):
    """Worker handler output returned through Tier-0 queue plane."""

    result_payload: dict[str, Any] = Field(default_factory=dict)
    schema_version: str = "nexus_task_worker.v1"


@runtime_checkable
class WorkerRunLifecycle(Protocol):
    """Optional run lifecycle hooks invoked inside the worker process."""

    def mark_running(self, run_id: str) -> None: ...

    def mark_completed(self, run_id: str, result_payload: dict | None = None) -> None: ...

    def mark_failed(self, run_id: str, error_type: str, error_message: str) -> None: ...


class NexusWorkerRuntime:
    """Composition root for worker-side host task execution."""

    def __init__(
        self,
        host_execution: HostTaskExecutionPort,
        *,
        checkpoint_store: TaskCheckpointPersistence | None = None,
        lifecycle: WorkerRunLifecycle | None = None,
        task_enricher: TaskEnricher | None = None,
    ) -> None:
        self._host_execution = host_execution
        self._checkpoint_store = checkpoint_store
        self._lifecycle = lifecycle
        self._task_enricher = task_enricher

    @classmethod
    def from_registry(
        cls,
        registry: AgentRegistry,
        *,
        checkpoint_store: TaskCheckpointPersistence | None = None,
        lifecycle: WorkerRunLifecycle | None = None,
        run_budget: RunBudget | None = None,
        run_budget_persistence: RunBudgetPersistence | None = None,
        deadline_authority_resolver: ExecutionDeadlineAuthorityResolver | None = None,
        execution_budget_ledger_factory: ExecutionBudgetLedgerFactory | None = None,
        execution_terminal: ExecutionTerminalService | None = None,
        orchestration_triggers: frozenset[str] = frozenset(),
        pipeline_capability_suffix: str = ".pipeline",
        task_enricher: TaskEnricher | None = None,
        execution_continuation_state_store: ExecutionContinuationStateStore | None = None,
        production_mode: bool,
        human_decision_store: HumanDecisionPersistence | None = None,
        disable_human_decision_persistence: bool = False,
        disable_task_memory_persistence: bool = False,
        disable_runtime_event_persistence: bool = False,
        admit_root_governance_identity: Callable[[Task], AdmittedRootGovernanceIdentity],
        root_authority_admission: RootExecutionAuthorityAdmissionPort,
        retry_policy: HostOrchestrationRunRetrySpec | None = None,
        decision_finalization_persistence: DecisionFinalizationPersistence | None = None,
        context_manager: ContextManager | None = None,
        host_tenant_id: str,
    ) -> NexusWorkerRuntime:
        if not host_tenant_id.strip():
            raise ValueError("worker host execution requires host_tenant_id: one host serves one tenant")
        host_execution = build_worker_host_task_execution_from_registry(
            registry,
            checkpoint_store=checkpoint_store,
            run_budget=run_budget,
            run_budget_persistence=run_budget_persistence,
            deadline_authority_resolver=deadline_authority_resolver,
            execution_budget_ledger_factory=execution_budget_ledger_factory,
            execution_terminal=execution_terminal,
            orchestration_triggers=orchestration_triggers,
            pipeline_capability_suffix=pipeline_capability_suffix,
            execution_continuation_state_store=execution_continuation_state_store,
            production_mode=production_mode,
            human_decision_store=human_decision_store,
            disable_human_decision_persistence=disable_human_decision_persistence,
            disable_task_memory_persistence=disable_task_memory_persistence,
            disable_runtime_event_persistence=disable_runtime_event_persistence,
            admit_root_governance_identity=admit_root_governance_identity,
            root_authority_admission=root_authority_admission,
            retry_policy=retry_policy,
            decision_finalization_persistence=decision_finalization_persistence,
            context_manager=context_manager,
        )
        if not isinstance(host_execution, HostTaskExecution):
            raise TypeError("worker host execution cannot be bound to a host tenant")
        return cls(
            TenantBoundHostTaskExecution.bind(host_execution, tenant_id=host_tenant_id),
            checkpoint_store=checkpoint_store,
            lifecycle=lifecycle,
            task_enricher=task_enricher,
        )

    def _reconcile_resume_identity(
        self,
        task: Task,
        execution_identity: BackgroundExecutionIdentity,
    ) -> tuple[BackgroundExecutionIdentity, TaskCheckpoint | None]:
        if self._checkpoint_store is None:
            return execution_identity, None
        restored = LongRunningCoordinator.restore_if_resuming(
            task,
            self._checkpoint_store,
        )
        if restored is None or restored.runtime is None:
            return execution_identity, None
        run_id, attempt_id = execution_identity_from_checkpoint(restored)
        root_execution_id = next(
            entry.execution_id for entry in restored.runtime.execution_tree.entries if entry.parent_execution_id is None
        )
        reconciled = BackgroundExecutionIdentity(
            tenant_id=execution_identity.tenant_id,
            task_id=TaskId(restored.task_id),
            run_id=run_id,
            attempt_id=attempt_id,
            execution_id=root_execution_id,
        )
        return reconciled, restored

    @property
    def host_execution(self) -> HostTaskExecutionPort:
        return self._host_execution

    def execute_payload(
        self,
        payload: bytes,
        *,
        tenant_id: str,
        run_id: str,
        execution_identity: BackgroundExecutionIdentity,
    ) -> dict[str, Any]:
        request = decode_execution_request(payload)
        if request.tenant_id != execution_identity.tenant_id:
            raise ValueError(
                "tenant mismatch between payload and background execution identity: "
                f"payload={request.tenant_id!r} identity={execution_identity.tenant_id!r}"
            )
        if tenant_id != execution_identity.tenant_id:
            raise ValueError(
                "tenant mismatch between worker scope and background execution identity: "
                f"worker={tenant_id!r} identity={execution_identity.tenant_id!r}"
            )
        assert_handler_run_id_matches_identity(
            handler_run_id=run_id,
            execution_identity=execution_identity,
        )
        assert_payload_run_id_consistent(
            payload_run_id=request.run_id,
            execution_identity=execution_identity,
        )
        resolved_run_id = execution_identity.run_id
        resolved_attempt_id: AttemptId = execution_identity.attempt_id

        if self._lifecycle is not None:
            self._lifecycle.mark_running(str(resolved_run_id))

        try:
            task = task_from_execution_request(
                request,
                execution_identity=execution_identity,
            )
            if self._task_enricher is not None:
                task = self._task_enricher(task)
            reconciled_identity, resume_checkpoint = self._reconcile_resume_identity(
                task,
                execution_identity,
            )
            resolved_run_id = reconciled_identity.run_id
            resolved_attempt_id = reconciled_identity.attempt_id
            result = _run_coro_sync(
                self._host_execution.execute(
                    task,
                    run_id=resolved_run_id,
                    attempt_id=resolved_attempt_id,
                    resume_checkpoint=resume_checkpoint,
                )
            )
            result_payload = task_result_to_payload(result)
        except Exception as exc:
            if self._lifecycle is not None:
                self._lifecycle.mark_failed(
                    str(resolved_run_id),
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                )
            raise
        # Outside the try: a lifecycle store failure here must not mark a successful run FAILED.
        if self._lifecycle is not None:
            self._lifecycle.mark_completed(str(resolved_run_id), result_payload=result_payload)
        return result_payload


def make_nexus_task_worker_handler(
    runtime: NexusWorkerRuntime,
):
    """Build a TaskExecutionRegistry handler for ``nexus.task.v2``."""

    def handler(
        *,
        tenant_id: str,
        run_id: str,
        payload: bytes,
        idempotency_key: str | None = None,
        execution_identity: BackgroundExecutionIdentity,
    ) -> ToolExecutionResult[NexusTaskWorkerOutput]:
        _ = idempotency_key
        try:
            result_payload = runtime.execute_payload(
                payload,
                tenant_id=tenant_id,
                run_id=run_id,
                execution_identity=execution_identity,
            )
            return ToolExecutionResult.ok(NexusTaskWorkerOutput(result_payload=result_payload))
        except Exception as exc:
            return ToolExecutionResult(
                success=False,
                output=None,
                error=ToolExecutionError(
                    error_code=type(exc).__name__,
                    error_message=str(exc),
                ),
            )

    # Nexus runs reach external systems only through tools, which the canonical tool invoker executes.
    mark_background_task_declares_external_side_effects(handler)
    return mark_background_task_external_effects_via_runtime_tool_invoker(handler)


def register_nexus_task_worker(
    registry,
    runtime: NexusWorkerRuntime,
    *,
    logical_task_name: str = "nexus.task.v2",
) -> None:
    from intergrax.runtime.task.worker_payload import NEXUS_TASK_V2_LOGICAL_NAME

    name = logical_task_name or NEXUS_TASK_V2_LOGICAL_NAME
    registry.register(name, make_nexus_task_worker_handler(runtime))
