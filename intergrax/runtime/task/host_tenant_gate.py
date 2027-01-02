# © Artur Czarnecki. All rights reserved.

"""One host serves one tenant: a task of another tenant is refused before execution."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from intergrax.contracts.execution_identity import AttemptId, ExecutionId, RunId
from intergrax.runtime.execution.host_task import HostTaskExecution
from intergrax.runtime.long_running.models import TaskCheckpoint
from intergrax.runtime.task.task import Task, TaskResult

_LOGGER = logging.getLogger(__name__)

HOST_TENANT_MISMATCH = "host_tenant_mismatch"
HOST_TENANT_REQUIRED = "host_tenant_required"


class HostTenantRefused(PermissionError):
    """A task of another tenant; the message never names the host's tenant."""


def refuse_foreign_host_tenant(
    *,
    task_tenant_id: str,
    host_tenant_id: str,
    task_id: str,
    code: str = HOST_TENANT_MISMATCH,
    refusal: type[HostTenantRefused] = HostTenantRefused,
) -> None:
    """Fail closed when a host bound to a tenant is asked to run a task of another one."""
    if host_tenant_id and task_tenant_id != host_tenant_id:
        _LOGGER.warning("run refused: %s (task_id=%s)", code, task_id)
        raise refusal(code)


@dataclass(frozen=True, slots=True)
class TenantBoundHostTaskExecution(HostTaskExecution):
    """Host task execution of a composed host: it runs only the host tenant's tasks."""

    _host_tenant_id: str = ""
    _require_host_tenant: bool = False

    @classmethod
    def bind(
        cls,
        execution: HostTaskExecution,
        *,
        tenant_id: str,
        require_tenant: bool = False,
    ) -> TenantBoundHostTaskExecution:
        """``execution`` bound to ``tenant_id``; every dependency is carried over unchanged.

        With ``require_tenant`` (fail-closed postures) a blank ``tenant_id`` runs no task at all.
        """
        return cls(
            _agent_engine=execution._agent_engine,
            _agent_router=execution._agent_router,
            _orchestration_executor=execution._orchestration_executor,
            _orchestration_triggers=execution._orchestration_triggers,
            _pipeline_capability_suffix=execution._pipeline_capability_suffix,
            _ledger_factory=execution._ledger_factory,
            _run_budget=execution._run_budget,
            _root_authority_admission=execution._root_authority_admission,
            _admit_root_governance_identity=execution._admit_root_governance_identity,
            _terminal_publisher=execution._terminal_publisher,
            _revision_admission=execution._revision_admission,
            _execution_lineage_persistence=execution._execution_lineage_persistence,
            _failure_evidence_recorder=execution._failure_evidence_recorder,
            _recovery_admission=execution._recovery_admission,
            _execution_capacity_admission=execution._execution_capacity_admission,
            _continuation_state_store=execution._continuation_state_store,
            _declarative_tool_invoker=execution._declarative_tool_invoker,
            _skill_host_wiring=execution._skill_host_wiring,
            _run_budget_persistence=execution._run_budget_persistence,
            _deadline_authority_resolver=execution._deadline_authority_resolver,
            _root_child_work_ingress=execution._root_child_work_ingress,
            _post_run_governance=execution._post_run_governance,
            _governance_evidence_recorder=execution._governance_evidence_recorder,
            _trace_store=execution._trace_store,
            _decision_finalization_persistence=execution._decision_finalization_persistence,
            _host_tenant_id=tenant_id.strip(),
            _require_host_tenant=require_tenant,
        )

    @property
    def host_tenant_id(self) -> str:
        return self._host_tenant_id

    async def execute(
        self,
        task: Task,
        *,
        run_id: RunId | None = None,
        attempt_id: AttemptId | None = None,
        execution_id: ExecutionId | None = None,
        resume_checkpoint: TaskCheckpoint | None = None,
        restore_existing_execution: bool = False,
    ) -> TaskResult:
        if self._require_host_tenant and not self._host_tenant_id:
            _LOGGER.warning("run refused: %s (task_id=%s)", HOST_TENANT_REQUIRED, task.task_id)
            raise HostTenantRefused(HOST_TENANT_REQUIRED)
        refuse_foreign_host_tenant(
            task_tenant_id=task.tenant_id,
            host_tenant_id=self._host_tenant_id,
            task_id=task.task_id,
        )
        # ``slots=True`` rebuilds the class, so the zero-argument ``super()`` cannot be used.
        return await super(TenantBoundHostTaskExecution, self).execute(
            task,
            run_id=run_id,
            attempt_id=attempt_id,
            execution_id=execution_id,
            resume_checkpoint=resume_checkpoint,
            restore_existing_execution=restore_existing_execution,
        )
