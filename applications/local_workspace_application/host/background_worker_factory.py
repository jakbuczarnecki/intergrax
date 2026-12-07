# © Artur Czarnecki. All rights reserved.

"""LKW Kafka background worker composition root (LKW.4E)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from intergrax.applications._shared.harness_host_runtime import HarnessHostRuntime
from intergrax.applications._shared.host_queue_execution_wiring import (
    resolve_host_queue_execution_dependencies,
)
from intergrax.applications._shared.registry_projection import MaterializedRegistryProjection
from intergrax.applications._shared.roster_agent_contract_authority import ContractAuthority
from intergrax.applications._shared.task_control_wiring import (
    TaskEnricher,
    build_reliability_task_enricher,
)
from intergrax.applications.contracts.manifest import ApplicationManifest
from intergrax.background_tasks.definition import TaskDefinition
from intergrax.background_tasks.registry import TaskRegistry
from intergrax.contracts.execution_continuation_state_store import ExecutionContinuationStateStore
from intergrax.contracts.execution_identity import AttemptId, RunId
from intergrax.contracts.idempotency_store import IdempotencyStore
from intergrax.distributed.contracts.kv_store import DistributedKVStore
from intergrax.integrations.contracts.document_store import DocumentStore
from intergrax.queueing.worker.registry import TaskExecutionRegistry
from intergrax.runtime.execution.host_task import HostTaskExecution
from intergrax.runtime.task.task import Task
from intergrax.runtime.task.task import TaskResult as RuntimeTaskResult

from local_workspace_application.background_ingest.contracts import (
    LKW_BACKGROUND_INGEST_TASK_NAME,
    LkwBackgroundIngestJob,
)
from local_workspace_application.background_ingest.worker_handler import (
    make_background_ingest_worker_handler,
)
from local_workspace_application.host.background_worker_constructor import (
    BackgroundWorkerConstructor,
    create_default_background_worker,
)
from local_workspace_application.host.continuation_state import (
    LocalWorkspaceContinuationRole,
    open_local_workspace_continuation_state_store,
)
from local_workspace_application.host.host_runtime_composition import (
    build_local_workspace_harness_host_runtime,
)
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings


@dataclass(frozen=True, slots=True)
class _BackgroundIngestHostExecutionRunner:
    _host_execution: HostTaskExecution
    _task_enricher: TaskEnricher

    async def run_task(
        self,
        task: Task,
        *,
        run_id: RunId,
        attempt_id: AttemptId,
    ) -> RuntimeTaskResult:
        prepared = self._task_enricher(task) if self._task_enricher is not None else task
        return await self._host_execution.execute(
            prepared,
            run_id=run_id,
            attempt_id=attempt_id,
        )


@dataclass(frozen=True, slots=True)
class LocalWorkspaceBackgroundWorkerWiring:
    runtime: HarnessHostRuntime
    host_execution: HostTaskExecution
    registry: TaskExecutionRegistry
    kv_store: DistributedKVStore
    idempotency_store: IdempotencyStore | None
    worker: object


def build_local_workspace_background_worker_wiring(
    *,
    manifest: ApplicationManifest,
    registry_projection: MaterializedRegistryProjection,
    settings: LocalWorkspaceBackendSettings | None = None,
    document_store: DocumentStore | None = None,
    worker_constructor: BackgroundWorkerConstructor | None = None,
    agent_contract_authority: ContractAuthority | None = None,
    execution_continuation_state_store: ExecutionContinuationStateStore | None = None,
) -> LocalWorkspaceBackgroundWorkerWiring:
    resolved_settings = settings or LocalWorkspaceBackendSettings.from_env()
    continuation_state_store = execution_continuation_state_store or open_local_workspace_continuation_state_store(
        resolved_settings, LocalWorkspaceContinuationRole.WORKER
    )
    host_runtime = build_local_workspace_harness_host_runtime(
        settings=resolved_settings,
        registry_projection=registry_projection,
        manifest=manifest,
        document_store=document_store,
        idempotency_db_path=Path(resolved_settings.idempotency_db_path),
        agent_contract_authority=agent_contract_authority,
        execution_continuation_state_store=continuation_state_store,
    )
    runtime = host_runtime.runtime
    environment = host_runtime.environment
    task_enricher = build_reliability_task_enricher(
        environment,
        agent_checkpoint_store=runtime.agent_checkpoint_store,
        compensation_queue_store=runtime.compensation_queue_store,
        idempotency_store=runtime.reliability.idempotency_store,
    )
    host_execution = runtime.execution
    runner = _BackgroundIngestHostExecutionRunner(
        _host_execution=host_execution,
        _task_enricher=task_enricher,
    )

    registry = TaskExecutionRegistry()
    task_registry = TaskRegistry()
    handler = make_background_ingest_worker_handler(runner)
    task_registry.register(
        TaskDefinition(
            task_name=LKW_BACKGROUND_INGEST_TASK_NAME,
            payload_schema=LkwBackgroundIngestJob,
            handler=handler,
            provider="kafka",
        )
    )
    task_registry.bind_execution_registry(registry)

    queue_dependencies = resolve_host_queue_execution_dependencies(runtime)
    resolved_worker_constructor = worker_constructor or create_default_background_worker
    worker = resolved_worker_constructor(
        kv_store=queue_dependencies.kv_store,
        execution_registry=registry,
        idempotency_store=runtime.reliability.idempotency_store,
        causal_evidence_persistence=queue_dependencies.causal_evidence_persistence,
    )
    return LocalWorkspaceBackgroundWorkerWiring(
        runtime=runtime,
        host_execution=host_execution,
        registry=registry,
        kv_store=queue_dependencies.kv_store,
        idempotency_store=runtime.reliability.idempotency_store,
        worker=worker,
    )
