# © Artur Czarnecki. All rights reserved.

"""Tier-3 harness task control surfaces (H-APP-WIRING, FLOW-CTL, REL-ADV)."""

from __future__ import annotations

from collections.abc import Callable

from fastapi import FastAPI

from intergrax.agents.persistence.checkpoint_store import AgentCheckpointStore
from intergrax.agents.persistence.compensation_queue_store import CompensationQueueStore
from intergrax.agents.persistence.compensation_queue_wiring import (
    make_acp_compensation_queue_task_enricher,
)
from intergrax.agents.persistence.idempotency_store_wiring import (
    make_acp_idempotency_store_task_enricher,
)
from intergrax.applications._shared.async_task_index_resolver import resolve_async_task_index
from intergrax.applications._shared.control_plane_composition import (
    product_consequential_task_control_enabled,
    require_control_plane_mutation_boundary,
)
from intergrax.applications._shared.diagnostic_composition import resolve_diagnostic_composition
from intergrax.applications._shared.diagnostic_read_wiring import HostDiagnosticReadDependencies
from intergrax.applications._shared.harness_control_plane_governance_wiring import (
    build_harness_control_plane_governance,
    resolve_harness_task_control_mutation_boundary,
)
from intergrax.applications._shared.harness_host_composition import (
    resolve_harness_host_execution_terminal,
)
from intergrax.applications._shared.harness_host_runtime import HarnessHostRuntime
from intergrax.applications._shared.harness_task_routes import mount_canonical_harness_task_routes
from intergrax.applications._shared.identity_wiring import bind_fail_closed_harness_identity
from intergrax.applications._shared.reliability_wiring import apply_reliability_task_defaults
from intergrax.applications._shared.wiring_posture import wiring_fails_closed
from intergrax.applications.contracts.application_host import ApplicationProfile
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.contracts.execution_reconstruction import ExecutionReconstructionReader
from intergrax.contracts.idempotency_store import IdempotencyStore
from intergrax.runtime.execution.execution_terminal.service import ExecutionTerminalService
from intergrax.runtime.execution.host_task import HostTaskExecutionPort
from intergrax.runtime.governance.control_plane_mutation_authorization import (
    ControlPlaneMutationAuthorizationBoundary,
)
from intergrax.runtime.interactions.task_executor import HostTaskExecutionExecutor
from intergrax.runtime.long_running.persistence_contract import TaskCheckpointPersistence
from intergrax.runtime.task.task import Task

TaskEnricher = Callable[[Task], Task]


def resolve_harness_task_control_execution_terminal(
    *,
    runtime: HarnessHostRuntime | None,
    execution_terminal: ExecutionTerminalService | None = None,
) -> ExecutionTerminalService | None:
    """Resolve canonical terminal authority at host composition time."""
    if execution_terminal is not None:
        return execution_terminal
    if runtime is None:
        return None
    return resolve_harness_host_execution_terminal(runtime)


def resolve_harness_task_reconstruction_reader(
    runtime: HarnessHostRuntime | None,
) -> ExecutionReconstructionReader | None:
    """Canonical reader over the host's own diagnostic persistence; ``None`` when the host keeps none."""
    if runtime is None:
        return None
    dependencies = runtime.host_diagnostic_dependencies
    if not isinstance(dependencies, HostDiagnosticReadDependencies):
        return None
    return resolve_diagnostic_composition(
        dependencies.persistence,
        overrides=runtime.env_wiring.composition.diagnostic_composition_overrides,
        execution_lineage_reader=dependencies.execution_lineage_reader,
    ).execution_reconstruction_reader


def build_reliability_task_enricher(
    env: ApplicationEnvironmentProfile,
    *,
    agent_checkpoint_store: AgentCheckpointStore | None = None,
    compensation_queue_store: CompensationQueueStore | None = None,
    idempotency_store: IdempotencyStore | None = None,
    extra: TaskEnricher | None = None,
) -> TaskEnricher:
    """Apply REL-ADV + optional ACP session persistence wiring on every task before Nexus execution.

    ``agent_checkpoint_store`` is retained for host composition API compatibility; canonical
    P-UAEP resume uses ``TaskCheckpointPersistence`` / ``RuntimeCheckpoint``, not task metadata
    ``AgentCheckpointStore``. Explicit ``acp.session.v1`` tasks receive the store via
    ``inject_acp_checkpoint_metadata`` at execution time (or a session-gated enricher).
    """
    _ = agent_checkpoint_store
    compensation_enricher = make_acp_compensation_queue_task_enricher(compensation_queue_store)
    idempotency_enricher = make_acp_idempotency_store_task_enricher(idempotency_store)

    def enricher(task: Task) -> Task:
        enriched = apply_reliability_task_defaults(task, env)
        if compensation_enricher is not None:
            enriched = compensation_enricher(enriched)
        if idempotency_enricher is not None:
            enriched = idempotency_enricher(enriched)
        if extra is not None:
            enriched = extra(enriched)
        return enriched

    return enricher


def wire_harness_task_control(
    app: FastAPI,
    *,
    enabled: bool,
    host_execution: HostTaskExecutionPort,
    env: ApplicationEnvironmentProfile,
    checkpoint_store: TaskCheckpointPersistence | None = None,
    task_route_prefix: str = "/v1/tasks",
    extra_enricher: TaskEnricher | None = None,
    mutation_boundary: ControlPlaneMutationAuthorizationBoundary | None = None,
    execution_terminal: ExecutionTerminalService | None = None,
    runtime: HarnessHostRuntime | None = None,
    task_enricher: TaskEnricher | None = None,
) -> TaskEnricher:
    """
    Mount optional harness task HTTP routes and return a task enricher for intake/MCP.

    When ``enabled`` is False, only the enricher is returned (reliability defaults still apply).
    """
    enricher = task_enricher or build_reliability_task_enricher(env, extra=extra_enricher)
    resolved_boundary = mutation_boundary
    if resolved_boundary is None and runtime is not None and runtime.control_plane_governance is not None:
        resolved_boundary = resolve_harness_task_control_mutation_boundary(
            runtime.control_plane_governance,
        )
    if resolved_boundary is None and enabled and env.application_profile is ApplicationProfile.PRODUCT:
        resolved_boundary = resolve_harness_task_control_mutation_boundary(
            build_harness_control_plane_governance(env),
        )
    if product_consequential_task_control_enabled(env, task_control_routes_enabled=enabled):
        resolved_boundary = require_control_plane_mutation_boundary(
            resolved_boundary,
            blocker_code="TASK_CONTROL_BLOCKED_BY_MISSING_BOUNDARY",
            message=("task control routes require ControlPlaneMutationAuthorizationBoundary"),
        )
    if enabled:
        async_index = resolve_async_task_index(env)
        resolved_terminal = resolve_harness_task_control_execution_terminal(
            runtime=runtime,
            execution_terminal=execution_terminal,
        )
        task_executor = HostTaskExecutionExecutor(host_execution, task_enricher=enricher)
        bind_fail_closed_harness_identity(app, env)
        mount_canonical_harness_task_routes(
            app,
            task_executor=task_executor,
            host_execution=host_execution,
            checkpoint_store=checkpoint_store,
            execution_terminal=resolved_terminal,
            prefix=task_route_prefix,
            task_enricher=enricher,
            async_index=async_index,
            mutation_boundary=resolved_boundary,
            require_authenticated_principal=wiring_fails_closed(env),
            reconstruction_reader=resolve_harness_task_reconstruction_reader(runtime),
        )
    return enricher
