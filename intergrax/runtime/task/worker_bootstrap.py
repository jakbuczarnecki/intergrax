# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Celery worker bootstrap with Nexus Task v2 handler (§41, J.3)."""

from __future__ import annotations  # noqa: I001

from dataclasses import replace
from collections.abc import Callable, Sequence
from enum import Enum
from typing import TYPE_CHECKING, Optional, Tuple  # noqa: F401, UP035
from uuid import uuid4

from intergrax.contracts.idempotency_store import IdempotencyStore
from intergrax.distributed.contracts.kv_store import DistributedKVStore
from intergrax.distributed.contracts.rate_limiter import DistributedRateLimiter
from intergrax.queueing.contracts.task_queue import TaskQueue, TaskRequest
from intergrax.queueing.providers.document_store.document_store_task_queue import (
    DocumentStoreTaskQueue,
)
from intergrax.queueing.providers.document_store.durable_wake_task_queue import (
    DurableWakeTaskQueue,
)
from intergrax.queueing.worker.dispatcher import register_dispatcher_task
from intergrax.queueing.worker.rate_limit_event import RateLimitEvent
from intergrax.queueing.worker.registry import (
    BackgroundTaskHandler,
    TaskExecutionRegistry,
    mark_background_task_without_external_side_effects,
)
from intergrax.queueing.worker.retry_event import RetryEvent
from intergrax.queueing.worker.retry_policy import RetryPolicy
from intergrax.contracts.execution_continuation_state_store import (
    ExecutionContinuationStateStore,
)
from intergrax.runtime.human.persistence_contract import HumanDecisionPersistence
from intergrax.runtime.long_running.persistence_contract import (
    TaskCheckpointPersistence,
)
from intergrax.contracts.run_budget import RunBudget
from intergrax.contracts.task_artifacts import ARTIFACT_RETENTION_SWEEP_TASK_NAME
from intergrax.contracts.admitted_root_governance_identity import (
    AdmittedRootGovernanceIdentity,
)
from intergrax.contracts.runtime_execution_admission import (
    RootExecutionAuthorityAdmissionPort,
)
from intergrax.runtime.agent_governance.audit import GovernanceAuditRecorder
from intergrax.runtime.agent_governance.ports import AgentRuntimeGovernancePort
from intergrax.skills.execution_binding import SkillExecutionPinningStore
from intergrax.utils.attribute_access import optional
from intergrax.runtime.background_execution.bootstrap import BackgroundExecutionIdentity
from intergrax.tools.execution_models import ToolExecutionResult
from pydantic import BaseModel
from intergrax.runtime.execution.agent_runtime_context import (
    ArtifactStore,
    WorkerArtifactServices,
    compose_worker_artifact_services as _compose_unrestricted_artifact_services,
    require_worker_retention_composition,
)
from intergrax.runtime.execution.application_environment_context_composition import (
    ContextManager,
)
from intergrax.runtime.execution.decision_finalization_persistence import (
    DecisionFinalizationPersistence,
)
from intergrax.runtime.execution.host_task import HostTaskExecution, HostTaskExecutionPort
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.nexus_worker_execution import (
    NexusWorkerRuntime,
    register_nexus_task_worker,
)
from intergrax.runtime.task.task import Task
from intergrax.runtime.task.worker_payload import NEXUS_TASK_V2_LOGICAL_NAME
from intergrax.runtime.background_execution.admission_wiring import (
    wire_background_execution_admission_dependencies,
)
from intergrax.runtime.execution.execution_terminal import ExecutionTerminalService
from intergrax.runtime.execution.durable_execution_wiring import (
    wire_durable_execution_runtime_dependencies,
)
from intergrax.runtime.observability.causal_evidence_persistence import (
    CausalEvidencePersistence,
)

if TYPE_CHECKING:
    from celery import Celery

ARTIFACT_RETENTION_SWEEP_TRIGGER_NAME = "intergrax.artifacts.retention_sweep.trigger"
DEFAULT_ARTIFACT_SWEEP_INTERVAL_SECONDS = 3600.0
PENDING_WAKE_REPUBLISH_TRIGGER_NAME = "intergrax.queue.pending_wake_republish.trigger"
DEFAULT_PENDING_WAKE_REPUBLISH_INTERVAL_SECONDS = 60.0


def _restrict_retention_sweep(
    registry: TaskExecutionRegistry,
    sweep_handler: BackgroundTaskHandler,
    tenant_ids: frozenset[str],
) -> BackgroundTaskHandler:
    """Replace the registered sweep with one that runs only for ``tenant_ids``."""

    def handler(
        *,
        tenant_id: str,
        run_id: str,
        payload: bytes,
        idempotency_key: str | None,
        execution_identity: BackgroundExecutionIdentity,
    ) -> ToolExecutionResult[BaseModel]:
        if execution_identity.tenant_id not in tenant_ids:
            code = "tenant_not_covered_by_artifact_retention"
            return ToolExecutionResult.fail(code, code)
        return sweep_handler(
            tenant_id=tenant_id,
            run_id=run_id,
            payload=payload,
            idempotency_key=idempotency_key,
            execution_identity=execution_identity,
        )

    registry.unregister(ARTIFACT_RETENTION_SWEEP_TASK_NAME)
    restricted = mark_background_task_without_external_side_effects(handler)
    registry.register(ARTIFACT_RETENTION_SWEEP_TASK_NAME, restricted)
    return restricted


def compose_worker_artifact_services(
    worker_registry: TaskExecutionRegistry,
    *,
    artifact_store: ArtifactStore,
    sweep_tenant_ids: Sequence[str] | None,
    governance: AgentRuntimeGovernancePort | None = None,
    audit: GovernanceAuditRecorder | None = None,
) -> WorkerArtifactServices:
    """Register the retention sweep on ``worker_registry`` for the named tenants only.

    ``sweep_tenant_ids`` has no default: ``None`` is an explicit choice of every tenant, an empty
    list accepts none. A blank or padded id is refused: it would match no tenant.
    """
    if sweep_tenant_ids is not None and any(
        not tenant_id or tenant_id != tenant_id.strip() for tenant_id in sweep_tenant_ids
    ):
        raise ValueError("sweep_tenant_ids must not hold a blank or padded tenant id")
    services = _compose_unrestricted_artifact_services(
        worker_registry,
        artifact_store=artifact_store,
        governance=governance,
        audit=audit,
    )
    if sweep_tenant_ids is None:
        return services
    restricted = _restrict_retention_sweep(worker_registry, services.sweep_handler, frozenset(sweep_tenant_ids))
    return replace(services, sweep_handler=restricted)


class _SweepTenants(Enum):
    UNNAMED = "unnamed"


def build_nexus_task_execution_registry(
    registry: AgentRegistry,
    *,
    host_execution: HostTaskExecutionPort | None = None,
    admit_root_governance_identity: Callable[[Task], AdmittedRootGovernanceIdentity] | None = None,
    checkpoint_store: TaskCheckpointPersistence | None = None,
    execution_continuation_state_store: ExecutionContinuationStateStore | None = None,
    lifecycle=None,
    kv_store: DistributedKVStore | None = None,
    run_budget: RunBudget | None = None,
    execution_terminal: ExecutionTerminalService | None = None,
    orchestration_triggers: frozenset[str] = frozenset(),
    pipeline_capability_suffix: str = ".pipeline",
    task_enricher=None,
    production_mode: bool,
    human_decision_store: HumanDecisionPersistence | None = None,
    disable_human_decision_persistence: bool = False,
    disable_task_memory_persistence: bool = False,
    disable_runtime_event_persistence: bool = False,
    root_authority_admission: RootExecutionAuthorityAdmissionPort | None = None,
    artifact_store: ArtifactStore | None = None,
    artifact_governance: AgentRuntimeGovernancePort | None = None,
    artifact_audit: GovernanceAuditRecorder | None = None,
    on_artifact_services: Callable[[WorkerArtifactServices], None] | None = None,
    decision_finalization_persistence: DecisionFinalizationPersistence | None = None,
    context_manager: ContextManager | None = None,
    host_tenant_id: str | None = None,
    artifact_sweep_tenant_ids: Sequence[str] | None | _SweepTenants = _SweepTenants.UNNAMED,
) -> TaskExecutionRegistry:
    """Register ``nexus.task.v2`` on a worker TaskExecutionRegistry.

    With ``artifact_store`` the D8 retention sweep is registered on the same registry and the
    composed services (sweeper, governed read port) are handed to ``on_artifact_services``.
    With ``artifact_sweep_tenant_ids`` the registered sweep, also the one handed to
    ``on_artifact_services``, refuses every other tenant; an empty list refuses every tenant.
    A blank or padded id in the list is refused: it would match no tenant.
    A composition with ``artifact_store`` must name the argument: ``None`` is an explicit choice of
    every tenant, which production mode refuses.

    A host execution composed here from the registry is bound to ``host_tenant_id``; an injected
    ``host_execution`` carries the binding of the host that composed it.
    """
    sweep_tenants_named = not isinstance(artifact_sweep_tenant_ids, _SweepTenants)
    sweep_tenant_ids = None if isinstance(artifact_sweep_tenant_ids, _SweepTenants) else artifact_sweep_tenant_ids
    if sweep_tenant_ids is not None and any(
        not tenant_id or tenant_id != tenant_id.strip() for tenant_id in sweep_tenant_ids
    ):
        raise ValueError("artifact_sweep_tenant_ids must not hold a blank or padded tenant id")
    durable_deps = None
    if kv_store is not None:
        durable_deps = wire_durable_execution_runtime_dependencies(kv_store=kv_store)
    worker_registry = TaskExecutionRegistry()
    if host_execution is not None:
        if host_tenant_id is not None:
            raise ValueError("host_tenant_id binds only an execution composed here from the registry")
        runtime = NexusWorkerRuntime(
            host_execution,
            checkpoint_store=checkpoint_store,
            lifecycle=lifecycle,
            task_enricher=task_enricher,
        )
    elif admit_root_governance_identity is not None:
        if root_authority_admission is None:
            raise ValueError(
                "build_nexus_task_execution_registry requires root_authority_admission "
                "when constructing worker host execution from registry",
            )
        if not (host_tenant_id or "").strip():
            raise ValueError(
                "build_nexus_task_execution_registry requires host_tenant_id when it composes worker "
                "host execution from registry: one host serves one tenant",
            )
        runtime = NexusWorkerRuntime.from_registry(
            registry,
            checkpoint_store=checkpoint_store,
            execution_continuation_state_store=execution_continuation_state_store,
            lifecycle=lifecycle,
            run_budget=run_budget,
            run_budget_persistence=(durable_deps.run_budget_persistence if durable_deps is not None else None),
            deadline_authority_resolver=(
                durable_deps.deadline_authority_resolver if durable_deps is not None else None
            ),
            execution_terminal=execution_terminal,
            orchestration_triggers=orchestration_triggers,
            pipeline_capability_suffix=pipeline_capability_suffix,
            task_enricher=task_enricher,
            admit_root_governance_identity=admit_root_governance_identity,
            root_authority_admission=root_authority_admission,
            production_mode=production_mode,
            human_decision_store=human_decision_store,
            disable_human_decision_persistence=disable_human_decision_persistence,
            disable_task_memory_persistence=disable_task_memory_persistence,
            disable_runtime_event_persistence=disable_runtime_event_persistence,
            decision_finalization_persistence=decision_finalization_persistence,
            context_manager=context_manager,
            host_tenant_id=host_tenant_id,
        )
    else:
        raise ValueError(
            "build_nexus_task_execution_registry requires host_execution or "
            "admit_root_governance_identity for governed worker admission",
        )
    register_nexus_task_worker(worker_registry, runtime)
    if artifact_store is not None:
        services = compose_worker_artifact_services(
            worker_registry,
            artifact_store=artifact_store,
            sweep_tenant_ids=sweep_tenant_ids,
            governance=artifact_governance,
            audit=artifact_audit,
        )
        if on_artifact_services is not None:
            on_artifact_services(services)
    require_worker_retention_composition(
        worker_registry,
        production_mode=production_mode,
        artifact_store=artifact_store,
        audit=artifact_audit,
    )
    if artifact_store is not None and (not sweep_tenants_named or (production_mode and sweep_tenant_ids is None)):
        raise ValueError(
            "build_nexus_task_execution_registry requires artifact_sweep_tenant_ids with an artifact_store: "
            "an empty list accepts no tenant; None, outside production mode, accepts every tenant",
        )
    return worker_registry


def create_nexus_celery_worker_app(
    *,
    app_name: str,
    broker_url: str,
    backend_url: str | None,
    agent_registry: AgentRegistry,
    host_execution: HostTaskExecutionPort | None = None,
    admit_root_governance_identity: Callable[[Task], AdmittedRootGovernanceIdentity] | None = None,
    idempotency_store: IdempotencyStore | None = None,
    retry_policy: RetryPolicy | None = None,
    lock_ttl_seconds: int | None = None,
    completed_ttl_seconds: int | None = None,
    checkpoint_store: TaskCheckpointPersistence | None = None,
    execution_continuation_state_store: ExecutionContinuationStateStore | None = None,
    rate_limiter: DistributedRateLimiter | None = None,
    rate_limit_config: Callable[[str], tuple[int, float]] | None = None,
    on_rate_limited: Callable[[RateLimitEvent], None] | None = None,
    on_retry_scheduled: Callable[[RetryEvent], None] | None = None,
    task_always_eager: bool = False,
    lifecycle=None,
    kv_store: DistributedKVStore | None = None,
    causal_evidence_persistence: CausalEvidencePersistence,
    orchestration_triggers: frozenset[str] = frozenset(),
    pipeline_capability_suffix: str = ".pipeline",
    task_enricher=None,
    production_mode: bool,
    human_decision_store: HumanDecisionPersistence | None = None,
    disable_human_decision_persistence: bool = False,
    disable_task_memory_persistence: bool = False,
    disable_runtime_event_persistence: bool = False,
    root_authority_admission: RootExecutionAuthorityAdmissionPort | None = None,
    artifact_store: ArtifactStore | None = None,
    artifact_governance: AgentRuntimeGovernancePort | None = None,
    artifact_audit: GovernanceAuditRecorder | None = None,
    on_artifact_services: Callable[[WorkerArtifactServices], None] | None = None,
    document_store_task_queue: DocumentStoreTaskQueue | None = None,
    decision_finalization_persistence: DecisionFinalizationPersistence | None = None,
    context_manager: ContextManager | None = None,
    skill_pinning_store: SkillExecutionPinningStore | None = None,
    host_tenant_id: str | None = None,
    artifact_sweep_tenant_ids: Sequence[str] | None | _SweepTenants = _SweepTenants.UNNAMED,
) -> Celery:
    """Production/lab composition root: Celery + ``nexus.task.v2`` handler."""
    if (
        production_mode
        and skill_pinning_store is not None
        and optional(skill_pinning_store, "is_durable", False) is not True
    ):
        raise ValueError(
            "the worker's skill execution pinning store must survive process restart in production; "
            "an in-memory pinning store is refused",
        )
    if retry_policy is not None and lock_ttl_seconds is not None:
        max_retry_window = retry_policy.max_retry_window_seconds()
        if lock_ttl_seconds < max_retry_window:
            raise ValueError(
                "Invalid configuration: lock_ttl_seconds "
                f"({lock_ttl_seconds}) is smaller than maximum retry window "
                f"({max_retry_window})."
            )

    if skill_pinning_store is not None and isinstance(host_execution, HostTaskExecution):
        # The worker resumes skill-bound runs against its own durable pin store.
        host_execution = host_execution.with_skill_pinning_store(skill_pinning_store)

    admission = wire_background_execution_admission_dependencies(kv_store=kv_store)

    worker_registry = build_nexus_task_execution_registry(
        agent_registry,
        host_execution=host_execution,
        admit_root_governance_identity=admit_root_governance_identity,
        checkpoint_store=checkpoint_store,
        execution_continuation_state_store=execution_continuation_state_store,
        lifecycle=lifecycle,
        kv_store=kv_store,
        execution_terminal=admission.execution_terminal,
        orchestration_triggers=orchestration_triggers,
        pipeline_capability_suffix=pipeline_capability_suffix,
        task_enricher=task_enricher,
        production_mode=production_mode,
        human_decision_store=human_decision_store,
        disable_human_decision_persistence=disable_human_decision_persistence,
        disable_task_memory_persistence=disable_task_memory_persistence,
        disable_runtime_event_persistence=disable_runtime_event_persistence,
        root_authority_admission=root_authority_admission,
        artifact_store=artifact_store,
        artifact_governance=artifact_governance,
        artifact_audit=artifact_audit,
        on_artifact_services=on_artifact_services,
        decision_finalization_persistence=decision_finalization_persistence,
        context_manager=context_manager,
        host_tenant_id=host_tenant_id,
        artifact_sweep_tenant_ids=artifact_sweep_tenant_ids,
    )

    # Celery is an optional dependency; only this composition root needs it.
    from celery import Celery

    app = Celery(app_name, broker=broker_url, backend=backend_url)
    app.conf.task_always_eager = task_always_eager
    # The worker's own durable pin store (also bound into ``host_execution`` above).
    app.intergrax_skill_pinning_store = skill_pinning_store
    app.conf.task_eager_propagates = task_always_eager
    if task_always_eager:
        app.conf.task_store_eager_result = True

    if kv_store is None:
        raise ValueError(
            "create_nexus_celery_worker_app requires kv_store for BG-EXEC-2 identity persistence",
        )

    register_dispatcher_task(
        app=app,
        registry=worker_registry,
        idempotency_store=idempotency_store,
        lock_ttl_seconds=lock_ttl_seconds,
        completed_ttl_seconds=completed_ttl_seconds,
        retry_policy=retry_policy,
        rate_limiter=rate_limiter,
        rate_limit_config=rate_limit_config,
        on_rate_limited=on_rate_limited,
        on_retry_scheduled=on_retry_scheduled,
        identity_persistence=admission.identity_persistence,
        causal_evidence_persistence=causal_evidence_persistence,
        attempt_lifecycle=admission.attempt_lifecycle,
        execution_terminal=admission.execution_terminal,
        document_store_task_queue=document_store_task_queue,
    )

    return app


def schedule_artifact_retention_sweep(
    app: Celery,
    task_queue: TaskQueue,
    *,
    tenant_ids: Sequence[str],
    interval_seconds: float = DEFAULT_ARTIFACT_SWEEP_INTERVAL_SECONDS,
) -> None:
    """Add the periodic D8 retention sweep to the Celery beat schedule of a worker app.

    Each tick enqueues one sweep per tenant through ``task_queue``, so the sweep is admitted
    like any other background task. The schedule runs only where Celery beat runs.
    """
    tenants = tuple(tenant.strip() for tenant in tenant_ids)
    if not tenants or not all(tenants):
        raise ValueError("a retention sweep schedule needs non-blank tenant ids")
    if interval_seconds <= 0:
        raise ValueError("the retention sweep interval must be positive")

    def _trigger() -> None:
        for tenant_id in tenants:
            tick = f"artifact-retention-sweep:{tenant_id}:{uuid4().hex}"
            task_queue.enqueue(
                TaskRequest(
                    tenant_id=tenant_id,
                    run_id=tick,
                    task_name=ARTIFACT_RETENTION_SWEEP_TASK_NAME,
                    payload=b"",
                    idempotency_key=tick,
                )
            )

    app.task(name=ARTIFACT_RETENTION_SWEEP_TRIGGER_NAME, shared=False)(_trigger)
    app.conf.beat_schedule = {
        **(app.conf.beat_schedule or {}),
        ARTIFACT_RETENTION_SWEEP_TRIGGER_NAME: {
            "task": ARTIFACT_RETENTION_SWEEP_TRIGGER_NAME,
            "schedule": interval_seconds,
        },
    }


def schedule_pending_wake_republish(
    app: Celery,
    task_queue: DurableWakeTaskQueue,
    *,
    interval_seconds: float = DEFAULT_PENDING_WAKE_REPUBLISH_INTERVAL_SECONDS,
) -> None:
    """Add the periodic republish of lost wakes to the Celery beat schedule of a worker app.

    A wake whose publish failed (or whose enqueuing process died before publishing) leaves a
    durable PENDING row nobody delivers; each tick publishes the wake again for rows that stayed
    PENDING for one interval. The schedule runs only where Celery beat runs.
    """
    if interval_seconds <= 0:
        raise ValueError("the pending wake republish interval must be positive")

    def _trigger() -> None:
        task_queue.republish_pending_wakes(min_age_seconds=interval_seconds)

    app.task(name=PENDING_WAKE_REPUBLISH_TRIGGER_NAME, shared=False)(_trigger)
    app.conf.beat_schedule = {
        **(app.conf.beat_schedule or {}),
        PENDING_WAKE_REPUBLISH_TRIGGER_NAME: {
            "task": PENDING_WAKE_REPUBLISH_TRIGGER_NAME,
            "schedule": interval_seconds,
        },
    }


__all__ = [
    "PENDING_WAKE_REPUBLISH_TRIGGER_NAME",
    "DEFAULT_PENDING_WAKE_REPUBLISH_INTERVAL_SECONDS",
    "schedule_pending_wake_republish",
    "ARTIFACT_RETENTION_SWEEP_TRIGGER_NAME",
    "DEFAULT_ARTIFACT_SWEEP_INTERVAL_SECONDS",
    "schedule_artifact_retention_sweep",
    "NEXUS_TASK_V2_LOGICAL_NAME",
    "WorkerArtifactServices",
    "build_nexus_task_execution_registry",
    "compose_worker_artifact_services",
    "create_nexus_celery_worker_app",
]
