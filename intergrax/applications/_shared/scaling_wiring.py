# © Artur Czarnecki. All rights reserved.

"""Elastic capacity host wiring (ECP-1.4 / ECP-5.2)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from intergrax.applications._shared.orchestration_wiring import resolve_max_inflight_nodes
from intergrax.applications._shared.production_capacity_governance_wiring import (
    ProductionCapacityGovernance,
)
from intergrax.applications.contracts.application_host import ApplicationProfile
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.distributed.contracts.kv_store import DistributedKVStore
from intergrax.runtime.capacity.action_gate import CapacityActionGate
from intergrax.runtime.capacity.approval_queue import CapacityApprovalQueue
from intergrax.runtime.capacity.ceiling_patcher import BoundedOrchestrationCeilingPatcher
from intergrax.runtime.capacity.collector import CapacitySignalCollector
from intergrax.runtime.capacity.evaluator import ScalingEvaluator
from intergrax.runtime.capacity.event_bridge import CapacityEventBridge
from intergrax.runtime.capacity.events import PublishFn
from intergrax.runtime.capacity.production_adapters import ProductionCapacityAdapters
from intergrax.runtime.capacity.provisioner import ProvisionerExecutionMode, ScalingProvisioner
from intergrax.runtime.capacity.queue_depth import make_queue_depth_provider
from intergrax.runtime.capacity.scheduler import CapacityScheduler
from intergrax.runtime.events.event_bus import RuntimeEventBus
from intergrax.runtime.governance.control_plane_mutation_approval import (
    ControlPlaneMutationApprovalCoordinator,
)


@dataclass(frozen=True, slots=True)
class ApplicationScalingWiring:
    """No-op when scaling policy disabled."""

    collector: CapacitySignalCollector | None
    evaluator: ScalingEvaluator | None
    provisioner: ScalingProvisioner | None
    scheduler: CapacityScheduler | None
    event_bridge: CapacityEventBridge | None
    approval_queue: CapacityApprovalQueue | None


def wire_application_scaling(
    env: ApplicationEnvironmentProfile,
    *,
    event_bus: RuntimeEventBus | None = None,
    publish: PublishFn | None = None,
    queue_depth_provider: Callable[[], float] | None = None,
    kv_store: DistributedKVStore | None = None,
    tenant_id: str | None = None,
    production_capacity_adapters: ProductionCapacityAdapters | None = None,
    production_capacity_governance: ProductionCapacityGovernance | None = None,
) -> ApplicationScalingWiring:
    policy = env.scaling_profile.policy
    if not policy.enabled:
        return ApplicationScalingWiring(None, None, None, None, None, None)
    requires_governed_execution = (
        env.application_profile is ApplicationProfile.PRODUCT and env.scaling_profile.production_adapters_enabled
    )
    resolved_tenant_id = tenant_id
    execution_identity = None
    governed_executor = None
    if requires_governed_execution and production_capacity_governance is not None:
        resolved_tenant_id = production_capacity_governance.tenant_id
        execution_identity = production_capacity_governance.principal
    resolved_queue_depth = queue_depth_provider
    if resolved_queue_depth is None and kv_store is not None:
        # The task index is tenant-partitioned: no tenant, no read (never a default tenant).
        if resolved_tenant_id is None:
            raise ValueError("kv_store queue depth requires an explicit tenant_id")
        resolved_queue_depth = make_queue_depth_provider(kv_store, resolved_tenant_id, provider="celery")
    approval_coordinator: ControlPlaneMutationApprovalCoordinator | None = None
    approval_queue: CapacityApprovalQueue | None = None
    if policy.require_hitl_for_scale_up or requires_governed_execution:
        approval_coordinator = ControlPlaneMutationApprovalCoordinator()
        approval_queue = CapacityApprovalQueue(coordinator=approval_coordinator)
    collector = CapacitySignalCollector(
        publish=publish,
        queue_depth_provider=resolved_queue_depth,
        tenant_id=resolved_tenant_id,
    )
    evaluator = ScalingEvaluator(policy, publish=publish, tenant_id=resolved_tenant_id)
    ceiling_patcher = BoundedOrchestrationCeilingPatcher(
        max_inflight_nodes=resolve_max_inflight_nodes(env) or 8,
    )
    if requires_governed_execution and production_capacity_adapters is not None:
        governed_executor = production_capacity_adapters.governed_executor
        if approval_coordinator is not None:
            governed_executor = governed_executor.with_approval_coordinator(approval_coordinator)
        governed_executor.attach_scheduler_dependencies(
            action_gate=CapacityActionGate(),
            ceiling_patcher=ceiling_patcher,
            publish=publish,
        )
        provisioner = None
    else:
        provisioner = ScalingProvisioner(
            deployment_scaler=None,
            worker_pool_scaler=None,
            action_gate=CapacityActionGate(),
            ceiling_patcher=ceiling_patcher,
            publish=publish,
            execution_mode=(
                ProvisionerExecutionMode.GOVERNED_ONLY
                if requires_governed_execution
                else ProvisionerExecutionMode.UNRESTRICTED
            ),
            tenant_id=resolved_tenant_id,
        )
    scheduler = CapacityScheduler(
        collector=collector,
        evaluator=evaluator,
        provisioner=provisioner,
        approval_queue=approval_queue,
        publish=publish,
        execution_identity=execution_identity,
        governed_capacity_executor=governed_executor,
        tenant_id=resolved_tenant_id,
        requires_governed_execution=requires_governed_execution,
    )
    event_bridge: CapacityEventBridge | None = None
    if event_bus is not None:
        event_bridge = CapacityEventBridge(collector, event_bus)
        event_bridge.attach()
    return ApplicationScalingWiring(
        collector,
        evaluator,
        provisioner,
        scheduler,
        event_bridge,
        approval_queue,
    )
