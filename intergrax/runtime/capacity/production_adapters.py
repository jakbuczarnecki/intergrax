# © Artur Czarnecki. All rights reserved.

"""Production-scale worker pool and deployment adapter contracts (AUDIT-IDEAL-30.4)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

from intergrax.contracts.agent_run import RequestIdentity
from intergrax.runtime.capacity.control_plane_governance import (
    EcpResourceTenantResolver,
    parse_deployment_replicas_revision,
    parse_worker_pool_workers_revision,
)
from intergrax.runtime.capacity.governed_capacity_mutation import GovernedCapacityMutationExecutor
from intergrax.runtime.capacity.provisioner import (
    DeploymentCapacityReader,
    ProvisionerExecutionMode,
    ScalingProvisioner,
    WorkerPoolCapacityReader,
)
from intergrax.runtime.governance.control_plane_mutation_authorization import (
    ControlPlaneMutationAuthorizationBoundary,
)

DeploymentBackendKind = Literal["live", "in_memory"]

#: The worker pool adapter only counts worker scale intents; no live worker pool scaler exists.
WORKER_POOL_BACKEND_KIND = "intent_only"


class CapacityBackendPosture(StrEnum):
    """Explicit backend posture for capacity adapter construction (T-IGX-043-B, DP-29).

    ``PRODUCTION`` is the default and never substitutes an in-memory scaler.
    ``CI_DETERMINISTIC`` is an explicit typed opt-in for tests and harness CI only.
    """

    PRODUCTION = "production"
    CI_DETERMINISTIC = "ci_deterministic"


class CapacityBackendNotConfiguredError(RuntimeError):
    """Raised when a production posture has no deployment backend configured."""


@dataclass
class InMemoryDeploymentScaler:
    """Deterministic deployment scaler for harness CI when cluster URL is unset."""

    replicas_by_deployment: dict[str, int] = field(default_factory=dict)

    def scale_workload(self, *, deployment: str, replicas: int) -> int:
        self.replicas_by_deployment[deployment] = max(0, replicas)
        return self.replicas_by_deployment[deployment]

    def get_replicas(self, *, deployment: str) -> int:
        return self.replicas_by_deployment.get(deployment, 1)


@dataclass
class IntentOnlyWorkerPoolScaler:
    """Records worker pool scale intents for production hosts."""

    worker_count: int = 1

    def scale_workers(self, *, delta: int) -> int:
        self.worker_count = max(1, self.worker_count + delta)
        return self.worker_count

    def get_worker_count(self) -> int:
        return self.worker_count


@dataclass(frozen=True, slots=True)
class DeploymentCapacityObservation:
    """Read-only deployment capacity view for production diagnostics."""

    _backend: InMemoryDeploymentScaler | object

    def get_replicas(self, *, deployment: str) -> int:
        reader = self._backend
        return reader.get_replicas(deployment=deployment)


@dataclass(frozen=True, slots=True)
class WorkerPoolCapacityObservation:
    """Read-only worker pool capacity view for production diagnostics."""

    _backend: IntentOnlyWorkerPoolScaler

    def get_worker_count(self) -> int:
        return self._backend.get_worker_count()


def resolve_deployment_backend(
    *,
    posture: CapacityBackendPosture = CapacityBackendPosture.PRODUCTION,
) -> tuple[InMemoryDeploymentScaler | object, DeploymentBackendKind]:
    """Use the REST cluster client when INTERGRAX_KUBERNETES_URL is configured.

    Without a cluster URL the default ``PRODUCTION`` posture raises
    ``CapacityBackendNotConfiguredError``; the in-memory scaler is returned only for the
    explicit ``CI_DETERMINISTIC`` posture.
    """
    if os.environ.get("INTERGRAX_KUBERNETES_URL", "").strip():
        from intergrax.integrations.providers.cloud_platform.kubernetes.bundle import (
            create_kubernetes_cloud_platform,
        )

        return create_kubernetes_cloud_platform(), "live"
    if posture is not CapacityBackendPosture.CI_DETERMINISTIC:
        raise CapacityBackendNotConfiguredError(
            "deployment backend not configured: set INTERGRAX_KUBERNETES_URL "
            "(the in-memory scaler is available only for CapacityBackendPosture.CI_DETERMINISTIC)",
        )
    return InMemoryDeploymentScaler(replicas_by_deployment={"nexus-host": 2}), "in_memory"


@dataclass(frozen=True, slots=True)
class ProductionCapacityAdapters:
    governed_executor: GovernedCapacityMutationExecutor
    deployment_backend: DeploymentBackendKind
    deployment_observation: DeploymentCapacityReader
    worker_pool_observation: WorkerPoolCapacityReader


def build_production_capacity_adapters(
    *,
    mutation_boundary: ControlPlaneMutationAuthorizationBoundary | None = None,
    tenant_resolver: EcpResourceTenantResolver | None = None,
    backend_posture: CapacityBackendPosture = CapacityBackendPosture.PRODUCTION,
) -> ProductionCapacityAdapters:
    """Wire production worker pool and deployment adapters behind governed capacity mutation facade.

    The worker pool adapter is intent-only (``WORKER_POOL_BACKEND_KIND``). Without a cluster URL the
    default posture raises ``CapacityBackendNotConfiguredError``.
    """
    deployment_scaler, backend_kind = resolve_deployment_backend(posture=backend_posture)
    worker_pool_scaler = IntentOnlyWorkerPoolScaler(worker_count=2)
    provisioner = ScalingProvisioner(
        deployment_scaler=deployment_scaler,
        worker_pool_scaler=worker_pool_scaler,
        execution_mode=ProvisionerExecutionMode.GOVERNED_ONLY,
    )
    governed_executor = GovernedCapacityMutationExecutor(
        provisioner=provisioner,
        mutation_boundary=mutation_boundary,
        tenant_resolver=tenant_resolver,
    )
    return ProductionCapacityAdapters(
        governed_executor=governed_executor,
        deployment_backend=backend_kind,
        deployment_observation=DeploymentCapacityObservation(_backend=deployment_scaler),
        worker_pool_observation=WorkerPoolCapacityObservation(_backend=worker_pool_scaler),
    )


def apply_production_scale_probe(
    adapters: ProductionCapacityAdapters,
    *,
    principal: RequestIdentity,
    tenant_id: str,
    deployment_mutation_id: str,
    worker_pool_mutation_id: str,
    deployment: str = "nexus-host",
    worker_pool_id: str = "default",
) -> bool:
    """Exercise governed deployment and worker pool adapter paths for gate evidence."""
    deployment_result = adapters.governed_executor.scale_deployment(
        principal=principal,
        tenant_id=tenant_id,
        mutation_id=deployment_mutation_id,
        deployment=deployment,
        delta=1,
    )
    worker_pool_result = adapters.governed_executor.scale_worker_pool(
        principal=principal,
        tenant_id=tenant_id,
        mutation_id=worker_pool_mutation_id,
        pool_id=worker_pool_id,
        delta=1,
    )
    _, deployment_target = parse_deployment_replicas_revision(deployment_result.applied_target_revision)
    _, worker_pool_target = parse_worker_pool_workers_revision(worker_pool_result.applied_target_revision)
    replicas_ok = True
    if adapters.deployment_backend == "in_memory":
        replicas_ok = adapters.deployment_observation.get_replicas(deployment=deployment) >= deployment_target
    return (
        deployment_result.authorization_evidence.mutation_id == deployment_mutation_id
        and worker_pool_result.authorization_evidence.mutation_id == worker_pool_mutation_id
        and replicas_ok
        and adapters.worker_pool_observation.get_worker_count() >= worker_pool_target
    )
