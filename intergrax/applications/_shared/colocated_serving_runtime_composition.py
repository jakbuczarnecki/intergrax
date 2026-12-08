# © Artur Czarnecki. All rights reserved.

"""Sanctioned production composition bridge: activation commit → handoff → execution admission."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Protocol

from intergrax.agent_distribution.activation import ActivationCommitResult
from intergrax.agent_distribution.activation_domain_coordinator import (
    ActivationDomainCoordinator,
    ActivationDomainCoordinatorError,
    build_activation_domain_coordinator_for_stores,
)
from intergrax.agent_distribution.deployment import (
    DeploymentInstanceRecord,
    DeploymentInstanceState,
    RuntimeDeploymentAdapter,
    RuntimeRevision,
    ServingUnitAttestation,
)
from intergrax.agent_distribution.runtime_revision import (
    MaterializationTopology,
    RuntimeRevisionState,
)
from intergrax.agent_distribution.stores import (
    ApplicationEnvironmentServingStore,
    DeploymentInstanceStore,
    RuntimeRevisionStore,
)
from intergrax.agent_distribution.venv_bundle_colocated_runtime_deployment_adapter import (
    VenvBundleColocatedRuntimeDeploymentAdapter,
)
from intergrax.applications._shared.colocated_serving_unit_execution_admission import (
    StoreBackedColocatedServingUnitExecutionAdmission,
)
from intergrax.applications._shared.colocated_unit_physical_execution_gate import (
    as_colocated_unit_physical_gate,
)
from intergrax.applications._shared.production_process_composition import (
    ProductionProcessComposition,
)
from intergrax.applications._shared.registry_projection import RegistryProjectionInputBundle
from intergrax.applications._shared.serving_runtime_handoff import (
    ColocatedServingUnitRuntimeAccessor,
    ServingRuntimeHandoff,
    authorize_colocated_serving_execution_after_activation,
    establish_serving_runtime_handoff,
)
from intergrax.utils import attribute_access


class ColocatedServingAdmissionTopologyError(ValueError):
    """Unsupported or inconsistent colocated serving admission wiring."""


class ColocatedServingActivationCommitResolutionError(ValueError):
    """Canonical activation commit evidence could not be resolved from durable stores."""


class ColocatedServingDrainCapable(Protocol):
    def begin_drain(
        self,
        revision: RuntimeRevision,
        *,
        serving_unit_ref: str,
    ) -> None: ...

    def begin_drain_for_bound_serving_unit(self, serving_unit_ref: str) -> None: ...


def _require_colocated_serving_drain_capable(
    deployment_adapter: RuntimeDeploymentAdapter,
) -> ColocatedServingDrainCapable:
    begin_drain = attribute_access.optional(deployment_adapter, "begin_drain", None)
    begin_bound = attribute_access.optional(deployment_adapter, "begin_drain_for_bound_serving_unit", None)
    if not callable(begin_drain) or not callable(begin_bound):
        raise ColocatedServingAdmissionTopologyError(
            "colocated serving drain requires begin_drain and begin_drain_for_bound_serving_unit",
        )
    return deployment_adapter  # type: ignore[return-value]


def resolve_traffic_serving_activation_commit(
    *,
    serving_store: ApplicationEnvironmentServingStore,
    revision_store: RuntimeRevisionStore,
    deployment_instance_store: DeploymentInstanceStore,
    application_id: str,
    application_environment_id: str,
) -> ActivationCommitResult:
    """Reconstruct activation commit evidence for the current traffic-serving revision."""
    serving = serving_store.get_serving_record(application_id, application_environment_id)
    if serving is None:
        raise ColocatedServingActivationCommitResolutionError(
            "missing durable serving pointer for application environment",
        )
    revision_id = serving.traffic_serving_revision_id
    if revision_id is None:
        raise ColocatedServingActivationCommitResolutionError(
            "serving pointer lacks traffic_serving_revision_id",
        )
    revision = revision_store.get_revision(revision_id)
    if revision is None:
        raise ColocatedServingActivationCommitResolutionError(
            f"missing runtime revision {revision_id!r} for serving pointer",
        )
    if revision.revision_state is not RuntimeRevisionState.ACTIVE:
        raise ColocatedServingActivationCommitResolutionError(
            "traffic-serving revision is not active",
        )
    if revision.application_id != application_id or revision.application_environment_id != application_environment_id:
        raise ColocatedServingActivationCommitResolutionError(
            "traffic-serving revision scope does not match application environment",
        )
    instance = deployment_instance_store.get_instance(
        application_id,
        application_environment_id,
        revision_id,
    )
    if instance is None:
        raise ColocatedServingActivationCommitResolutionError(
            "missing deployment instance for traffic-serving revision",
        )
    if instance.instance_state is not DeploymentInstanceState.SERVING:
        raise ColocatedServingActivationCommitResolutionError(
            "deployment instance for traffic-serving revision is not serving",
        )
    if instance.serving_unit_ref is None:
        raise ColocatedServingActivationCommitResolutionError(
            "deployment instance lacks serving_unit_ref",
        )
    return ActivationCommitResult(
        serving_record=serving,
        activated_revision=revision,
        candidate_instance=instance,
    )


def validate_colocated_serving_admission_topology(
    *,
    serving_store: ApplicationEnvironmentServingStore,
    deployment_instance_store: DeploymentInstanceStore,
    revision_store: RuntimeRevisionStore,
) -> ActivationDomainCoordinator:
    """Fail closed when store bundle cannot share one activation domain coordinator."""
    try:
        return build_activation_domain_coordinator_for_stores(
            serving_store=serving_store,
            deployment_instance_store=deployment_instance_store,
            revision_store=revision_store,
        )
    except ActivationDomainCoordinatorError as exc:
        raise ColocatedServingAdmissionTopologyError(str(exc)) from exc


def bind_colocated_serving_runtime_after_activation(
    *,
    composition: ProductionProcessComposition,
    activation_commit: ActivationCommitResult,
    attestation: ServingUnitAttestation,
    deployment_instance: DeploymentInstanceRecord,
    projection_input: RegistryProjectionInputBundle,
    colocated_accessor: ColocatedServingUnitRuntimeAccessor,
    serving_store: ApplicationEnvironmentServingStore,
    deployment_instance_store: DeploymentInstanceStore,
    revision_store: RuntimeRevisionStore,
    topology: MaterializationTopology,
    artifact_root: Path,
    physical_adapter: VenvBundleColocatedRuntimeDeploymentAdapter,
    admission_bind_mode: Literal["grant", "reopen"] | None = None,
) -> ProductionProcessComposition:
    """Establish typed handoff, then open physical admission using activation evidence only."""
    activation_domain_coordinator = validate_colocated_serving_admission_topology(
        serving_store=serving_store,
        deployment_instance_store=deployment_instance_store,
        revision_store=revision_store,
    )
    handoff, updated = establish_serving_runtime_handoff(
        composition=composition,
        attestation=attestation,
        deployment_instance=deployment_instance,
        projection_input=projection_input,
        colocated_accessor=colocated_accessor,
        colocated_execution_admission=None,
        topology=topology,
        artifact_root=artifact_root,
    )
    physical_gate = as_colocated_unit_physical_gate(physical_adapter)
    unit_admission_open = physical_adapter.coordinator_verified_unit_serving_admission_open_port(
        attestation.serving_unit_ref
    )
    store_backed_admission = StoreBackedColocatedServingUnitExecutionAdmission(
        physical_gate=physical_gate,
        activation_domain_coordinator=activation_domain_coordinator,
        identity=handoff.identity,
    )
    handoff = handoff.__class__(
        identity=handoff.identity,
        runtime_agent_factory_resolver=handoff.runtime_agent_factory_resolver,
        colocated_execution_admission=store_backed_admission,
        registry_projection_input_bundle=handoff.registry_projection_input_bundle,
    )
    updated = updated.__class__(
        agent_platform_runtime=updated.agent_platform_runtime,
        agent_capability_runtime=updated.agent_capability_runtime,
        provider_invocation_store=updated.provider_invocation_store,
        execution_continuation_state_store=updated.execution_continuation_state_store,
        governed_external_work_host_store_bundle=updated.governed_external_work_host_store_bundle,
        serving_runtime_handoff=handoff,
    )
    resolved_admission_bind_mode: Literal["grant", "reopen"] = (
        admission_bind_mode
        if admission_bind_mode is not None
        else (
            "reopen"
            if physical_adapter.unit_serving_execution_admission_open_for_lifecycle_reopen(
                attestation.serving_unit_ref,
            )
            else "grant"
        )
    )
    admission_authorize = authorize_colocated_serving_execution_after_activation
    admission_kwargs = {
        "activation_commit": activation_commit,
        "handoff": handoff,
        "unit_admission_open": unit_admission_open,
        "activation_domain_coordinator": activation_domain_coordinator,
        "serving_store": serving_store,
        "deployment_instance_store": deployment_instance_store,
        "revision_store": revision_store,
    }
    admission_authorize(
        **admission_kwargs,
        admission_bind_mode=resolved_admission_bind_mode,
    )
    return updated


def close_colocated_serving_execution_admission_on_strict_session_close(
    *,
    deployment_adapter: RuntimeDeploymentAdapter,
    handoff: ServingRuntimeHandoff,
) -> None:
    """Close physical execution admission for the bound handoff unit (revision-independent)."""
    if handoff.colocated_execution_admission is None:
        return
    identity = handoff.identity
    deployment_adapter.close_serving_unit_execution_admission(
        serving_unit_ref=identity.serving_unit_ref,
    )


def begin_colocated_serving_execution_drain_on_strict_session_close(
    *,
    deployment_adapter: RuntimeDeploymentAdapter,
    handoff: ServingRuntimeHandoff,
    revision_store: RuntimeRevisionStore,
) -> None:
    """Revoke new physical execution admission for the bound handoff unit (session close owner)."""
    if handoff.colocated_execution_admission is None:
        return
    drain_capable = _require_colocated_serving_drain_capable(deployment_adapter)
    identity = handoff.identity
    revision = revision_store.get_revision(identity.runtime_revision_id)
    if revision is None:
        raise ColocatedServingAdmissionTopologyError(
            f"missing runtime revision {identity.runtime_revision_id!r} for session close drain",
        )
    drain_capable.begin_drain(
        revision,
        serving_unit_ref=identity.serving_unit_ref,
    )


def revoke_colocated_serving_execution_admission_fail_closed_on_strict_session_close(
    *,
    deployment_adapter: RuntimeDeploymentAdapter,
    handoff: ServingRuntimeHandoff,
    revision_store: RuntimeRevisionStore,
) -> None:
    """
    Revoke physical admission when the canonical session-close drain path failed first.

    Uses adapter-owned unit drain; when durable revision evidence is absent, revokes via
    the bound ``serving_unit_ref`` only (no fabricated revision).
    """
    if handoff.colocated_execution_admission is None:
        return
    drain_capable = _require_colocated_serving_drain_capable(deployment_adapter)
    identity = handoff.identity
    revision = revision_store.get_revision(identity.runtime_revision_id)
    if revision is not None:
        drain_capable.begin_drain(
            revision,
            serving_unit_ref=identity.serving_unit_ref,
        )
        return
    drain_capable.begin_drain_for_bound_serving_unit(identity.serving_unit_ref)


__all__ = [
    "ColocatedServingActivationCommitResolutionError",
    "ColocatedServingAdmissionTopologyError",
    "close_colocated_serving_execution_admission_on_strict_session_close",
    "begin_colocated_serving_execution_drain_on_strict_session_close",
    "revoke_colocated_serving_execution_admission_fail_closed_on_strict_session_close",
    "bind_colocated_serving_runtime_after_activation",
    "resolve_traffic_serving_activation_commit",
    "validate_colocated_serving_admission_topology",
]
