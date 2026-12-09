# © Artur Czarnecki. All rights reserved.

"""LKW Kafka background worker process entrypoint (LKW.4E)."""

from __future__ import annotations

import asyncio
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

from intergrax.applications._shared.diagnostic_read_wiring import (
    resolve_host_diagnostic_read_dependencies,
)
from intergrax.applications._shared.diagnostic_runtime_wiring import (
    build_diagnostic_orchestrator,
)
from intergrax.applications._shared.harness_host_runtime import HarnessHostRuntime
from intergrax.applications._shared.hosted_application_diagnostic_wiring import (
    HostedDiagnosticTenantBinding,
    build_hosted_application_diagnostic_event_publisher,
)
from intergrax.applications._shared.production_host_composition import (
    bootstrap_production_registry_projection,
)
from intergrax.applications._shared.production_process_composition import (
    ProductionProcessComposition,
    create_reference_production_process_composition,
)
from intergrax.applications._shared.reference_host_capability_composition import (
    build_reference_host_application_composition,
)
from intergrax.applications._shared.reference_production_governance_wiring import (
    wire_governed_reference_production_launcher,
)
from intergrax.applications._shared.reference_runtime_materialization import (
    prepare_reference_runtime_materialization,
)
from intergrax.applications._shared.registry_projection import MaterializedRegistryProjection
from intergrax.applications._shared.registry_projection_input_bundle import (
    reference_admission_mutation_id,
)
from intergrax.applications._shared.roster_agent_contract_authority import ContractAuthority
from intergrax.applications._shared.startup_resource_release import (
    releases_resources_on_startup_failure,
)
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.contracts.execution_continuation_state_store import ExecutionContinuationStateStore
from intergrax.hosting import (
    BootstrapIdentitySnapshot,
    BootstrapReadinessLevel,
    BootstrapSurfaceKind,
    HostedBootstrapFailureProducer,
    HostedProcessBootstrapContext,
    HostedProcessBootstrapPhase,
    LoggingBootstrapFailureReporter,
    mint_bootstrap_attempt_id,
    run_guarded_hosted_bootstrap_segment,
    run_guarded_hosted_process_bootstrap,
)
from intergrax.hosting.contracts.context import HostedApplicationEventPublisher
from intergrax.integrations.contracts.document_store import DocumentStore

from local_workspace_application.host.background_worker_constructor import (
    BackgroundWorkerConstructor,
    BlockingBackgroundWorker,
)
from local_workspace_application.host.background_worker_factory import (
    LocalWorkspaceBackgroundWorkerWiring,
    build_local_workspace_background_worker_wiring,
)
from local_workspace_application.host.continuation_state import (
    LocalWorkspaceContinuationRole,
    open_local_workspace_continuation_state_store,
)
from local_workspace_application.host.environment_profile import (
    build_local_workspace_environment_profile,
)
from local_workspace_application.host.host_runtime_composition import (
    build_local_workspace_harness_host_runtime,
    resolve_local_workspace_agent_contract_authority,
    resolve_local_workspace_host_tenant_binding,
)
from local_workspace_application.host.message_bus_wiring import local_workspace_message_bus_enabled
from local_workspace_application.host.observability_wiring import (
    resolve_local_workspace_observability_exporter,
)
from local_workspace_application.host.reference_lifecycle_input import (
    build_local_workspace_reference_lifecycle_input,
)
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings
from local_workspace_application.manifest import LOCAL_WORKSPACE_APPLICATION_MANIFEST
from local_workspace_application.workspaces.document_store_factory import (
    resolve_lkw_runtime_document_store,
)

logger = logging.getLogger(__name__)

_BACKGROUND_WORKER_PROCESS_ROLE = "background_worker"

_BOOTSTRAP_FAILURE_PRODUCER = HostedBootstrapFailureProducer(
    reporters=[LoggingBootstrapFailureReporter()],
)


@dataclass(frozen=True, slots=True)
class LocalWorkspaceWorkerBootstrapDiagnostics:
    event_publisher: HostedApplicationEventPublisher
    diagnostic_tenant: HostedDiagnosticTenantBinding
    runtime: HarnessHostRuntime | None = None


def _resolve_settings(
    settings: LocalWorkspaceBackendSettings | None,
) -> LocalWorkspaceBackendSettings:
    if settings is not None:
        return settings
    candidate_settings = LocalWorkspaceBackendSettings.from_env()
    if not isinstance(candidate_settings, LocalWorkspaceBackendSettings):
        raise TypeError("local workspace settings factory returned an invalid type")
    return candidate_settings


def activate_local_workspace_reference_production_authority(
    settings: LocalWorkspaceBackendSettings | None = None,
    *,
    environment_profile: ApplicationEnvironmentProfile | None = None,
) -> tuple[ProductionProcessComposition, MaterializedRegistryProjection]:
    """Deploy/activate reference production lifecycle and resolve registry projection."""
    resolved_settings = _resolve_settings(settings)
    env = environment_profile or build_local_workspace_environment_profile(resolved_settings)
    composition = create_reference_production_process_composition(
        application_composition=build_reference_host_application_composition(
            env,
            application_id=LOCAL_WORKSPACE_APPLICATION_MANIFEST.app_id,
        ),
    )
    projection_input, activation_request = build_local_workspace_reference_lifecycle_input(
        resolved_settings,
    )
    launcher, governance = wire_governed_reference_production_launcher(composition, env)
    prepare_reference_runtime_materialization(
        composition.agent_platform_runtime.stores,
        projection_input,
        artifact_locator=activation_request.artifact_locator,
    )
    launcher.deploy_and_activate(
        projection_input,
        activation_request,
        principal=governance.principal,
        admission_mutation_id=reference_admission_mutation_id(projection_input.runtime_revision.runtime_revision_id),
    )
    registry_projection = bootstrap_production_registry_projection(
        application_id=LOCAL_WORKSPACE_APPLICATION_MANIFEST.app_id,
        application_environment_id=env.profile_id,
        stores=composition.agent_platform_runtime.stores,
    )
    return composition, registry_projection


def _build_worker_diagnostic_runtime(
    *,
    registry_projection: MaterializedRegistryProjection,
    settings: LocalWorkspaceBackendSettings,
    document_store: DocumentStore,
    environment_profile: ApplicationEnvironmentProfile,
    agent_contract_authority: ContractAuthority | None,
    execution_continuation_state_store: ExecutionContinuationStateStore,
) -> HarnessHostRuntime:
    return build_local_workspace_harness_host_runtime(
        settings=settings,
        registry_projection=registry_projection,
        manifest=LOCAL_WORKSPACE_APPLICATION_MANIFEST,
        environment=environment_profile,
        document_store=document_store,
        idempotency_db_path=Path(settings.idempotency_db_path),
        agent_contract_authority=agent_contract_authority,
        execution_continuation_state_store=execution_continuation_state_store,
    ).runtime


def build_local_workspace_worker_bootstrap_diagnostics(
    *,
    registry_projection: MaterializedRegistryProjection,
    settings: LocalWorkspaceBackendSettings,
    environment_profile: ApplicationEnvironmentProfile,
    document_store: DocumentStore,
    agent_contract_authority: ContractAuthority | None = None,
    execution_continuation_state_store: ExecutionContinuationStateStore | None = None,
) -> LocalWorkspaceWorkerBootstrapDiagnostics:
    host_tenant_binding = resolve_local_workspace_host_tenant_binding(settings)
    tenant_binding = HostedDiagnosticTenantBinding(
        tenant_id=host_tenant_binding.tenant_id,
    )
    runtime = _build_worker_diagnostic_runtime(
        registry_projection=registry_projection,
        settings=settings,
        document_store=document_store,
        environment_profile=environment_profile,
        agent_contract_authority=agent_contract_authority,
        execution_continuation_state_store=execution_continuation_state_store
        or open_local_workspace_continuation_state_store(settings, LocalWorkspaceContinuationRole.WORKER),
    )
    dependencies = resolve_host_diagnostic_read_dependencies(runtime)
    orchestrator = build_diagnostic_orchestrator(dependencies)
    observability_exporter = resolve_local_workspace_observability_exporter(settings)
    event_publisher = build_hosted_application_diagnostic_event_publisher(
        tenant_binding=tenant_binding,
        orchestrator=orchestrator,
        observability_exporter=observability_exporter,
    )
    return LocalWorkspaceWorkerBootstrapDiagnostics(
        event_publisher=event_publisher,
        diagnostic_tenant=tenant_binding,
        runtime=runtime,
    )


async def _run_guarded_worker_bootstrap(
    *,
    bootstrap_context: HostedProcessBootstrapContext,
    event_publisher: HostedApplicationEventPublisher,
    settings: LocalWorkspaceBackendSettings,
    registry_projection: MaterializedRegistryProjection,
    document_store: DocumentStore,
    worker_constructor: BackgroundWorkerConstructor | None = None,
    agent_contract_authority: ContractAuthority | None = None,
    execution_continuation_state_store: ExecutionContinuationStateStore | None = None,
) -> LocalWorkspaceBackgroundWorkerWiring:
    wiring = await run_guarded_hosted_process_bootstrap(
        context=bootstrap_context,
        phase=HostedProcessBootstrapPhase.WORKER_CONSTRUCTION,
        event_publisher=event_publisher,
        bootstrap=lambda: build_local_workspace_background_worker_wiring(
            manifest=LOCAL_WORKSPACE_APPLICATION_MANIFEST,
            registry_projection=registry_projection,
            settings=settings,
            document_store=document_store,
            worker_constructor=worker_constructor,
            agent_contract_authority=agent_contract_authority,
            execution_continuation_state_store=execution_continuation_state_store,
        ),
    )
    logger.info("Starting LKW Kafka background worker for lkw.background_ingest.v1")
    worker = wiring.worker
    if not isinstance(worker, BlockingBackgroundWorker):
        raise TypeError("background worker wiring returned an invalid worker type")

    def _start_worker() -> None:
        # worker.start() blocks while the worker consumes; retention is scheduled for that lifetime.
        try:
            wiring.retention_schedule.start()
            worker.start()
        finally:
            wiring.retention_schedule.close()

    await run_guarded_hosted_process_bootstrap(
        context=bootstrap_context,
        phase=HostedProcessBootstrapPhase.STARTUP,
        event_publisher=event_publisher,
        bootstrap=_start_worker,
    )
    return wiring


@releases_resources_on_startup_failure
def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not local_workspace_message_bus_enabled():
        logger.error("LOCAL_WORKSPACE_ENABLE_MESSAGE_BUS must be true for the background worker")
        return 1

    bootstrap_attempt_id = mint_bootstrap_attempt_id()
    settings = _resolve_settings(None)
    settings.validate_for_runtime()
    environment_profile = build_local_workspace_environment_profile(settings)
    composition, registry_projection = activate_local_workspace_reference_production_authority(
        settings,
        environment_profile=environment_profile,
    )
    agent_contract_authority = resolve_local_workspace_agent_contract_authority(
        process_composition=composition,
        registry_projection=registry_projection,
        environment=environment_profile,
    )
    document_store = resolve_lkw_runtime_document_store(settings)
    continuation_state_store = open_local_workspace_continuation_state_store(
        settings, LocalWorkspaceContinuationRole.WORKER
    )
    bootstrap_identity = BootstrapIdentitySnapshot(
        bootstrap_attempt_id=bootstrap_attempt_id,
        application_id=LOCAL_WORKSPACE_APPLICATION_MANIFEST.app_id,
        process_role=_BACKGROUND_WORKER_PROCESS_ROLE,
    )
    bootstrap_diagnostics = run_guarded_hosted_bootstrap_segment(
        producer=_BOOTSTRAP_FAILURE_PRODUCER,
        readiness_at_failure=BootstrapReadinessLevel.B3_TENANT_BINDING,
        stage=HostedProcessBootstrapPhase.DEPENDENCY_RESOLUTION,
        identity=bootstrap_identity,
        surface_kind=BootstrapSurfaceKind.WORKER_BACKGROUND,
        segment=lambda: build_local_workspace_worker_bootstrap_diagnostics(
            registry_projection=registry_projection,
            settings=settings,
            environment_profile=environment_profile,
            document_store=document_store,
            agent_contract_authority=agent_contract_authority,
            execution_continuation_state_store=continuation_state_store,
        ),
    )
    bootstrap_context = HostedProcessBootstrapContext.create(
        application_id=LOCAL_WORKSPACE_APPLICATION_MANIFEST.app_id,
        process_role=_BACKGROUND_WORKER_PROCESS_ROLE,
    )
    try:
        wiring = asyncio.run(
            _run_guarded_worker_bootstrap(
                bootstrap_context=bootstrap_context,
                event_publisher=bootstrap_diagnostics.event_publisher,
                settings=settings,
                registry_projection=registry_projection,
                document_store=document_store,
                agent_contract_authority=agent_contract_authority,
                execution_continuation_state_store=continuation_state_store,
            ),
        )
        wiring.runtime.close()
    finally:
        # Runtimes own non-daemon admission threads; without close() the stopped worker never exits.
        if bootstrap_diagnostics.runtime is not None:
            bootstrap_diagnostics.runtime.close()
        continuation_state_store.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
