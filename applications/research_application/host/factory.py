# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from intergrax.applications._shared.harness_host_auxiliary_wiring import (
    HostTaskExecutionExecutor,
    wire_harness_host_long_running_scheduler,
)
from intergrax.applications._shared.harness_host_composition import (
    bootstrap_harness_host_platform,
)
from intergrax.applications._shared.harness_host_runtime import build_harness_host_runtime
from intergrax.applications._shared.host_tenant_refusal import register_host_tenant_refusal
from intergrax.applications._shared.identity_wiring import bind_fail_closed_harness_identity, wire_application_identity
from intergrax.applications._shared.interaction_wiring import wire_interaction_intake_service
from intergrax.applications._shared.notification_wiring import resolve_host_notification_adapter
from intergrax.applications._shared.plugin_bootstrap import attach_plugin_shutdown
from intergrax.applications._shared.product_observability_dashboard_wiring import (
    wire_harness_product_observability_dashboard,
)
from intergrax.applications._shared.production_platform_persistence import (
    HarnessHostProfilePersistenceKwargs,
    build_reference_production_platform_persistence,
    resolve_harness_host_profile_persistence_kwargs_from_composition,
    resolve_reference_production_strict_host_environment,
)
from intergrax.applications._shared.production_process_composition import (
    ProductionProcessComposition,
)
from intergrax.applications._shared.registry_projection import MaterializedRegistryProjection
from intergrax.applications._shared.startup_resource_release import releases_resources_on_startup_failure
from intergrax.applications._shared.task_control_wiring import (
    build_reliability_task_enricher,
    wire_harness_task_control,
)
from intergrax.applications._shared.unwired_queue_worker_refusal import refuse_unwired_queue_worker
from intergrax.applications._shared.workspace_cleanup_wiring import (
    apply_factory_lifespans,
    build_factory_lifespans,
)
from intergrax.debug.store import open_default_task_checkpoint_persistence
from intergrax.fastapi_core.app_factory import create_app
from intergrax.fastapi_core.config import ApiConfig, ApiEnvironment
from intergrax.runtime.interactions.router import create_interaction_intake_router
from intergrax.runtime.persistence.sqlite_composition import create_sqlite_human_decision_store

from research_application.host.environment_profile import (
    ResearchHostConfigurationError,
    build_research_environment_profile,
    require_research_orchestration_llm_profile,
)
from research_application.host.host_runtime_composition import ResearchHostRuntimeComposition
from research_application.host.orchestration_decision_requirement_policy import (
    resolve_research_harness_orchestration_decision_requirement_policy,
)
from research_application.host.settings import ResearchBackendSettings
from research_application.manifest import RESEARCH_APPLICATION_MANIFEST
from research_application.serving.fastapi_router import mount_research_routes


@releases_resources_on_startup_failure
def create_research_backend_app(
    *,
    registry_projection: MaterializedRegistryProjection,
    process_composition: ProductionProcessComposition | None = None,
    settings: ResearchBackendSettings | None = None,
    trace_db_path: Path | None = None,
    runtime_events_db_path: Path | None = None,
    host_runtime: ResearchHostRuntimeComposition | None = None,
) -> FastAPI:
    settings = settings or ResearchBackendSettings.from_env()
    resolved_host_runtime = host_runtime or ResearchHostRuntimeComposition()
    if not settings.use_nexus_loop:
        raise ValueError(
            "Research backend requires NexusLoop (§41). "
            "Remove RESEARCH_USE_LEGACY_AGENT_ENGINE or set RESEARCH_USE_NEXUS_LOOP=true."
        )
    app = create_app(ApiConfig(environment=ApiEnvironment.DEV))
    register_host_tenant_refusal(app)

    manifest = RESEARCH_APPLICATION_MANIFEST
    env = build_research_environment_profile(settings)
    production_mode = env.execution_mode.value == "strict"
    refuse_unwired_queue_worker(
        host="Research",
        setting_env="RESEARCH_INCLUDE_QUEUE_WORKER",
        include_queue_worker=settings.include_queue_worker,
        production_mode=production_mode,
    )
    require_research_orchestration_llm_profile(settings, env)
    tenant_id = settings.host_tenant_id.strip()
    continuation_store = (
        process_composition.execution_continuation_state_store if process_composition is not None else None
    )
    if production_mode:
        if not tenant_id:
            raise ResearchHostConfigurationError(
                "Research STRICT host requires an explicit tenant: set RESEARCH_HOST_TENANT_ID."
            )
        if continuation_store is None:
            raise ResearchHostConfigurationError(
                "Research STRICT host requires a durable execution continuation store bound to the process composition."
            )
        env = resolve_reference_production_strict_host_environment(env)
    host_notification_adapter = resolve_host_notification_adapter(
        env,
        integration_profile=env.integration_profile,
    )
    if process_composition is not None:
        profile_persistence_kwargs = resolve_harness_host_profile_persistence_kwargs_from_composition(
            production_mode=production_mode,
            composition=process_composition,
        )
    else:
        platform = build_reference_production_platform_persistence()
        profile_persistence_kwargs = HarnessHostProfilePersistenceKwargs(
            key_value_cache=platform.kv_store,
            document_store=platform.document_store,
        )
    contract_authority = None
    if production_mode:
        projection_authority = process_composition.agent_platform_runtime.registry_projection_authority
        contract_authority = projection_authority.roster_contract_authority_for(
            resolved=projection_authority.require_for_revision(
                application_id=manifest.app_id,
                application_environment_id=env.profile_id,
                runtime_revision_id=registry_projection.evidence.runtime_revision_id,
            ),
            manifest=manifest,
        )
    checkpoint_store = open_default_task_checkpoint_persistence()
    runtime = build_harness_host_runtime(
        manifest.model_copy(update={"environment": env}),
        env,
        settings=settings,
        trace_db_path=trace_db_path,
        runtime_events_db_path=(
            runtime_events_db_path
            if runtime_events_db_path is not None or settings.runtime_events_db_path is None
            else Path(settings.runtime_events_db_path)
        ),
        registry_projection=registry_projection,
        orchestration_decision_requirement_policy=(
            resolve_research_harness_orchestration_decision_requirement_policy(
                resolved_host_runtime.orchestration_decision_requirement_policy,
            )
        ),
        document_store=profile_persistence_kwargs.document_store,
        key_value_cache=profile_persistence_kwargs.key_value_cache,
        notification_adapter=host_notification_adapter,
        human_decision_store=create_sqlite_human_decision_store(),
        tenant_id=tenant_id or None,
        agent_contract_authority=contract_authority,
        execution_continuation_state_store=continuation_store,
        memory_admission_evidence=(
            process_composition.memory_admission_evidence if process_composition is not None else None
        ),
        checkpoint_store=checkpoint_store,
    )
    host_execution = runtime.execution
    platform = bootstrap_harness_host_platform(runtime)

    task_enricher = build_reliability_task_enricher(
        env,
        agent_checkpoint_store=runtime.agent_checkpoint_store,
        compensation_queue_store=runtime.compensation_queue_store,
        idempotency_store=runtime.reliability.idempotency_store,
    )
    scheduler_wiring = wire_harness_host_long_running_scheduler(
        runtime,
        checkpoint_store=checkpoint_store,
        host_execution=host_execution,
        task_enricher=task_enricher,
        notification_adapter=host_notification_adapter,
        poll_interval_seconds=settings.scheduler_poll_seconds,
        enabled=settings.include_scheduler,
    )

    mount_research_routes(
        app,
        host_execution=host_execution,
        prefix=settings.route_prefix,
        require_authenticated_principal=bind_fail_closed_harness_identity(app, env),
    )

    wire_harness_product_observability_dashboard(app, runtime=runtime)

    if settings.include_task_control:
        wire_harness_task_control(
            app,
            enabled=True,
            host_execution=host_execution,
            env=env,
            checkpoint_store=checkpoint_store,
            task_route_prefix=settings.task_control_route_prefix,
            task_enricher=task_enricher,
            runtime=runtime,
        )

    if settings.include_interaction_routes:
        interaction_service = wire_interaction_intake_service(
            env=env,
            interaction_surface=settings.interaction_surface,
            task_executor=HostTaskExecutionExecutor(host_execution),
            task_enricher=task_enricher,
        )
        app.include_router(
            create_interaction_intake_router(
                interaction_service,
                execute_default=settings.interaction_execute_default,
            ),
            prefix=settings.interaction_route_prefix,
        )

    app.title = "Intergrax Research API (prototype)"

    scheduler = scheduler_wiring.scheduler if scheduler_wiring is not None else None
    if settings.include_mcp:
        from intergrax.applications._shared.mcp_import_guard import load_mcp_coupling

        load_mcp_coupling()
        from intergrax.applications._shared.fastapi_mcp import couple_harness_host_fastapi_with_mcp
        from intergrax.applications._shared.identity_wiring import (
            resolve_mcp_composition_harness_auth,
        )
        from intergrax.applications._shared.wiring_posture import wiring_fails_closed

        from research_application.mcp.server import build_research_mcp_server

        mcp = build_research_mcp_server(
            host_execution=host_execution,
            registry=runtime.registry,
            route_prefix=settings.route_prefix,
            tool_registry=runtime.env_wiring.tool_wiring.registry,
            fails_closed=wiring_fails_closed(env),
            harness_auth=resolve_mcp_composition_harness_auth(
                env.identity_profile,
                integration_profile=env.integration_profile,
            ),
        )
        extra_lifespans = build_factory_lifespans(
            runtime,
            schedulers=[scheduler] if scheduler else None,
        )
        app = couple_harness_host_fastapi_with_mcp(
            app,
            mcp,
            runtime=runtime,
            env=env,
            mount_path=settings.mcp_mount_path,
            extra_lifespans=extra_lifespans,
        )
    else:
        apply_factory_lifespans(app, runtime, schedulers=[scheduler] if scheduler else None)

    wire_application_identity(
        app,
        env.identity_profile,
        integration_profile=env.integration_profile,
    )
    attach_plugin_shutdown(app, platform.shutdown_callbacks)
    return app
