# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Assemble FastAPI Core + Legal serving into a deployable application."""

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
from intergrax.applications._shared.harness_host_runtime import (
    build_harness_host_runtime,
)
from intergrax.applications._shared.host_queue_execution_wiring import (
    apply_queue_worker_environment_profile,
    resolve_host_queue_execution_dependencies,
)
from intergrax.applications._shared.host_tenant_refusal import (
    TenantBoundRunService,
    register_host_tenant_refusal,
)
from intergrax.applications._shared.identity_wiring import wire_application_identity
from intergrax.applications._shared.interaction_wiring import wire_interaction_intake_service
from intergrax.applications._shared.notification_wiring import resolve_host_notification_adapter
from intergrax.applications._shared.plugin_bootstrap import attach_plugin_shutdown
from intergrax.applications._shared.product_observability_dashboard_wiring import (
    wire_harness_product_observability_dashboard,
)
from intergrax.applications._shared.production_platform_persistence import (
    resolve_harness_host_profile_persistence_kwargs_from_composition,
    resolve_reference_production_strict_host_environment,
)
from intergrax.applications._shared.production_process_composition import (
    ProductionProcessComposition,
)
from intergrax.applications._shared.queue_worker_wiring import wire_optional_queue_execution
from intergrax.applications._shared.registry_projection import MaterializedRegistryProjection
from intergrax.applications._shared.run_route_identity import fail_closed_identity_source
from intergrax.applications._shared.startup_resource_release import releases_resources_on_startup_failure
from intergrax.applications._shared.task_control_wiring import (
    build_reliability_task_enricher,
    wire_harness_task_control,
)
from intergrax.applications._shared.workspace_cleanup_wiring import (
    apply_factory_lifespans,
    build_factory_lifespans,
)
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.background_tasks.active_work import ActiveWorkSource
from intergrax.contracts.orchestration_capability_tokens import orchestration_capabilities_from_triggers
from intergrax.debug.store import open_default_task_checkpoint_persistence
from intergrax.fastapi_core.app_factory import create_app
from intergrax.fastapi_core.auth.api_key import ApiKeyConfig
from intergrax.fastapi_core.config import ApiConfig, ApiEnvironment
from intergrax.fastapi_core.runs.store_memory import InMemoryRunStore
from intergrax.integrations.contracts.document_store_process_durability import (
    document_store_survives_process_restart,
)
from intergrax.runtime.interactions.router import create_interaction_intake_router
from intergrax.runtime.persistence.sqlite_composition import create_sqlite_human_decision_store
from intergrax.runtime.task.host_task_execution_run_adapter import HostTaskExecutionRunAdapter
from starlette.middleware.cors import CORSMiddleware

from legal_application.host.host_runtime_composition import (
    LegalHostRuntimeComposition,
    resolve_legal_memory_admission_evidence,
)
from legal_application.host.orchestration_decision_requirement_policy import (
    resolve_legal_harness_orchestration_decision_requirement_policy,
)
from legal_application.host.retention_wiring import (
    resolve_legal_retention_wiring,
)
from legal_application.host.settings import LegalBackendSettings
from legal_application.host.wiring import (
    LegalHostConfigurationError,
    apply_operator_notification_channel,
    build_legal_environment_profile,
    build_legal_manifest,
    declare_legal_tool_admission,
)
from legal_application.serving.fastapi_router import mount_legal_agent_routes


@releases_resources_on_startup_failure
def create_legal_backend_app(
    *,
    registry_projection: MaterializedRegistryProjection,
    process_composition: ProductionProcessComposition | None = None,
    settings: LegalBackendSettings | None = None,
    trace_db_path: Path | None = None,
    runtime_events_db_path: Path | None = None,
    document_store: object | None = None,
    key_value_cache: object | None = None,
    host_runtime: LegalHostRuntimeComposition | None = None,
) -> FastAPI:
    """
    Production host: Intergrax FastAPI Core (health, runs, middleware) + Legal Agent routes.

    Environment variables are read when ``settings`` is omitted (see :mod:`legal_application.host.settings`).

    Uvicorn::

        uvicorn legal_application.host.main:app --host 0.0.0.0 --port 8000
    """
    settings = settings or LegalBackendSettings.from_env()
    resolved_host_runtime = host_runtime or LegalHostRuntimeComposition()

    api_key_config = ApiKeyConfig(keys=settings.api_keys_map) if settings.api_keys_map else None

    manifest = build_legal_manifest(settings)
    env = manifest.environment or build_legal_environment_profile(settings)
    env = apply_operator_notification_channel(env)
    env = declare_legal_tool_admission(env)
    if settings.include_queue_worker and document_store is None and key_value_cache is None:
        # The queue worker takes only restart-durable shared stores bound by the composition root.
        bound = (
            process_composition.agent_platform_runtime.platform_persistence if process_composition is not None else None
        )
        if bound is not None and document_store_survives_process_restart(bound.document_store):
            document_store, key_value_cache = bound.document_store, bound.kv_store
        else:
            env = apply_queue_worker_environment_profile(env)
    production_mode = env.execution_mode is ExecutionMode.STRICT
    # Without a process composition nothing is substituted: the strict runtime gates fail closed.
    contract_authority = None
    continuation_store = None
    composition_evidence = None
    if process_composition is not None:
        continuation_store = process_composition.execution_continuation_state_store
        composition_evidence = process_composition.memory_admission_evidence
        # Process-local stores never stand in for the queue worker's platform storage.
        if not settings.include_queue_worker:
            persistence = resolve_harness_host_profile_persistence_kwargs_from_composition(
                production_mode=production_mode,
                composition=process_composition,
            )
            document_store = document_store or persistence.document_store
            key_value_cache = key_value_cache or persistence.key_value_cache
        if production_mode:
            if continuation_store is None:
                raise LegalHostConfigurationError(
                    "Legal STRICT host requires a durable execution continuation store "
                    "bound to the process composition."
                )
            env = resolve_reference_production_strict_host_environment(env)
            projection_authority = process_composition.agent_platform_runtime.registry_projection_authority
            contract_authority = projection_authority.roster_contract_authority_for(
                resolved=projection_authority.require_for_revision(
                    application_id=manifest.app_id,
                    application_environment_id=env.profile_id,
                    runtime_revision_id=registry_projection.evidence.runtime_revision_id,
                ),
                manifest=manifest,
            )
    host_notification_adapter = resolve_host_notification_adapter(
        env,
        integration_profile=env.integration_profile,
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
        document_store=document_store,
        key_value_cache=key_value_cache,
        orchestration_decision_requirement_policy=(
            resolve_legal_harness_orchestration_decision_requirement_policy(
                resolved_host_runtime.orchestration_decision_requirement_policy,
            )
        ),
        notification_adapter=host_notification_adapter,
        memory_admission_evidence=(
            resolved_host_runtime.memory_admission_evidence
            or composition_evidence
            or resolve_legal_memory_admission_evidence()
        ),
        agent_contract_authority=contract_authority,
        execution_continuation_state_store=continuation_store,
        tenant_id=settings.host_tenant_id.strip() or None,
        human_decision_store=create_sqlite_human_decision_store(),
        checkpoint_store=checkpoint_store,
    )
    host_execution = runtime.execution
    registry = runtime.registry
    observability = runtime.observability
    platform = bootstrap_harness_host_platform(runtime)
    task_enricher = build_reliability_task_enricher(
        env,
        agent_checkpoint_store=runtime.agent_checkpoint_store,
        compensation_queue_store=runtime.compensation_queue_store,
        idempotency_store=runtime.reliability.idempotency_store,
    )
    graph_spec = env.graph_spec
    orchestration_triggers = orchestration_capabilities_from_triggers(
        graph_spec.trigger_capabilities if graph_spec is not None else None,
    )
    pipeline_capability_suffix = graph_spec.pipeline_capability_suffix if graph_spec is not None else ".pipeline"
    scheduler_wiring = wire_harness_host_long_running_scheduler(
        runtime,
        checkpoint_store=checkpoint_store,
        host_execution=host_execution,
        task_enricher=task_enricher,
        notification_adapter=host_notification_adapter,
        poll_interval_seconds=settings.scheduler_poll_seconds,
        enabled=settings.include_scheduler,
    )

    run_store = InMemoryRunStore()
    inline_adapter = HostTaskExecutionRunAdapter(host_execution, task_enricher=task_enricher)
    run_service = TenantBoundRunService(run_store, inline_adapter, host_tenant_id=settings.host_tenant_id)
    inline_adapter.bind_run_service(run_service)
    wiring_context = runtime.env_wiring.composition.tool_wiring_context
    queue_document_store = wiring_context.document_store if wiring_context is not None else None
    retention = resolve_legal_retention_wiring(
        settings,
        production_mode=production_mode,
        required_topology=env.meta.required_persistence_topology,
        document_store=queue_document_store,
    )
    queue_celery_app: object | None = None
    queue_active_work_sources: tuple[ActiveWorkSource, ...] = ()
    if settings.include_queue_worker:
        queue_dependencies = resolve_host_queue_execution_dependencies(runtime)
        queue_wiring = wire_optional_queue_execution(
            enabled=True,
            host_execution=host_execution,
            registry=registry,
            run_service=run_service,
            task_enricher=task_enricher,
            app_name="legal_nexus_worker",
            kv_store=queue_dependencies.kv_store,
            causal_evidence_persistence=queue_dependencies.causal_evidence_persistence,
            orchestration_triggers=orchestration_triggers,
            pipeline_capability_suffix=pipeline_capability_suffix,
            production_mode=production_mode,
            document_store=queue_document_store,
            idempotency_store=runtime.reliability.idempotency_store,
            required_idempotency_persistence_topology=env.meta.required_persistence_topology,
            artifact_store=retention.artifact_store if retention is not None else None,
            artifact_audit=retention.audit if retention is not None else None,
            artifact_sweep_tenant_ids=retention.tenant_ids if retention is not None else (),
        )
        run_service.bind_execution_adapter(queue_wiring.execution_adapter)
        queue_celery_app = queue_wiring.celery_app
        queue_active_work_sources = queue_wiring.active_work_sources

    api_cfg = ApiConfig(
        environment=settings.environment,
        api_prefix="/v1",
        cors_allow_origins=settings.cors_allow_origins,
        allowed_hosts=settings.allowed_hosts,
        api_key_config=api_key_config,
        run_store=run_store,
        run_service=run_service,
    )
    app = create_app(api_cfg)
    register_host_tenant_refusal(app)

    if settings.openapi_enabled_override is True:
        app.docs_url = "/docs"
        app.redoc_url = "/redoc"
        app.openapi_url = "/openapi.json"
    elif settings.openapi_enabled_override is False:
        app.docs_url = None
        app.redoc_url = None
        app.openapi_url = None

    if settings.cors_allow_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=sorted(settings.cors_allow_origins),
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    mount_legal_agent_routes(
        app,
        registry=registry,
        default_agent_id=settings.legal_default_agent_id,
        prefix=settings.route_prefix,
        identity_source=fail_closed_identity_source(env, settings.identity_source),
        trace_store=observability.trace_store,
        host_execution=host_execution,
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

    if settings.environment == ApiEnvironment.PROD:
        app.title = "Intergrax Legal API"
    else:
        app.title = "Intergrax Legal API (dev)"

    scheduler = scheduler_wiring.scheduler if scheduler_wiring is not None else None
    if settings.include_mcp:
        from intergrax.applications._shared.mcp_import_guard import load_mcp_coupling

        load_mcp_coupling()
        from intergrax.applications._shared.fastapi_mcp import couple_harness_host_fastapi_with_mcp
        from intergrax.applications._shared.identity_wiring import (
            resolve_mcp_composition_harness_auth,
        )
        from intergrax.applications._shared.wiring_posture import wiring_fails_closed

        from legal_application.mcp.server import build_legal_mcp_server

        mcp = build_legal_mcp_server(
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
    # The Celery worker/beat process runs this app; the retention sweep is on its beat schedule.
    app.state.queue_celery_app = queue_celery_app
    app.state.queue_active_work_sources = queue_active_work_sources
    return app
