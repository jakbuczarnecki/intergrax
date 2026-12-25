# © Artur Czarnecki. All rights reserved.

"""Assemble lab routes + debug API for intergrax_assistant_application."""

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
from intergrax.applications._shared.identity_wiring import bind_fail_closed_harness_identity
from intergrax.applications._shared.interaction_wiring import wire_interaction_intake_service
from intergrax.applications._shared.lab_harness_context import lab_harness_context_from_build_context
from intergrax.applications._shared.notification_wiring import resolve_host_notification_adapter
from intergrax.applications._shared.plugin_bootstrap import attach_plugin_shutdown
from intergrax.applications._shared.startup_resource_release import releases_resources_on_startup_failure
from intergrax.applications._shared.task_control_wiring import (
    build_reliability_task_enricher,
    wire_harness_task_control,
)
from intergrax.applications._shared.workspace_cleanup_wiring import (
    apply_factory_lifespans,
    build_factory_lifespans,
)
from intergrax.debug.app import create_debug_app
from intergrax.debug.hitl_service import DebugHitlResumeService
from intergrax.debug.store import open_default_task_checkpoint_persistence
from intergrax.runtime.interactions.router import create_interaction_intake_router
from intergrax.runtime.persistence.sqlite_composition import create_sqlite_human_decision_store

from intergrax_assistant_application.host.agent_builders import (
    build_intergrax_assistant_agent_builders,
)
from intergrax_assistant_application.host.environment_profile import build_intergrax_assistant_environment_profile
from intergrax_assistant_application.host.settings import IntergraxAssistantApplicationSettings
from intergrax_assistant_application.manifest import build_intergrax_assistant_manifest
from intergrax_assistant_application.serving.fastapi_router import mount_intergrax_assistant_routes


@releases_resources_on_startup_failure
def create_intergrax_assistant_application(
    *,
    settings: IntergraxAssistantApplicationSettings | None = None,
    db_path: Path | None = None,
    experiments_db_path: Path | None = None,
    runtime_events_db_path: Path | None = None,
    checkpoints_db_path: Path | None = None,
) -> FastAPI:
    settings = settings or IntergraxAssistantApplicationSettings.from_env()
    manifest = build_intergrax_assistant_manifest(settings)
    env = manifest.environment or build_intergrax_assistant_environment_profile(settings)
    host_notification_adapter = resolve_host_notification_adapter(
        env,
        integration_profile=env.integration_profile,
    )
    checkpoint_store = open_default_task_checkpoint_persistence(db_path=checkpoints_db_path)
    runtime = build_harness_host_runtime(
        manifest,
        env,
        settings=settings,
        trace_db_path=db_path,
        runtime_events_db_path=runtime_events_db_path,
        use_in_memory_trace=db_path is None,
        compose_builders=lambda composition: build_intergrax_assistant_agent_builders(
            tool_profile=composition.tool_profile,
            lab_harness=lab_harness_context_from_build_context(
                composition.factory_context,
                policy_bundle=composition.policy_bundle,
                tool_wiring_context=composition.tool_wiring_context,
                tool_registry=composition.tool_registry,
                meaningful_side_effect_authorization=composition.meaningful_side_effect_authorization,
            ),
        ),
        notification_adapter=host_notification_adapter,
        checkpoint_store=checkpoint_store,
        human_decision_store=create_sqlite_human_decision_store(
            data_dir=checkpoints_db_path.parent if checkpoints_db_path is not None else None,
        ),
    )
    host_execution = runtime.execution
    resolved_registry = runtime.registry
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
    interaction_service = wire_interaction_intake_service(
        env=env,
        interaction_surface=settings.interaction_surface,
        task_executor=HostTaskExecutionExecutor(host_execution),
        task_enricher=task_enricher,
    )
    hitl_service = DebugHitlResumeService(
        host_execution=host_execution,
        checkpoint_store=checkpoint_store,
    )
    app = create_debug_app(
        db_path=runtime.observability.trace_db_path,
        experiments_db_path=experiments_db_path,
        runtime_events_db_path=runtime.observability.runtime_events_db_path,
        checkpoints_db_path=checkpoints_db_path,
        registry=resolved_registry,
        interaction_service=interaction_service,
        hitl_service=hitl_service,
        checkpoint_store=checkpoint_store,
        trace_store=runtime.observability.trace_store,
        runtime_event_store=runtime.observability.runtime_event_store,
    )
    app.title = "Intergrax Intergrax Assistant Lab Application"
    mount_intergrax_assistant_routes(
        app,
        host_execution=host_execution,
        registry=runtime.registry,
        prefix=settings.route_prefix,
        require_authenticated_principal=bind_fail_closed_harness_identity(app, env),
    )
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
        app.include_router(
            create_interaction_intake_router(
                interaction_service,
                execute_default=True,
            ),
            prefix=settings.interaction_route_prefix,
        )
    scheduler = scheduler_wiring.scheduler if scheduler_wiring is not None else None
    if settings.include_mcp:
        from intergrax.applications._shared.mcp_import_guard import load_mcp_coupling

        load_mcp_coupling()
        from intergrax.applications._shared.fastapi_mcp import couple_harness_host_fastapi_with_mcp

        from intergrax_assistant_application.mcp.server import build_intergrax_assistant_mcp_server

        tool_registry = runtime.env_wiring.tool_wiring.registry
        from intergrax.applications._shared.identity_wiring import (
            resolve_mcp_composition_harness_auth,
        )
        from intergrax.applications._shared.wiring_posture import wiring_fails_closed

        mcp = build_intergrax_assistant_mcp_server(
            host_execution=host_execution,
            registry=runtime.registry,
            route_prefix=settings.route_prefix,
            tool_registry=tool_registry,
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
    attach_plugin_shutdown(app, platform.shutdown_callbacks)
    return app
