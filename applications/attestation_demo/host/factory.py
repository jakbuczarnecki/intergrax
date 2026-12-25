# © Artur Czarnecki. All rights reserved.

"""Assemble lab routes + debug API for attestation_demo (partner PoC)."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from intergrax.applications._shared.attestation_runtime_bridge import build_boundary_event_buffer
from intergrax.applications._shared.harness_host_composition import (
    bootstrap_harness_host_platform,
)
from intergrax.applications._shared.harness_host_runtime import build_harness_host_runtime
from intergrax.applications._shared.identity_wiring import bind_fail_closed_harness_identity
from intergrax.applications._shared.lab_harness_context import lab_harness_context_from_build_context
from intergrax.applications._shared.plugin_bootstrap import attach_plugin_shutdown
from intergrax.applications._shared.startup_resource_release import releases_resources_on_startup_failure
from intergrax.applications._shared.task_control_wiring import (
    build_reliability_task_enricher,
    wire_harness_task_control,
)
from intergrax.applications._shared.workspace_cleanup_wiring import (
    apply_factory_lifespans,
)
from intergrax.contracts.execution_terminal import ExecutionTerminalPersistenceProvider
from intergrax.debug.app import create_debug_app
from intergrax.debug.hitl_service import DebugHitlResumeService
from intergrax.debug.store import open_default_task_checkpoint_persistence
from intergrax.integrations.contracts.document_store import DocumentStore
from intergrax.runtime.attestation.buffer import BoundaryEventBuffer
from intergrax.runtime.persistence.sqlite_composition import create_sqlite_human_decision_store

from attestation_demo.host.agent_builders import build_attestation_demo_agent_builders
from attestation_demo.host.integration_wiring import wire_attestation_demo_integrations
from attestation_demo.host.settings import AttestationDemoSettings
from attestation_demo.manifest import build_attestation_demo_manifest
from attestation_demo.serving.fastapi_router import mount_attestation_demo_routes


@releases_resources_on_startup_failure
def create_attestation_demo_application(
    *,
    settings: AttestationDemoSettings | None = None,
    db_path: Path | None = None,
    runtime_events_db_path: Path | None = None,
    checkpoints_db_path: Path | None = None,
    document_store: DocumentStore | None = None,
    boundary_event_buffer: BoundaryEventBuffer | None = None,
) -> FastAPI:
    settings = settings or AttestationDemoSettings.from_env()
    integrations = wire_attestation_demo_integrations(
        db_path=db_path,
        document_store=document_store,
    )
    resolved_document_store = integrations.document_store
    manifest = build_attestation_demo_manifest()
    env = manifest.resolved_environment()
    # The host also composes a task checkpoint store; terminal authority stays on the document store.
    env = env.model_copy(
        update={
            "governance": env.governance.model_copy(
                update={
                    "reliability": env.reliability_profile.model_copy(
                        update={
                            "execution_terminal_persistence_provider": (
                                ExecutionTerminalPersistenceProvider.DOCUMENT_STORE
                            ),
                        },
                    ),
                },
            ),
        },
    )
    resolved_buffer = boundary_event_buffer or build_boundary_event_buffer(env) or BoundaryEventBuffer()
    checkpoint_store = open_default_task_checkpoint_persistence(db_path=checkpoints_db_path)
    runtime = build_harness_host_runtime(
        manifest.model_copy(update={"environment": env}),
        env,
        settings=settings,
        trace_db_path=db_path,
        runtime_events_db_path=runtime_events_db_path,
        use_in_memory_trace=db_path is None,
        checkpoints_db_path=checkpoints_db_path,
        compose_builders=lambda composition: build_attestation_demo_agent_builders(
            tool_profile=composition.tool_profile,
            lab_harness=lab_harness_context_from_build_context(
                composition.factory_context,
                policy_bundle=composition.policy_bundle,
                tool_wiring_context=composition.tool_wiring_context,
                tool_registry=composition.tool_registry,
                meaningful_side_effect_authorization=composition.meaningful_side_effect_authorization,
            ),
            boundary_event_buffer=composition.boundary_event_buffer or resolved_buffer,
        ),
        document_store=resolved_document_store,
        boundary_event_buffer=resolved_buffer,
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
    hitl_service = DebugHitlResumeService(
        host_execution=host_execution,
        checkpoint_store=checkpoint_store,
    )
    app = create_debug_app(
        db_path=runtime.observability.trace_db_path,
        runtime_events_db_path=runtime.observability.runtime_events_db_path,
        checkpoints_db_path=checkpoints_db_path,
        registry=resolved_registry,
        hitl_service=hitl_service,
        host_execution=host_execution,
        checkpoint_store=checkpoint_store,
        trace_store=runtime.observability.trace_store,
        runtime_event_store=runtime.observability.runtime_event_store,
    )
    app.title = "Intergrax Attestation Demo (Partner PoC)"
    mount_attestation_demo_routes(
        app,
        host_execution=host_execution,
        registry=resolved_registry,
        boundary_event_buffer=runtime.boundary_event_buffer or resolved_buffer,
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
    apply_factory_lifespans(app, runtime, schedulers=None)
    attach_plugin_shutdown(app, platform.shutdown_callbacks)
    return app
