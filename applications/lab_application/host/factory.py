# © Artur Czarnecki. All rights reserved.

"""Assemble lab execution routes + debug inspection API (Phase L.3)."""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import Depends, FastAPI
from intergrax.applications._shared.acp_checkpoint_task_enricher import make_acp_checkpoint_task_enricher
from intergrax.applications._shared.harness_host_auxiliary_wiring import (
    wire_harness_host_long_running_scheduler,
    wire_harness_host_task_control,
)
from intergrax.applications._shared.harness_host_composition import (
    bootstrap_harness_host_platform,
    resolve_harness_host_event_bus,
)
from intergrax.applications._shared.harness_host_runtime import build_harness_host_runtime
from intergrax.applications._shared.identity_wiring import bind_fail_closed_harness_identity, wire_application_identity
from intergrax.applications._shared.interaction_wiring import intake_tenant_authority
from intergrax.applications._shared.lab_environment_profile import build_lab_environment_profile
from intergrax.applications._shared.lab_harness_context import lab_harness_context_from_build_context
from intergrax.applications._shared.mvp_evolution_routes import create_mvp_evolution_router
from intergrax.applications._shared.plugin_bootstrap import attach_plugin_shutdown
from intergrax.applications._shared.reliability_wiring import apply_reliability_task_defaults
from intergrax.applications._shared.replay_routes import create_replay_router
from intergrax.applications._shared.scaling_wiring import wire_application_scaling
from intergrax.applications._shared.startup_resource_release import releases_resources_on_startup_failure
from intergrax.applications._shared.task_defaults import make_lab_harness_task_enricher
from intergrax.applications._shared.workspace_cleanup_wiring import (
    apply_factory_lifespans,
    build_factory_lifespans,
)
from intergrax.debug.app import create_debug_app
from intergrax.debug.hitl_service import DebugHitlResumeService
from intergrax.http_auth.harness_auth import (
    require_harness_auth,
    resolve_harness_api_key,
)
from intergrax.integrations.contracts.base import LabSelectorOptIn
from intergrax.llm_adapters.tracking.exposition import register_llm_metrics_routes
from intergrax.runtime.adaptive.proposal_store import SQLiteProposalStore
from intergrax.runtime.adaptive.signal_store import SQLiteSignalStore
from intergrax.runtime.interactions.intake_service import InteractionIntakeService
from intergrax.runtime.interactions.router import create_interaction_intake_router
from intergrax.runtime.interactions.task_executor import HostTaskExecutionExecutor
from intergrax.runtime.interactions.verification.factory import InboundVerifierMode, create_inbound_verifier

from lab_application.host.agent_builders import build_lab_agent_builders
from lab_application.host.run_tenant_gate import LabHostTenantExecutionPort, register_lab_host_tenant_refusal
from lab_application.host.settings import LabApplicationSettings
from lab_application.host.tool_wiring import wire_lab_tools
from lab_application.host.wiring import LabIntegrationWiring, bootstrap_lab_integration_wiring
from lab_application.manifest import build_lab_manifest
from lab_application.serving.fastapi_router import mount_lab_routes

_LOGGER = logging.getLogger(__name__)
_LAB_APPLICATION_INBOUND_VERIFIER_OPT_IN = LabSelectorOptIn(
    selector=InboundVerifierMode.NONE.value,
    reason="laboratory application host inbound verifier",
)


def _lab_adaptive_store_paths(integrations: LabIntegrationWiring) -> tuple[Path, Path]:
    """Lab-scoped adaptive SQLite paths — not repo-root default_proposal/signal paths."""
    anchor = integrations.trace_db_path or integrations.checkpoints_db_path
    base = (anchor.parent if anchor is not None else Path("build/lab")) / "adaptive"
    return base / "signals.db", base / "proposals.db"


@releases_resources_on_startup_failure
def create_lab_application(
    *,
    settings: LabApplicationSettings | None = None,
    db_path: Path | None = None,
    experiments_db_path: Path | None = None,
    runtime_events_db_path: Path | None = None,
    checkpoints_db_path: Path | None = None,
) -> FastAPI:
    """
    Universal Tier-3 lab environment.

    Integrations use ``IntegrationProfile.lab_harness_preset()`` (Phase T-Ops.1):
    sqlite, log, lab_json, OTEL (disable via ``LAB_OTEL_ENABLED=false``).

    Combines:

    - ``POST /v1/lab/run`` — execute arbitrary registered agents via canonical host execution
    - ``GET /v1/lab/agents`` — list active agents and capabilities
    - ``POST /v1/interactions/intake`` — production Slack / Teams / lab inbound webhooks (B.12)
    - Long-running scheduler — HITL timeout / delayed resume (B.05)
    - ``/debug/*`` — trace, events, checkpoints, progress, experiments, HITL intake
    """
    settings = settings or LabApplicationSettings.from_env()
    if settings.requires_harness_api_key and resolve_harness_api_key() is None:
        raise ValueError(
            "INTERGRAX_HARNESS_API_KEY is required when INTERGRAX_ENV is stage/prod "
            "or LAB_STRICT_HARNESS=true (Phase W-OPS.7)."
        )
    integrations = bootstrap_lab_integration_wiring(
        settings=settings,
        db_path=db_path,
        experiments_db_path=experiments_db_path,
        runtime_events_db_path=runtime_events_db_path,
        checkpoints_db_path=checkpoints_db_path,
        harness=settings.harness,
        otel_enabled=settings.otel_enabled,
    )
    manifest = build_lab_manifest(settings)
    lab_env = manifest.environment or build_lab_environment_profile(settings)
    if manifest.environment is None:
        manifest = manifest.model_copy(update={"environment": lab_env})
    # The tenant binds the sandbox session and the run gate only: a host tenant would also bind memory
    # and RAG composition, which needs an LLM adapter the lab does not require.
    sandbox_tenant = (settings.sandbox_tenant_id or "").strip()
    runtime = build_harness_host_runtime(
        manifest,
        lab_env,
        settings=settings,
        sandbox_session_tenant_id=sandbox_tenant or None,
        trace_db_path=integrations.trace_db_path,
        runtime_events_db_path=integrations.runtime_events_db_path,
        checkpoints_db_path=integrations.checkpoints_db_path,
        compose_builders=lambda composition: build_lab_agent_builders(
            tool_profile=composition.tool_profile,
            lab_harness=lab_harness_context_from_build_context(
                composition.factory_context,
                policy_bundle=composition.policy_bundle,
                tool_wiring_context=composition.tool_wiring_context,
                tool_registry=composition.tool_registry,
                meaningful_side_effect_authorization=composition.meaningful_side_effect_authorization,
            ),
        ),
        checkpoint_store=integrations.checkpoint_store,
        agent_checkpoint_store=integrations.agent_checkpoint_store,
        notification_adapter=integrations.notification_adapter,
        human_decision_store=integrations.sqlite_bundle.human_decision_store,
    )
    host_execution = (
        LabHostTenantExecutionPort(runtime.execution, tenant_id=sandbox_tenant) if sandbox_tenant else runtime.execution
    )
    resolved_registry = runtime.registry
    plugin_bootstrap = bootstrap_harness_host_platform(runtime)
    lab_notify_enricher = make_lab_harness_task_enricher(
        default_notify_channel=integrations.default_long_running_notify_channel,
        harness=settings.harness,
    )

    acp_checkpoint_enricher = make_acp_checkpoint_task_enricher(integrations.agent_checkpoint_store)

    def task_enricher(task):
        task = apply_reliability_task_defaults(task, lab_env)
        if acp_checkpoint_enricher is not None:
            task = acp_checkpoint_enricher(task)
        if lab_notify_enricher is not None:
            task = lab_notify_enricher(task)
        return task

    scheduler_wiring = wire_harness_host_long_running_scheduler(
        runtime,
        checkpoint_store=integrations.checkpoint_store,
        host_execution=host_execution,
        task_enricher=task_enricher,
        notification_adapter=integrations.notification_adapter,
        poll_interval_seconds=settings.scheduler_poll_seconds,
        enabled=settings.include_scheduler,
        host_tenant_id=sandbox_tenant or None,
    )
    interaction_service = InteractionIntakeService(
        task_executor=HostTaskExecutionExecutor(host_execution, task_enricher=task_enricher),
        adapter=integrations.interaction_adapter,
        verifier=create_inbound_verifier(lab_opt_in=_LAB_APPLICATION_INBOUND_VERIFIER_OPT_IN),
        task_enricher=task_enricher,
        tenant_authority=intake_tenant_authority(lab_env),
    )
    hitl_service = DebugHitlResumeService(
        host_execution=host_execution,
        checkpoint_store=integrations.checkpoint_store,
    )

    adaptive_signal_path, adaptive_proposal_path = _lab_adaptive_store_paths(integrations)

    app = create_debug_app(
        db_path=integrations.trace_db_path,
        experiments_db_path=integrations.experiments_db_path,
        runtime_events_db_path=integrations.runtime_events_db_path,
        checkpoints_db_path=integrations.checkpoints_db_path,
        registry=resolved_registry,
        interaction_service=interaction_service,
        hitl_service=hitl_service,
        checkpoint_store=integrations.checkpoint_store,
        trace_store=integrations.trace_store,
        runtime_event_store=integrations.runtime_event_store,
        delivery_ledger=integrations.delivery_ledger,
        adaptive_signal_store=SQLiteSignalStore(db_path=adaptive_signal_path),
        adaptive_proposal_store=SQLiteProposalStore(db_path=adaptive_proposal_path),
        include_adaptive_debug_routes=lab_env.adaptive_profile.debug_readonly_routes,
        include_integration_health_routes=settings.harness,
    )
    app.title = "Intergrax Lab Application"
    app.description = (
        "Agent OS experimentation environment — run agents, inspect traces, "
        "checkpoints, runtime events, and experiments (Phase L.3)."
    )
    mount_lab_routes(
        app,
        host_execution=host_execution,
        registry=runtime.registry,
        prefix=settings.route_prefix,
        task_enricher=task_enricher,
        require_authenticated_principal=bind_fail_closed_harness_identity(app, lab_env),
    )
    wire_harness_host_task_control(
        app,
        enabled=True,
        host_execution=host_execution,
        env=lab_env,
        checkpoint_store=integrations.checkpoint_store,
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
            dependencies=[Depends(require_harness_auth)],
        )
    scheduler = scheduler_wiring.scheduler if scheduler_wiring is not None else None
    scaling_wiring = wire_application_scaling(
        lab_env,
        event_bus=resolve_harness_host_event_bus(runtime),
    )
    factory_schedulers = [s for s in (scheduler, scaling_wiring.scheduler) if s is not None]
    # Before MCP coupling: it mounts this app, and the handler has to sit on the app that owns the routes.
    if sandbox_tenant:
        register_lab_host_tenant_refusal(app)
    _LOGGER.info("lab tenant gate: %s", "on" if sandbox_tenant else "off")
    if settings.include_mcp:
        from intergrax.applications._shared.mcp_import_guard import load_mcp_coupling

        load_mcp_coupling()
        from intergrax.applications._shared.fastapi_mcp import couple_harness_host_fastapi_with_mcp

        from lab_application.mcp.server import build_lab_mcp_server

        tool_wiring = wire_lab_tools(
            integration_profile=integrations.profile,
            harness=settings.harness,
            tenant_id=settings.sandbox_tenant_id,
        )
        from intergrax.applications._shared.identity_wiring import (
            resolve_mcp_composition_harness_auth,
        )
        from intergrax.applications._shared.wiring_posture import wiring_fails_closed

        mcp = build_lab_mcp_server(
            host_execution=host_execution,
            registry=runtime.registry,
            route_prefix=settings.route_prefix,
            tool_registry=tool_wiring.registry,
            fails_closed=wiring_fails_closed(lab_env),
            harness_auth=resolve_mcp_composition_harness_auth(
                lab_env.identity_profile,
                integration_profile=integrations.profile,
            ),
        )
        extra_lifespans = build_factory_lifespans(runtime, schedulers=factory_schedulers)
        app = couple_harness_host_fastapi_with_mcp(
            app,
            mcp,
            runtime=runtime,
            env=lab_env,
            mount_path=settings.mcp_mount_path,
            extra_lifespans=extra_lifespans,
        )
    else:
        apply_factory_lifespans(app, runtime, schedulers=factory_schedulers)
    attach_plugin_shutdown(app, plugin_bootstrap.shutdown_callbacks)
    register_llm_metrics_routes(app)
    wire_application_identity(
        app,
        lab_env.identity_profile,
        integration_profile=integrations.profile,
    )
    if settings.harness:
        app.include_router(
            create_mvp_evolution_router(enabled=True),
            prefix="/v1",
            dependencies=[Depends(require_harness_auth)],
        )
        app.include_router(
            create_replay_router(enabled=True),
            prefix="/v1",
            dependencies=[Depends(require_harness_auth)],
        )
    return app
