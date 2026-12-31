# © Artur Czarnecki. All rights reserved.

"""Assemble FastAPI Core + product routes for local_workspace_application."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, cast

from fastapi import Depends, FastAPI
from intergrax.applications._shared.application_decision_composition import (
    GoalCriterionVerificationRecipe,
)
from intergrax.applications._shared.goal_consumer_adapter import GoalConsumerAdapter
from intergrax.applications._shared.harness_host_auxiliary_wiring import (
    wire_harness_host_long_running_scheduler,
)
from intergrax.applications._shared.harness_host_composition import (
    bootstrap_harness_host_application_plugins,
    bootstrap_harness_host_platform,
)
from intergrax.applications._shared.host_tenant_refusal import register_host_tenant_refusal
from intergrax.applications._shared.identity_wiring import resolve_mcp_composition_harness_auth
from intergrax.applications._shared.interaction_wiring import (
    wire_interaction_intake_service,
)
from intergrax.applications._shared.notification_wiring import resolve_host_notification_adapter
from intergrax.applications._shared.plugin_bootstrap import (
    attach_plugin_shutdown,
)
from intergrax.applications._shared.product_observability_dashboard_wiring import (
    wire_harness_product_observability_dashboard,
)
from intergrax.applications._shared.registry_projection import MaterializedRegistryProjection
from intergrax.applications._shared.roster_agent_contract_authority import ContractAuthority
from intergrax.applications._shared.startup_resource_release import (
    releases_resources_on_startup_failure,
)
from intergrax.applications._shared.task_control_wiring import (
    build_reliability_task_enricher,
    wire_harness_task_control,
)
from intergrax.applications._shared.wiring_posture import wiring_fails_closed
from intergrax.applications._shared.workspace_cleanup_wiring import (
    apply_factory_lifespans,
    build_factory_lifespans,
)
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.contracts.execution_mode import ExecutionMode
from intergrax.fastapi_core.app_factory import create_app
from intergrax.fastapi_core.auth.api_key import ApiKeyConfig
from intergrax.fastapi_core.config import ApiConfig
from intergrax.integrations.contracts.document_store import DocumentStore
from intergrax.integrations.registry.bootstrap_conformance import assert_conditional_document_store
from intergrax.runtime.execution.authority.goal_binding import AcceptedGoalSource
from intergrax.runtime.interactions.router import create_interaction_intake_router
from intergrax.runtime.long_running.accepted_goal_store import DocumentAcceptedGoalStore
from intergrax.runtime.observability.operator_wiring import (
    ObservabilityExportOperatorConfig,
)
from starlette.middleware.cors import CORSMiddleware

from local_workspace_application.host.goal_submission import (
    LKW_GOAL_CONSUMER,
    LkwGoalSubmission,
)
from local_workspace_application.host.host_runtime_composition import (
    LocalWorkspaceHostRuntimeAuthorityError,
    LocalWorkspaceHostRuntimeComposition,
    build_local_workspace_harness_host_runtime,
    build_local_workspace_host_environment,
    resolve_local_workspace_host_tenant_binding,
)
from local_workspace_application.host.indexing_governance import LkwIndexingGovernanceConflictError
from local_workspace_application.host.lifecycle import (
    LocalWorkspaceHostLifecycle,
    apply_lkw_daemon_lifespan,
)
from local_workspace_application.host.lkw_task_enricher import (
    build_lkw_combined_task_enricher,
)
from local_workspace_application.host.observability_wiring import (
    build_local_workspace_observability_plugins,
)
from local_workspace_application.host.readiness import LocalWorkspaceReadinessProvider
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings
from local_workspace_application.host.source_scope_authority import LkwSourceScopeAuthority
from local_workspace_application.host.task_executor import LocalWorkspaceTaskExecutor
from local_workspace_application.manifest import LOCAL_WORKSPACE_APPLICATION_MANIFEST
from local_workspace_application.serving.background_task_proof_routes import (
    mount_local_workspace_background_task_proof_routes,
)
from local_workspace_application.serving.fastapi_router import (
    mount_local_workspace_routes,
)
from local_workspace_application.serving.functional_evidence_qualification_routes import (
    mount_functional_evidence_qualification_routes,
)
from local_workspace_application.serving.readiness_routes import (
    mount_local_workspace_readiness_routes,
)
from local_workspace_application.serving.sentry_proof_routes import (
    mount_local_workspace_sentry_proof_routes,
)
from local_workspace_application.serving.tenant_authority import (
    LkwTenantAuthority,
    bind_lkw_tenant_authority,
)
from local_workspace_application.serving.workspace_routes import (
    mount_managed_workspace_routes,
)
from local_workspace_application.workspaces.document_store_factory import (
    resolve_lkw_runtime_document_store,
)
from local_workspace_application.workspaces.models import WorkspaceStatus
from local_workspace_application.workspaces.repository import ManagedWorkspaceRepository
from local_workspace_application.workspaces.request_principal import build_request_principal_binding

_LOGGER = logging.getLogger(__name__)


def build_lkw_tenant_authority(
    env: ApplicationEnvironmentProfile,
    *,
    host_tenant_id: str | None,
    api_key_configured: bool,
) -> LkwTenantAuthority:
    """TEN-10: bind the host tenant on every fail-closed posture (PRODUCT or STRICT)."""
    fails_closed = wiring_fails_closed(env)
    if fails_closed and not (host_tenant_id and host_tenant_id.strip()):
        raise LocalWorkspaceHostRuntimeAuthorityError("local_workspace_host_tenant_binding_missing")
    return LkwTenantAuthority(
        host_bound_tenant_id=host_tenant_id if fails_closed else None,
        require_authenticated_principal=fails_closed and api_key_configured,
    )


@releases_resources_on_startup_failure
def create_local_workspace_backend_app(
    *,
    registry_projection: MaterializedRegistryProjection,
    settings: LocalWorkspaceBackendSettings | None = None,
    trace_db_path: Path | None = None,
    runtime_events_db_path: Path | None = None,
    observability_export: ObservabilityExportOperatorConfig | None = None,
    host_readiness: LocalWorkspaceReadinessProvider | None = None,
    hybrid_ask_service: Any | None = None,
    host_runtime: LocalWorkspaceHostRuntimeComposition | None = None,
    agent_contract_authority: ContractAuthority | None = None,
    accepted_goal_source: AcceptedGoalSource | None = None,
    goal_criterion_recipes: tuple[GoalCriterionVerificationRecipe, ...] = (),
) -> FastAPI:
    resolved_settings = cast(
        LocalWorkspaceBackendSettings,
        settings if settings is not None else LocalWorkspaceBackendSettings.from_env(),
    )
    resolved_settings.validate_for_runtime()
    if observability_export is None:
        observability_export = resolved_settings.build_observability_export_config()
    api_key_config = ApiKeyConfig(keys=resolved_settings.api_keys_map) if resolved_settings.api_keys_map else None
    host_lifecycle: LocalWorkspaceHostLifecycle | None = None
    if host_readiness is None:
        host_lifecycle = LocalWorkspaceHostLifecycle()
        resolved_readiness: LocalWorkspaceReadinessProvider = host_lifecycle
    else:
        resolved_readiness = host_readiness

    manifest = LOCAL_WORKSPACE_APPLICATION_MANIFEST
    env = build_local_workspace_host_environment(resolved_settings)
    host_notification_adapter = resolve_host_notification_adapter(
        env,
        integration_profile=env.integration_profile,
    )
    goal_document_store: DocumentStore | None = None
    accepted_goals: DocumentAcceptedGoalStore | None = None
    if resolved_settings.accepted_goals_enabled:
        if accepted_goal_source is not None:
            raise ValueError("local_workspace_accepted_goal_source_ambiguous")
        goal_document_store = resolve_lkw_runtime_document_store(resolved_settings)
        accepted_goals = DocumentAcceptedGoalStore(
            assert_conditional_document_store(goal_document_store),
            serving_tenant_id=resolve_local_workspace_host_tenant_binding(resolved_settings).tenant_id,
        )
        accepted_goal_source = accepted_goals
    harness_host_runtime = build_local_workspace_harness_host_runtime(
        own_indexing_governance=True,
        document_store=goal_document_store,
        settings=resolved_settings,
        registry_projection=registry_projection,
        manifest=manifest,
        environment=env,
        trace_db_path=trace_db_path,
        runtime_events_db_path=runtime_events_db_path,
        host_runtime=host_runtime,
        notification_adapter=host_notification_adapter,
        agent_contract_authority=agent_contract_authority,
        accepted_goal_source=accepted_goal_source,
        goal_criterion_recipes=goal_criterion_recipes,
    )
    lkw_document_store = harness_host_runtime.document_store
    host_tenant_id = harness_host_runtime.tenant_binding.tenant_id
    runtime = harness_host_runtime.runtime
    lkw_managed_workspace_repository = ManagedWorkspaceRepository(lkw_document_store)
    if harness_host_runtime.collaborative_work_repositories is not None:
        # Workspaces created before the indexing profile existed get it on the next host start.
        for known_workspace in lkw_managed_workspace_repository.list_workspaces(tenant_id=host_tenant_id):
            if known_workspace.status is WorkspaceStatus.DELETING:
                continue
            try:
                harness_host_runtime.provision_workspace_governance(host_tenant_id, known_workspace.workspace_id)
            except LkwIndexingGovernanceConflictError as conflict:
                # An operator changed a governance row of this one workspace. The row stays as it is
                # (never reactivated), indexing stays refused there, and the other workspaces go on.
                _LOGGER.warning(
                    "indexing governance of workspace left unchanged: tenant=%s workspace=%s %s",
                    host_tenant_id,
                    known_workspace.workspace_id,
                    conflict,
                )
    from intergrax.applications._shared.declarative_tool_wiring import (
        LazyDeclarativeCatalogToolInvokerOwner,
        build_declarative_invoker_for_application_host,
    )
    from intergrax.applications._shared.diagnostic_cursor_secret import resolve_problem_list_cursor_secret
    from intergrax.runtime.observability.functional_evidence_runtime_wiring import (
        functional_evidence_wiring_extra_key,
        wire_functional_evidence_runtime,
    )

    functional_evidence_wiring = wire_functional_evidence_runtime(
        cursor_secret=resolve_problem_list_cursor_secret(),
        document_store=assert_conditional_document_store(lkw_document_store),
    )
    runtime.env_wiring.tool_wiring.wiring_context.extras[functional_evidence_wiring_extra_key()] = (
        functional_evidence_wiring
    )
    platform = bootstrap_harness_host_platform(runtime)
    lkw_observability_plugins = build_local_workspace_observability_plugins(observability_export)
    if lkw_observability_plugins:
        lkw_plugin_bootstrap = bootstrap_harness_host_application_plugins(
            runtime,
            list(lkw_observability_plugins),
        )
        platform.shutdown_callbacks.extend(lkw_plugin_bootstrap.shutdown_callbacks)

    checkpoint_store = harness_host_runtime.task_checkpoint_store
    task_enricher = build_reliability_task_enricher(
        env,
        agent_checkpoint_store=runtime.agent_checkpoint_store,
        compensation_queue_store=runtime.compensation_queue_store,
        idempotency_store=runtime.reliability.idempotency_store,
    )
    side_effect_authorization = runtime.env_wiring.composition.meaningful_side_effect_authorization
    if env.execution_mode is ExecutionMode.STRICT and side_effect_authorization is None:
        raise LocalWorkspaceHostRuntimeAuthorityError("local_workspace_side_effect_authorization_missing")
    lkw_declarative_invoker_owner = LazyDeclarativeCatalogToolInvokerOwner(
        lambda: build_declarative_invoker_for_application_host(
            runtime.env_wiring.tool_wiring,
            env,
            manifest=manifest,
            agent_registry=runtime.registry,
            tenant_id=host_tenant_id,
            idempotency_store=runtime.reliability.idempotency_store,
            tool_life_execution_recovery=runtime.tool_life_execution_recovery,
            meaningful_side_effect_authorization=side_effect_authorization,
            policy_bundle=runtime.env_wiring.composition.policy_bundle,
        )
    )
    platform.shutdown_callbacks.append(lkw_declarative_invoker_owner.close)
    platform.shutdown_callbacks.append(harness_host_runtime.close)
    lkw_task_enricher = build_lkw_combined_task_enricher(
        env,
        default_capability=cast(str, manifest.default_capability),
        agent_checkpoint_store=runtime.agent_checkpoint_store,
        compensation_queue_store=runtime.compensation_queue_store,
        idempotency_store=runtime.reliability.idempotency_store,
        declarative_tool_invoker_factory=lkw_declarative_invoker_owner.get,
    )
    # EDER-N-0001: every LKW entry point executes through the binding authority's guard.
    lkw_source_scope_authority = LkwSourceScopeAuthority()
    lkw_host_execution = lkw_source_scope_authority.guard(runtime.execution)
    lkw_task_executor = LocalWorkspaceTaskExecutor(
        lkw_host_execution,
        task_enricher=lkw_task_enricher,
        readiness=resolved_readiness,
    )
    if host_lifecycle is not None:
        host_lifecycle.set_executor_available(True)
        host_lifecycle.register_component("runtime", enabled=True, required=True, healthy=True)
        host_lifecycle.register_component("http", enabled=True, required=True, healthy=True)
        host_lifecycle.register_component(
            "mcp",
            enabled=resolved_settings.include_mcp,
            required=False,
            healthy=True,
        )
        host_lifecycle.register_component(
            "interaction_intake",
            enabled=resolved_settings.include_interaction_routes,
            required=False,
            healthy=True,
            detail="disabled" if not resolved_settings.include_interaction_routes else "mounted",
        )
        host_lifecycle.register_component(
            "scheduler",
            enabled=resolved_settings.include_scheduler,
            required=False,
            healthy=True,
            detail="disabled" if not resolved_settings.include_scheduler else "configured",
        )
    scheduler_wiring = wire_harness_host_long_running_scheduler(
        runtime,
        checkpoint_store=checkpoint_store,
        host_execution=lkw_host_execution,
        task_enricher=lkw_task_enricher,
        notification_adapter=host_notification_adapter,
        poll_interval_seconds=resolved_settings.scheduler_poll_seconds,
        enabled=resolved_settings.include_scheduler,
    )

    tenant_authority = build_lkw_tenant_authority(
        env,
        host_tenant_id=host_tenant_id,
        api_key_configured=api_key_config is not None,
    )

    api_cfg = ApiConfig(
        environment=resolved_settings.environment,
        api_prefix="/v1",
        cors_allow_origins=resolved_settings.cors_allow_origins,
        allowed_hosts=resolved_settings.allowed_hosts,
        api_key_config=api_key_config,
    )
    app = create_app(api_cfg)
    register_host_tenant_refusal(app)
    bind_lkw_tenant_authority(app, tenant_authority)
    app.router.dependencies.append(
        Depends(
            build_request_principal_binding(
                auth_configured=api_cfg.api_key_config is not None or api_cfg.auth_provider is not None,
                local_principal_id=resolved_settings.local_principal_id,
            )
        )
    )

    if resolved_settings.openapi_enabled_override is True:
        app.docs_url = "/docs"
        app.redoc_url = "/redoc"
        app.openapi_url = "/openapi.json"
    elif resolved_settings.openapi_enabled_override is False:
        app.docs_url = None
        app.redoc_url = None
        app.openapi_url = None

    if resolved_settings.cors_allow_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=sorted(resolved_settings.cors_allow_origins),
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    mount_local_workspace_routes(
        app,
        task_executor=lkw_task_executor,
        registry=runtime.registry,
        runtime_event_persistence=runtime.observability.runtime_event_store,
        prefix=resolved_settings.route_prefix,
        default_agent_id=resolved_settings.default_agent_id,
        host_bound_tenant_id=tenant_authority.host_bound_tenant_id,
        require_authenticated_principal=tenant_authority.require_authenticated_principal,
    )

    wire_harness_product_observability_dashboard(app, runtime=runtime)

    setattr(app.state, functional_evidence_wiring_extra_key(), functional_evidence_wiring)
    mount_functional_evidence_qualification_routes(app, prefix=resolved_settings.route_prefix)
    mount_managed_workspace_routes(
        app,
        task_executor=lkw_task_executor,
        settings=resolved_settings,
        prefix=resolved_settings.route_prefix,
        vectorstore_manager=runtime.env_wiring.tool_wiring.wiring_context.vectorstore_manager,
        tenant_vectorstore_cache=(
            runtime.env_wiring.tool_wiring.wiring_context.extras.get("tenant_vectorstore_managers")
            if isinstance(
                runtime.env_wiring.tool_wiring.wiring_context.extras.get("tenant_vectorstore_managers"),
                dict,
            )
            else None
        ),
        integration_profile=runtime.env_wiring.tool_wiring.wiring_context.integration_profile,
        object_storage=runtime.env_wiring.tool_wiring.wiring_context.object_storage,
        tenant_connection_secrets_store=(runtime.env_wiring.tool_wiring.wiring_context.secrets_store),
        ask_service_v2=hybrid_ask_service,
        repository=lkw_managed_workspace_repository,
        host_lifecycle=host_lifecycle,
        source_scope_authority=lkw_source_scope_authority,
        on_workspace_created=(
            harness_host_runtime.provision_workspace_governance
            if harness_host_runtime.collaborative_work_repositories is not None
            else None
        ),
    )
    repository = app.state.lkw_managed_workspace_repository
    try:
        repository.document_store.query("lkw:startup_probe", limit=1)
    except Exception:
        raise RuntimeError("lkw_durable_store_unavailable") from None
    if host_lifecycle is not None:
        connected_source_readiness = getattr(
            app.state,
            "lkw_connected_source_readiness",
            None,
        )
        live_state = getattr(getattr(connected_source_readiness, "state", None), "value", "")
        live_enabled = bool(live_state and live_state != "disabled")
        live_healthy = not live_enabled or live_state == "ready"
        live_detail = "disabled" if not live_enabled else ("ready" if live_healthy else f"unavailable:{live_state}")
        host_lifecycle.register_component(
            "durable_store",
            enabled=True,
            required=True,
            healthy=True,
            detail="ready",
        )
        host_lifecycle.register_component(
            "indexed",
            enabled=resolved_settings.enable_rag,
            required=resolved_settings.enable_rag,
            healthy=True,
            detail="enabled" if resolved_settings.enable_rag else "disabled",
        )
        host_lifecycle.register_component(
            "live",
            enabled=live_enabled,
            required=False,
            healthy=live_healthy,
            detail=live_detail,
        )
        host_lifecycle.register_component(
            "nl_administration",
            enabled=app.state.lkw_knowledge_administration_service is not None,
            required=False,
            healthy=True,
            detail=(
                "enabled"
                if app.state.lkw_knowledge_administration_service is not None
                else "disabled:confirmation_secret_missing"
            ),
        )
        host_lifecycle.register_component(
            "sync_runtime",
            enabled=True,
            required=True,
            healthy=False,
            detail="starting",
        )
    mount_local_workspace_readiness_routes(
        app,
        resolved_readiness,
        prefix=resolved_settings.route_prefix,
    )
    mount_local_workspace_sentry_proof_routes(
        app,
        settings=resolved_settings,
        observability_export=observability_export,
        prefix=resolved_settings.route_prefix,
    )
    mount_local_workspace_background_task_proof_routes(
        app,
        settings=resolved_settings,
        wiring_context=runtime.env_wiring.tool_wiring.wiring_context,
        prefix=resolved_settings.route_prefix,
    )

    harness_auth = resolve_mcp_composition_harness_auth(
        env.identity_profile,
        integration_profile=env.integration_profile,
    )
    if harness_auth is not None:
        harness_auth = tenant_authority.bind_harness_auth(harness_auth)

    if resolved_settings.include_task_control:
        if harness_auth is not None and tenant_authority.host_bound_tenant_id is not None:
            app.state.harness_auth = harness_auth
        wire_harness_task_control(
            app,
            enabled=True,
            host_execution=lkw_host_execution,
            env=env,
            checkpoint_store=checkpoint_store,
            task_route_prefix=resolved_settings.task_control_route_prefix,
            task_enricher=task_enricher,
            runtime=runtime,
        )

    if resolved_settings.include_interaction_routes:
        interaction_service = wire_interaction_intake_service(
            env=env,
            interaction_surface=resolved_settings.interaction_surface,
            task_executor=lkw_task_executor,
        )
        app.include_router(
            create_interaction_intake_router(
                interaction_service,
                execute_default=resolved_settings.interaction_execute_default,
            ),
            prefix=resolved_settings.interaction_route_prefix,
        )

    app.title = (
        "Intergrax Local Workspace API"
        if resolved_settings.environment.value == "prod"
        else "Intergrax Local Workspace API (dev)"
    )

    scheduler = scheduler_wiring.scheduler if scheduler_wiring is not None else None
    if resolved_settings.include_mcp:
        from intergrax.applications._shared.mcp_import_guard import load_mcp_coupling

        load_mcp_coupling()
        from intergrax.applications._shared.fastapi_mcp import couple_harness_host_fastapi_with_mcp

        from local_workspace_application.mcp.server import (
            build_local_workspace_mcp_server,
        )

        mcp = build_local_workspace_mcp_server(
            host_execution=lkw_host_execution,
            registry=runtime.registry,
            route_prefix=resolved_settings.route_prefix,
            tool_registry=runtime.env_wiring.tool_wiring.registry,
            fails_closed=wiring_fails_closed(env),
            harness_auth=harness_auth,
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
            mount_path=resolved_settings.mcp_mount_path,
            extra_lifespans=extra_lifespans,
        )
    else:
        apply_factory_lifespans(app, runtime, schedulers=[scheduler] if scheduler else None)

    if host_lifecycle is not None:
        apply_lkw_daemon_lifespan(app, host_lifecycle)
        app.state.lkw_host_lifecycle = host_lifecycle
        from local_workspace_application.slack_companion.companion import (
            wire_slack_companion,
        )

        wire_slack_companion(
            app,
            settings=resolved_settings,
            host_lifecycle=host_lifecycle,
            integration_factory=(
                (lambda: app.state.lkw_legacy_local_integration)
                if getattr(app.state, "lkw_legacy_local_integration", None) is not None
                else None
            ),
        )
    app.state.lkw_host_readiness = resolved_readiness
    app.state.lkw_task_executor = lkw_task_executor
    attach_plugin_shutdown(app, platform.shutdown_callbacks)
    # Shared goal consumer boundary (IIS-W8-07), through the one LKW execution boundary. Without a
    # composed accepted-goal source, root admission refuses a goal request with a typed reason.
    app.state.submit_goal = LkwGoalSubmission(
        GoalConsumerAdapter(
            consumer=LKW_GOAL_CONSUMER,
            execution=lkw_task_executor,
            recorder=accepted_goals,
        ),
    ).submit
    return app
