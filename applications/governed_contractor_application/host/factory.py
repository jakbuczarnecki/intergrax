# © Artur Czarnecki. All rights reserved.

"""Assemble FastAPI Core + product routes for governed_contractor_application."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from intergrax.applications._shared.application_decision_composition import (
    GoalCriterionVerificationRecipe,
)
from intergrax.applications._shared.colocated_serving_unit_task_execution import (
    ColocatedServingUnitAdmissionTaskExecutionPort,
)
from intergrax.applications._shared.goal_consumer_adapter import GoalConsumer, GoalConsumerAdapter
from intergrax.applications._shared.governed_contractor_orchestration_topology_production import (
    build_governed_contractor_production_orchestration_topology_submission_port,
)
from intergrax.applications._shared.harness_host_auxiliary_wiring import (
    HostTaskExecutionExecutor,
    wire_harness_host_long_running_scheduler,
)
from intergrax.applications._shared.harness_host_composition import (
    bootstrap_harness_host_application_plugins,
    bootstrap_harness_host_platform,
)
from intergrax.applications._shared.harness_host_orchestration_topology_wiring import (
    HarnessHostOrchestrationTopologyReliabilityCompositionError,
)
from intergrax.applications._shared.harness_host_runtime import build_harness_host_runtime
from intergrax.applications._shared.integration_wiring import bootstrap_application_integration_catalog
from intergrax.applications._shared.interaction_wiring import wire_interaction_intake_service
from intergrax.applications._shared.notification_wiring import resolve_host_notification_adapter
from intergrax.applications._shared.package_wiring import (
    resolve_strict_package_contract_authority_for_serving_handoff,
)
from intergrax.applications._shared.plugin_bootstrap import (
    attach_plugin_shutdown,
)
from intergrax.applications._shared.product_observability_dashboard_wiring import (
    wire_harness_product_observability_dashboard,
)
from intergrax.applications._shared.production_control_plane_governance_wiring import (
    ProductionControlPlaneGovernance,
)
from intergrax.applications._shared.production_platform_persistence import (
    HarnessHostProfilePersistenceKwargs,
    resolve_harness_host_profile_persistence_kwargs_from_composition,
    resolve_reference_production_strict_host_environment,
)
from intergrax.applications._shared.production_process_composition import (
    ProductionProcessComposition,
)
from intergrax.applications._shared.recovery_contract_wiring import HostRecoverySettings
from intergrax.applications._shared.registry_projection import MaterializedRegistryProjection
from intergrax.applications._shared.run_route_identity import fail_closed_identity_source
from intergrax.applications._shared.serving_runtime_handoff import (
    validate_serving_runtime_handoff_against_projection_evidence,
)
from intergrax.applications._shared.startup_resource_release import releases_resources_on_startup_failure
from intergrax.applications._shared.strict_production_serving_execution_tenant_authority import (
    StrictProductionServingExecutionTenantBinding,
    resolve_strict_production_serving_execution_tenant_binding,
)
from intergrax.applications._shared.strict_production_serving_http_ingress import (
    validate_strict_production_serving_http_ingress_composition,
)
from intergrax.applications._shared.strict_production_serving_tenant_authority_task_execution import (
    StrictProductionServingTenantAuthorityTaskExecutionPort,
)
from intergrax.applications._shared.strict_serving_goal_submission import StrictServingGoalSubmission
from intergrax.applications._shared.task_control_wiring import (
    build_reliability_task_enricher,
    wire_harness_task_control,
)
from intergrax.applications._shared.unwired_queue_worker_refusal import refuse_unwired_queue_worker
from intergrax.applications._shared.workspace_cleanup_wiring import (
    apply_factory_lifespans,
    build_factory_lifespans,
)
from intergrax.contracts.execution_continuation_state_store import (
    ExecutionContinuationStateStore,
)
from intergrax.debug.store import open_default_task_checkpoint_persistence
from intergrax.distributed.contracts.kv_store import DistributedKVStore
from intergrax.fastapi_core.app_factory import create_app
from intergrax.fastapi_core.auth.api_key import ApiKeyConfig
from intergrax.fastapi_core.config import ApiConfig
from intergrax.integrations.contracts.document_store import DocumentStore
from intergrax.integrations.registry.bootstrap_conformance import assert_conditional_document_store
from intergrax.runtime.execution.continuation.durability_policy import (
    validate_execution_continuation_for_composition,
)
from intergrax.runtime.governance.service import GovernanceService
from intergrax.runtime.interactions.router import create_interaction_intake_router
from intergrax.runtime.long_running.accepted_goal_store import DocumentAcceptedGoalStore
from intergrax.runtime.observability.operator_wiring import (
    ObservabilityExportOperatorConfig,
    build_observability_export_runtime_plugin,
)
from intergrax.runtime.persistence.sqlite_composition import create_sqlite_human_decision_store
from starlette.middleware.cors import CORSMiddleware

from governed_contractor_application.host.collaborative_work_integration_profile import (
    resolve_governed_contractor_collaborative_work_integration_profile,
)
from governed_contractor_application.host.environment_profile import build_governed_contractor_environment_profile
from governed_contractor_application.host.governed_contractor_host_runtime_composition import (
    GovernedContractorHostRuntimeComposition,
)
from governed_contractor_application.host.governed_external_work_host_stores import (
    GovernedExternalWorkHostStoreBundle,
)
from governed_contractor_application.host.orchestration_decision_requirement_policy import (
    default_governed_contractor_harness_orchestration_decision_requirement_policy,
)
from governed_contractor_application.host.production_external_work_composition import (
    resolve_production_runtime_policy_bundle_evaluator,
)
from governed_contractor_application.host.resolve_strict_external_work_provider_capabilities import (
    StrictExternalWorkProviderResolutionError,
    resolve_strict_external_work_provider_capabilities,
)
from governed_contractor_application.host.settings import GovernedContractorBackendSettings
from governed_contractor_application.host.strict_external_work_host_wiring import (
    attach_sanctioned_external_work_to_host_runtime,
    build_strict_external_work_host_session_resources,
)
from governed_contractor_application.host.strict_post_run_governance_composition import (
    compose_strict_post_run_governance_from_settings,
)
from governed_contractor_application.host.strict_sanctioned_external_work_registry_projection import (
    reproject_registry_with_strict_sanctioned_external_work,
)
from governed_contractor_application.host.strict_sanctioned_follow_on_http_execution_admission import (
    StrictSanctionedExternalWorkFollowOnExecutionAdmissionPort,
)
from governed_contractor_application.manifest import build_governed_contractor_manifest
from governed_contractor_application.serving.fastapi_router import mount_governed_contractor_routes


def _host_run_tenant(
    binding: StrictProductionServingExecutionTenantBinding | None,
    settings: GovernedContractorBackendSettings,
) -> str | None:
    """The one tenant this host serves: the strict serving binding, else the tenant of its API keys.

    ``None`` when neither names one. A strict host then runs only tasks of its composed host tenant; the
    unauthenticated non-strict local mode stays ungated, because there the request body names the tenant.
    """
    if binding is not None:
        return binding.authoritative_execution_tenant_id
    key_tenants = {identity.tenant_id for identity in (settings.api_keys_map or {}).values()}
    if len(key_tenants) > 1:
        raise HarnessHostOrchestrationTopologyReliabilityCompositionError(
            "governed contractor host serves one tenant; its API keys name several",
        )
    return key_tenants.pop() if key_tenants else None


@releases_resources_on_startup_failure
def create_governed_contractor_backend_app(
    *,
    registry_projection: MaterializedRegistryProjection,
    process_composition: ProductionProcessComposition | None = None,
    production_governance: ProductionControlPlaneGovernance | None = None,
    settings: GovernedContractorBackendSettings | None = None,
    host_runtime: GovernedContractorHostRuntimeComposition | None = None,
    trace_db_path: Path | None = None,
    runtime_events_db_path: Path | None = None,
    checkpoints_db_path: Path | None = None,
    document_store: DocumentStore | None = None,
    key_value_cache: DistributedKVStore | None = None,
    execution_continuation_state_store: ExecutionContinuationStateStore | None = None,
    observability_export: ObservabilityExportOperatorConfig | None = None,
    goal_criterion_recipes: tuple[GoalCriterionVerificationRecipe, ...] = (),
    recovery_settings: HostRecoverySettings | None = None,
) -> FastAPI:
    settings = settings or GovernedContractorBackendSettings.from_env()
    bootstrap_application_integration_catalog(
        integration_preset="full",
        discover_entry_points=False,
    )
    if (
        registry_projection is not None
        and process_composition is not None
        and process_composition.serving_runtime_handoff is not None
    ):
        validate_serving_runtime_handoff_against_projection_evidence(
            process_composition.serving_runtime_handoff,
            runtime_revision_id=registry_projection.evidence.runtime_revision_id,
            materialization_artifact_digest=registry_projection.evidence.materialization_artifact_digest,
        )
    resolved_host_runtime = host_runtime or GovernedContractorHostRuntimeComposition()
    external_work_session_resources = None
    api_key_config = ApiKeyConfig(keys=settings.api_keys_map) if settings.api_keys_map else None

    manifest = build_governed_contractor_manifest()
    env = manifest.environment or build_governed_contractor_environment_profile(settings)
    production_mode = env.execution_mode.value == "strict"
    refuse_unwired_queue_worker(
        host="Governed Contractor",
        setting_env="GOVERNED_CONTRACTOR_INCLUDE_QUEUE_WORKER",
        include_queue_worker=settings.include_queue_worker,
        production_mode=production_mode,
    )
    manifest_for_runtime = manifest
    profile_persistence_kwargs = HarnessHostProfilePersistenceKwargs()
    resolved_tenant_id = manifest.app_id
    strict_topology_reliability = production_mode and process_composition is not None
    provider_invocation_store = (
        process_composition.provider_invocation_store if process_composition is not None else None
    )
    resolved_execution_continuation_state_store = execution_continuation_state_store
    if process_composition is not None:
        composition_continuation_store = process_composition.execution_continuation_state_store
        if composition_continuation_store is not None:
            if (
                execution_continuation_state_store is not None
                and execution_continuation_state_store is not composition_continuation_store
            ):
                raise HarnessHostOrchestrationTopologyReliabilityCompositionError(
                    "strict governed contractor production host rejects conflicting "
                    "execution_continuation_state_store injection; bind via "
                    "ProductionProcessComposition.execution_continuation_state_store",
                )
            resolved_execution_continuation_state_store = composition_continuation_store
    if strict_topology_reliability and provider_invocation_store is None:
        raise HarnessHostOrchestrationTopologyReliabilityCompositionError(
            "strict governed contractor production host requires "
            "ProductionProcessComposition.provider_invocation_store",
        )
    if process_composition is not None:
        if production_mode:
            env = resolve_reference_production_strict_host_environment(env)
        manifest_for_runtime = manifest.model_copy(update={"environment": env})
        profile_persistence_kwargs = resolve_harness_host_profile_persistence_kwargs_from_composition(
            production_mode=production_mode,
            composition=process_composition,
        )
    elif document_store is not None:
        profile_persistence_kwargs = HarnessHostProfilePersistenceKwargs(
            document_store=document_store,
            key_value_cache=key_value_cache,
        )
        if production_mode and key_value_cache is not None:
            env = resolve_reference_production_strict_host_environment(env)
            manifest_for_runtime = manifest.model_copy(update={"environment": env})
    collaborative_work_integration_profile = None
    if document_store is not None:
        collaborative_work_integration_profile = resolve_governed_contractor_collaborative_work_integration_profile(
            manifest_for_runtime,
            trace_db_path=trace_db_path,
        )
    if production_mode:
        validate_execution_continuation_for_composition(
            production_mode=True,
            state_store=resolved_execution_continuation_state_store,
            continuation_explicitly_wired=False,
            continuation_disabled=False,
        )
    strict_serving_tenant_binding = None
    if production_mode and process_composition is not None and process_composition.serving_runtime_handoff is not None:
        if production_governance is None:
            raise HarnessHostOrchestrationTopologyReliabilityCompositionError(
                "strict governed contractor production host with serving_runtime_handoff "
                "requires ProductionControlPlaneGovernance",
            )
        strict_serving_tenant_binding = resolve_strict_production_serving_execution_tenant_binding(
            handoff=process_composition.serving_runtime_handoff,
            governance=production_governance,
        )
        validate_strict_production_serving_http_ingress_composition(
            binding=strict_serving_tenant_binding,
            api_keys_map=dict(settings.api_keys_map) if settings.api_keys_map else None,
            include_task_control=settings.include_task_control,
            include_interaction_routes=settings.include_interaction_routes,
            include_mcp=settings.include_mcp,
            identity_source=settings.identity_source,
        )
    accepted_goals = None
    if settings.accepted_goals_enabled:
        # The goal owner serves one tenant, and only the resolved binding names it.
        if strict_serving_tenant_binding is None:
            raise ValueError("governed_contractor_accepted_goals_require_strict_serving_tenant_binding")
        if profile_persistence_kwargs.document_store is None:
            raise ValueError("governed_contractor_accepted_goals_require_document_store")
        accepted_goals = DocumentAcceptedGoalStore(
            assert_conditional_document_store(profile_persistence_kwargs.document_store),
            serving_tenant_id=strict_serving_tenant_binding.authoritative_execution_tenant_id,
        )
    package_contract_authority = None
    post_run_governance = None
    post_run_trace_store = None
    if (
        strict_topology_reliability
        and resolved_host_runtime.external_work_integration is not None
        and provider_invocation_store is not None
        and settings.runtime_policy_bundle is not None
        and resolved_host_runtime.collaborative_work_repositories is not None
        and resolved_host_runtime.active_execution_task_scope is not None
    ):
        execution_tenant_for_external_work = resolved_tenant_id
        if strict_serving_tenant_binding is not None:
            execution_tenant_for_external_work = strict_serving_tenant_binding.authoritative_execution_tenant_id
        if strict_serving_tenant_binding is None:
            raise HarnessHostOrchestrationTopologyReliabilityCompositionError(
                "strict governed contractor external work requires "
                "strict_serving_tenant_binding for workspace identity",
            )
        strict_workspace_id = (
            f"strict-serving:{strict_serving_tenant_binding.application_id}:"
            f"{strict_serving_tenant_binding.application_environment_id}"
        )
        host_store_bundle = process_composition.governed_external_work_host_store_bundle
        if host_store_bundle is None:
            raise HarnessHostOrchestrationTopologyReliabilityCompositionError(
                "strict governed contractor external work requires "
                "ProductionProcessComposition.governed_external_work_host_store_bundle",
            )
        if not isinstance(host_store_bundle, GovernedExternalWorkHostStoreBundle):
            raise HarnessHostOrchestrationTopologyReliabilityCompositionError(
                "governed_external_work_host_store_bundle must be GovernedExternalWorkHostStoreBundle",
            )
        try:
            strict_capabilities = resolve_strict_external_work_provider_capabilities(
                resolved_host_runtime.external_work_integration,
                settings=settings,
            )
        except StrictExternalWorkProviderResolutionError as exc:
            raise HarnessHostOrchestrationTopologyReliabilityCompositionError(
                str(exc),
            ) from exc
        external_work_session_resources = build_strict_external_work_host_session_resources(
            resolved_host_runtime.external_work_integration,
            settings=settings,
            host_runtime=resolved_host_runtime,
            provider_invocation_store=provider_invocation_store,
            execution_tenant_id=execution_tenant_for_external_work,
            workspace_id=strict_workspace_id,
            principal_id="strict-composition-session-unbound",
            host_stores=host_store_bundle,
            capabilities=strict_capabilities,
        )
        resolved_host_runtime = attach_sanctioned_external_work_to_host_runtime(
            resolved_host_runtime,
            operation_port=external_work_session_resources.operation_port,
            production_runtime=external_work_session_resources.production_runtime,
        )
        serving_handoff = process_composition.serving_runtime_handoff
        if serving_handoff is None:
            raise HarnessHostOrchestrationTopologyReliabilityCompositionError(
                "strict governed contractor external work requires serving_runtime_handoff",
            )
        projection_input = serving_handoff.registry_projection_input_bundle
        if projection_input is None:
            raise HarnessHostOrchestrationTopologyReliabilityCompositionError(
                "strict governed contractor external work requires "
                "ServingRuntimeHandoff.registry_projection_input_bundle",
            )
        try:
            post_run_governance, post_run_trace_store, trace_db_path = compose_strict_post_run_governance_from_settings(
                settings,
                tenant_id=execution_tenant_for_external_work,
                trace_db_path=trace_db_path,
            )
        except ValueError as exc:
            raise HarnessHostOrchestrationTopologyReliabilityCompositionError(str(exc)) from exc
        # One authority: the strict agent runtime receives the very service the loop binding evaluates.
        governance_service = post_run_governance.governance_service
        if not isinstance(governance_service, GovernanceService):
            raise HarnessHostOrchestrationTopologyReliabilityCompositionError(
                "strict governed contractor external work requires a GovernanceService authority",
            )
        registry_projection = reproject_registry_with_strict_sanctioned_external_work(
            projection_input,
            serving_handoff.runtime_agent_factory_resolver,
            host_runtime=resolved_host_runtime,
            manifest=manifest_for_runtime,
            environment=env,
            immutable_policy_bundle=settings.runtime_policy_bundle,
            governance_service=governance_service,
            trace_db_path=trace_db_path,
        )
    elif (
        strict_topology_reliability
        and resolved_host_runtime.external_work_integration is not None
        and settings.runtime_policy_bundle is None
    ):
        raise HarnessHostOrchestrationTopologyReliabilityCompositionError(
            "strict governed contractor production host with external work integration "
            "requires settings.runtime_policy_bundle for sanctioned external-work mutations",
        )
    elif (
        strict_topology_reliability
        and resolved_host_runtime.external_work_integration is not None
        and settings.runtime_policy_bundle is not None
        and (
            provider_invocation_store is None
            or resolved_host_runtime.collaborative_work_repositories is None
            or resolved_host_runtime.active_execution_task_scope is None
        )
    ):
        raise HarnessHostOrchestrationTopologyReliabilityCompositionError(
            "strict governed contractor production host with external work integration "
            "requires ProductionProcessComposition.provider_invocation_store, "
            "collaborative_work_repositories, active_execution_task_scope, and "
            "settings.runtime_policy_bundle for sanctioned external-work mutations",
        )
    if production_mode and process_composition is not None and process_composition.serving_runtime_handoff is not None:
        package_contract_authority = resolve_strict_package_contract_authority_for_serving_handoff(
            manifest=manifest_for_runtime,
            env=env,
            handoff=process_composition.serving_runtime_handoff,
            registry_projection=registry_projection,
            registry_projection_authority=(process_composition.agent_platform_runtime.registry_projection_authority),
        )
    host_notification_adapter = resolve_host_notification_adapter(
        env,
        integration_profile=env.integration_profile,
    )
    checkpoint_store = open_default_task_checkpoint_persistence(db_path=checkpoints_db_path)
    host_run_tenant = _host_run_tenant(strict_serving_tenant_binding, settings)
    runtime = build_harness_host_runtime(
        manifest_for_runtime,
        env,
        settings=settings,
        tenant_id=resolved_tenant_id,
        # ``app_id`` is not a run tenant, so the gate uses the tenant the host authenticates.
        execution_tenant_id=host_run_tenant,
        gate_execution_tenant=production_mode or host_run_tenant is not None,
        trace_db_path=trace_db_path,
        trace_store=post_run_trace_store,
        runtime_events_db_path=runtime_events_db_path or settings.runtime_events_db_path,
        task_memory_db_path=settings.task_memory_db_path,
        checkpoints_db_path=checkpoints_db_path,
        registry_projection=registry_projection,
        collaborative_work_repositories=resolved_host_runtime.collaborative_work_repositories,
        collaborative_work_integration_profile=collaborative_work_integration_profile,
        orchestration_decision_requirement_policy=(
            resolved_host_runtime.decision_requirement_policy
            or default_governed_contractor_harness_orchestration_decision_requirement_policy()
        ),
        runtime_policy_evaluator=(
            resolved_host_runtime.runtime_policy_evaluator
            or resolve_production_runtime_policy_bundle_evaluator(settings)
        ),
        active_execution_task_scope=resolved_host_runtime.active_execution_task_scope,
        execution_continuation_state_store=resolved_execution_continuation_state_store,
        provider_invocation_store=provider_invocation_store,
        require_strict_orchestration_topology_reliability=strict_topology_reliability,
        strict_orchestration_topology_submission_port_builder=(
            build_governed_contractor_production_orchestration_topology_submission_port
            if strict_topology_reliability
            else None
        ),
        document_store=profile_persistence_kwargs.document_store,
        key_value_cache=profile_persistence_kwargs.key_value_cache,
        agent_contract_authority=package_contract_authority,
        accepted_goal_source=accepted_goals,
        goal_criterion_recipes=goal_criterion_recipes,
        recovery_settings=recovery_settings,
        strict_production_serving_execution_tenant_binding=strict_serving_tenant_binding,
        notification_adapter=host_notification_adapter,
        human_decision_store=create_sqlite_human_decision_store(
            data_dir=checkpoints_db_path.parent if checkpoints_db_path is not None else None
        ),
        post_run_governance=post_run_governance,
        runtime_policy_bundle=settings.runtime_policy_bundle,
        checkpoint_store=checkpoint_store,
    )
    host_execution = runtime.execution
    if process_composition is not None and process_composition.serving_runtime_handoff is not None:
        host_execution = ColocatedServingUnitAdmissionTaskExecutionPort(
            host_execution,
            process_composition.serving_runtime_handoff,
        )
    if strict_serving_tenant_binding is not None:
        host_execution = StrictProductionServingTenantAuthorityTaskExecutionPort(
            host_execution,
            binding=strict_serving_tenant_binding,
        )
        gca_host_stores = (
            process_composition.governed_external_work_host_store_bundle if process_composition is not None else None
        )
        if isinstance(gca_host_stores, GovernedExternalWorkHostStoreBundle):
            host_execution = StrictSanctionedExternalWorkFollowOnExecutionAdmissionPort(
                host_execution,
                execution_store=gca_host_stores.execution_store,
            )
    platform = bootstrap_harness_host_platform(runtime)
    if observability_export is not None and observability_export.enabled:
        export_plugin = build_observability_export_runtime_plugin(observability_export)
        if export_plugin is not None:
            export_bootstrap = bootstrap_harness_host_application_plugins(
                runtime,
                [export_plugin],
            )
            platform.shutdown_callbacks.extend(export_bootstrap.shutdown_callbacks)
    task_enricher = build_reliability_task_enricher(env)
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

    api_cfg = ApiConfig(
        environment=settings.environment,
        api_prefix="/v1",
        cors_allow_origins=settings.cors_allow_origins,
        allowed_hosts=settings.allowed_hosts,
        api_key_config=api_key_config,
    )
    app = create_app(api_cfg)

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

    mount_governed_contractor_routes(
        app,
        host_execution=host_execution,
        registry=runtime.registry,
        prefix=settings.route_prefix,
        default_agent_id=settings.default_agent_id,
        identity_source=fail_closed_identity_source(env, settings.identity_source),
        strict_serving_tenant_binding=strict_serving_tenant_binding,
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
        app.include_router(
            create_interaction_intake_router(
                interaction_service,
                execute_default=settings.interaction_execute_default,
            ),
            prefix=settings.interaction_route_prefix,
        )

    app.title = (
        "Intergrax Governed Contractor API"
        if settings.environment.value == "prod"
        else "Intergrax Governed Contractor API (dev)"
    )

    scheduler = scheduler_wiring.scheduler if scheduler_wiring is not None else None
    if settings.include_mcp:
        from intergrax.applications._shared.mcp_import_guard import load_mcp_coupling

        load_mcp_coupling()
        from intergrax.applications._shared.fastapi_mcp import couple_harness_host_fastapi_with_mcp
        from intergrax.applications._shared.identity_wiring import (
            resolve_mcp_composition_harness_auth,
        )
        from intergrax.applications._shared.wiring_posture import wiring_fails_closed

        from governed_contractor_application.mcp.server import build_governed_contractor_mcp_server

        mcp = build_governed_contractor_mcp_server(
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

    attach_plugin_shutdown(app, platform.shutdown_callbacks)
    app.state.harness_runtime = runtime
    app.state.governed_contractor_host_runtime = resolved_host_runtime
    if external_work_session_resources is not None:
        app.state.governed_external_work_host_session_resources = external_work_session_resources
    if accepted_goals is not None and strict_serving_tenant_binding is not None:
        # Shared goal consumer boundary (IIS-W8-07), through the guarded serving execution. No route is added.
        # Goal tasks get the same host task enrichment as intake and task control (replan policy included).
        app.state.submit_goal = StrictServingGoalSubmission(
            GoalConsumerAdapter(
                consumer=GoalConsumer(manifest.app_id, requires_human_submission=True),
                execution=HostTaskExecutionExecutor(host_execution, task_enricher=task_enricher),
                recorder=accepted_goals,
            ),
            binding=strict_serving_tenant_binding,
        ).submit
    return app
