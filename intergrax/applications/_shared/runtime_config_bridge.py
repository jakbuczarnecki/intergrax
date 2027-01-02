# © Artur Czarnecki. All rights reserved.

"""Bridge Tier-3 environment into Nexus RuntimeConfig (Phase H-APP.1.5, MEM-1)."""

from __future__ import annotations

from intergrax.agents.reference_harness import LabHarnessContext
from intergrax.applications._shared.adaptive_runtime_bridge import apply_adaptive_profiles_from_environment
from intergrax.applications._shared.adaptive_wiring import wire_adaptive_profile
from intergrax.applications._shared.agent_runtime_governance_wiring import (
    AgentRuntimeGovernanceMaterializationError,
    apply_agent_runtime_governance_to_config,
    capability_grants_from_application_manifest,
)
from intergrax.applications._shared.application_composition_context import (
    ApplicationCompositionContext,
)
from intergrax.applications._shared.attestation_runtime_bridge import (
    apply_attestation_profiles_from_environment,
)
from intergrax.applications._shared.catalog_runtime_bridge import (
    apply_catalog_profiles_from_composition,
    apply_catalog_profiles_from_environment,
)
from intergrax.applications._shared.context_runtime_bridge import (
    apply_context_profiles_from_environment,
    derive_run_budget_from_context_policy,
)
from intergrax.applications._shared.cost_runtime_bridge import (
    apply_cost_profiles_from_environment,
)
from intergrax.applications._shared.evaluation_runtime_bridge import (
    apply_evaluation_profiles_from_environment,
)
from intergrax.applications._shared.evaluation_wiring import wire_application_evaluation
from intergrax.applications._shared.guardrail_runtime_bridge import (
    apply_guardrail_profiles_to_runtime_config,
)
from intergrax.applications._shared.integration_runtime_bridge import (
    apply_integration_profiles_from_composition,
    apply_integration_profiles_from_environment,
)
from intergrax.applications._shared.llm_resolver import resolve_llm_adapter
from intergrax.applications._shared.llm_routing_runtime_bridge import (
    init_llm_routing_on_config,
    make_config_routing_context_provider,
    wire_secondary_llm_routing_evaluating,
)
from intergrax.applications._shared.memory_runtime_bridge import apply_memory_profile_to_runtime_config
from intergrax.applications._shared.memory_vector_wiring import (
    assert_memory_vector_backend_available,
    resolve_rag_stack_for_memory_wiring,
)
from intergrax.applications._shared.memory_wiring import (
    build_session_manager_from_environment,
    resolve_memory_platform_wiring,
)
from intergrax.applications._shared.observability_runtime_bridge import (
    apply_observability_profiles_from_environment,
)
from intergrax.applications._shared.prompt_runtime_bridge import apply_prompt_profiles_from_environment
from intergrax.applications._shared.prompt_wiring import resolve_prompt_registry
from intergrax.applications._shared.rag_runtime_bridge import apply_rag_for_environment
from intergrax.applications._shared.reliability_runtime_bridge import (
    apply_reliability_profiles_from_environment,
)
from intergrax.applications._shared.reliability_wiring import wire_application_reliability
from intergrax.applications._shared.security_runtime_bridge import (
    apply_security_profiles_from_environment,
)
from intergrax.applications._shared.wiring_posture import wiring_fails_closed
from intergrax.applications.contracts.build_context import ApplicationBuildContext
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.manifest import ApplicationManifest
from intergrax.contracts.agent_runtime_governance import CapabilityGrant
from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter
from intergrax.llm_adapters.routing.context_bridge import build_routing_context_from_runtime
from intergrax.runtime.execution.agent_runtime_context import RuntimeContext
from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest
from intergrax.runtime.execution.execution_mode_runtime_policies import runtime_policies_for_execution_mode
from intergrax.runtime.execution.host_runtime_config import RuntimeConfig
from intergrax.runtime.governance.service import GovernanceService
from intergrax.runtime.policy.policy_bundle import RuntimePolicyBundle
from intergrax.runtime.wiring.agent_runtime_governance_factory import (
    default_lab_capability_grants,
)
from intergrax.runtime.wiring.policy_runtime_bridge import apply_policy_bundle_to_runtime_config
from intergrax.tools.registry.wiring import ToolWiringContext


def materialize_runtime_config(
    request: RuntimeRequest,
    harness_ctx: LabHarnessContext | ApplicationBuildContext,
    env: ApplicationEnvironmentProfile,
    *,
    llm_adapter: LLMAdapter | None = None,
    composition: ApplicationCompositionContext | None = None,
) -> RuntimeConfig:
    """
    Map ``ApplicationEnvironmentProfile`` → ``RuntimeConfig`` (H-APP.1.5, MEM-1).
    """
    ctx_profile = env.context_profile
    trace_path: str | None = None
    strict = False
    policy_bundle: RuntimePolicyBundle | None = None
    modality_profile = env.modality_profile
    tool_wiring_context = None
    integration_profile = env.integration_profile

    if isinstance(harness_ctx, LabHarnessContext):
        strict = harness_ctx.strict_harness
        if harness_ctx.trace_db_path is not None:
            trace_path = str(harness_ctx.trace_db_path)
        policy_bundle = harness_ctx.policy_bundle
        if harness_ctx.modality_profile is not None:
            modality_profile = harness_ctx.modality_profile
        tool_wiring_context = harness_ctx.tool_wiring_context
    elif isinstance(harness_ctx, ApplicationBuildContext):
        strict = harness_ctx.strict_harness
        if harness_ctx.trace_db_path is not None:
            trace_path = str(harness_ctx.trace_db_path)
        active_composition = composition
        if active_composition is not None:
            if active_composition.policy_bundle is not None:
                policy_bundle = active_composition.policy_bundle
            if active_composition.tool_wiring_context is not None:
                tool_wiring_context = active_composition.tool_wiring_context
            if active_composition.integration_profile is not None:
                integration_profile = active_composition.integration_profile

    routing_context = build_routing_context_from_runtime(
        tenant_id=request.tenant_id,
        agent_id=str(request.metadata.get("agent_id", "")) or None,
        metadata=request.metadata,
    )

    config = RuntimeConfig(
        llm_adapter=None,
        enable_rag=ctx_profile.enable_rag,
        enable_websearch=ctx_profile.enable_websearch,
        production_mode=strict or env.execution_mode.value == "strict",
        tool_access_fail_closed=wiring_fails_closed(env),
        tenant_id=request.tenant_id,
        workspace_id=request.workspace_id,
        trace_db_path=trace_path,
        security_profile=env.security_profile,
        modality_profile=modality_profile,
        tool_wiring_context=tool_wiring_context,
        runtime_policies=runtime_policies_for_execution_mode(env.execution_mode),
        integration_profile=integration_profile,
        llm_routing_context=routing_context,
        metadata={"run_id": str(request.run_id)},
        plugin_provenance=composition.plugin_provenance if composition is not None else None,
        require_plugin_provenance=wiring_fails_closed(env),
    )
    init_llm_routing_on_config(config, routing_context, request)
    context_provider = make_config_routing_context_provider(config)
    resolved_llm = resolve_llm_adapter(
        env,
        agent_override=llm_adapter,
        routing_context=routing_context,
        context_provider=context_provider,
    )
    from intergrax.runtime.llm.model_call_runtime_evidence_adapter import (
        wrap_model_call_runtime_evidence,
    )

    config.llm_adapter = wrap_model_call_runtime_evidence(resolved_llm)
    apply_memory_profile_to_runtime_config(config, env.memory_profile)
    apply_prompt_profiles_from_environment(config, env)
    apply_observability_profiles_from_environment(config, env)
    boundary_buffer = None
    if isinstance(harness_ctx, ApplicationBuildContext):
        active_composition = composition
        if active_composition is not None:
            boundary_buffer = active_composition.boundary_event_buffer
    apply_attestation_profiles_from_environment(
        config,
        env,
        boundary_event_buffer=boundary_buffer,
    )
    apply_security_profiles_from_environment(config, env)
    apply_guardrail_profiles_to_runtime_config(config, env)
    reliability_wiring = wire_application_reliability(env)
    apply_reliability_profiles_from_environment(
        config,
        env,
        idempotency_store=reliability_wiring.idempotency_store,
    )
    config.dependency_concurrency_admission = env.reliability_profile.dependency_concurrency_admission
    apply_context_profiles_from_environment(config, env)
    from intergrax.applications._shared.context_wiring import apply_context_engine_to_runtime_config

    apply_context_engine_to_runtime_config(config, env)
    if config.context_budget_policy is None and config.llm_adapter is not None:
        from intergrax.contracts.context_budget import ContextBudgetPolicy

        config.context_budget_policy = ContextBudgetPolicy.from_adapter(config.llm_adapter)
        derive_run_budget_from_context_policy(config)
    apply_cost_profiles_from_environment(config, env)
    evaluation_wiring = wire_application_evaluation(
        env,
        tenant_id=(request.tenant_id or "").strip() or None,
    )
    from intergrax.applications._shared.evaluation_assembly_resolver import assert_evaluation_assembly_valid

    assert_evaluation_assembly_valid(evaluation_wiring, env)
    adaptive_wiring = wire_adaptive_profile(
        env,
        evaluation_governance_bridge=evaluation_wiring.governance_bridge,
        tenant_id=request.tenant_id,
        stage_approvals=composition.stage_approvals if composition is not None else None,
    )
    apply_evaluation_profiles_from_environment(
        config,
        env,
        registry=evaluation_wiring.registry,
    )
    apply_adaptive_profiles_from_environment(
        config,
        env,
        wiring=adaptive_wiring,
        tenant_id=request.tenant_id,
        task_class=str(request.metadata.get("task_class", "")),
        routing_key=str(request.run_id),
        workspace_id=request.workspace_id,
    )
    apply_integration_profiles_from_environment(config, env)
    apply_catalog_profiles_from_environment(config, env)
    from intergrax.applications._shared.tool_engine_wiring import (
        apply_tool_engine_hook_to_runtime_config,
    )

    apply_tool_engine_hook_to_runtime_config(config, env)
    if isinstance(harness_ctx, ApplicationBuildContext):
        active_composition = composition
        if active_composition is not None:
            apply_integration_profiles_from_composition(config, active_composition)
            apply_catalog_profiles_from_composition(config, active_composition)
            if active_composition.tool_wiring_context is not None:
                tool_wiring_context = active_composition.tool_wiring_context
    rag_wiring_context = tool_wiring_context
    apply_rag_for_environment(
        config,
        env,
        tool_wiring_context=rag_wiring_context,
        plugin_provenance=composition.plugin_provenance if composition is not None else None,
    )
    from intergrax.runtime.execution.llm_routing_surface_composition import (
        wire_secondary_llm_routing_surfaces,
    )

    wire_secondary_llm_routing_surfaces(config)
    wire_secondary_llm_routing_evaluating(config, env)
    config = apply_policy_bundle_to_runtime_config(config, policy_bundle)
    if config.production_mode:
        tenant_id = (request.tenant_id or "").strip()
        grants: tuple[CapabilityGrant, ...] = ()
        if isinstance(harness_ctx, ApplicationBuildContext) and isinstance(
            harness_ctx.manifest,
            ApplicationManifest,
        ):
            active_composition = composition
            if active_composition is None or active_composition.agent_registry is None:
                raise AgentRuntimeGovernanceMaterializationError(
                    "production agent runtime governance requires application composition agent_registry",
                )
            grants = capability_grants_from_application_manifest(
                harness_ctx.manifest,
                tenant_id=tenant_id,
                agent_registry=active_composition.agent_registry,
            )
        elif isinstance(harness_ctx, LabHarnessContext):
            grants = default_lab_capability_grants(tenant_id)
        apply_agent_runtime_governance_to_config(config, capability_grants=grants)
    assert_tool_wiring_tenant_matches_request(config.tool_wiring_context, request.tenant_id)
    return config


def assert_tool_wiring_tenant_matches_request(
    tool_wiring_context: ToolWiringContext | None,
    request_tenant_id: str | None,
) -> None:
    """A8-017 / TEN-04: raw storage tools use the host-wired tenant; it must be the request tenant.

    A tenant request must never reach tools scoped to another tenant. A blank wired tenant stays
    fail-closed inside the tools themselves (``TenantScopeRequiredError``).
    """
    if tool_wiring_context is None:
        return
    wired = (tool_wiring_context.tenant_id or "").strip()
    requested = (request_tenant_id or "").strip()
    if requested and wired and wired != requested:
        from intergrax.tools.providers.storage.service import TenantScopeRequiredError

        raise TenantScopeRequiredError("tool wiring context tenant does not match the request tenant")


def build_runtime_context_from_environment(
    request: RuntimeRequest,
    harness_ctx: LabHarnessContext | ApplicationBuildContext,
    env: ApplicationEnvironmentProfile,
    *,
    llm_adapter: LLMAdapter | None = None,
    composition: ApplicationCompositionContext | None = None,
    governance_service: GovernanceService | None = None,
) -> RuntimeContext:
    """Build ``RuntimeContext`` from environment profile with resolved memory backends.

    ``governance_service`` is forwarded unchanged to ``RuntimeContext.build``; omission
    keeps ``production_mode`` fail-closed there.
    """
    from dataclasses import replace

    config = materialize_runtime_config(
        request,
        harness_ctx,
        env,
        llm_adapter=llm_adapter,
        composition=composition,
    )
    integration_profile = config.integration_profile or env.integration_profile
    plugin_provenance = composition.plugin_provenance if composition is not None else None
    memory_wiring = resolve_memory_platform_wiring(
        env,
        integration_profile=integration_profile,
        tenant_id=config.tenant_id,
        plugin_provenance=plugin_provenance,
    )
    rag_stack = resolve_rag_stack_for_memory_wiring(
        env,
        tenant_id=config.tenant_id,
        integration_profile=integration_profile,
        llm_adapter=config.llm_adapter,
        plugin_provenance=plugin_provenance,
    )
    assert_memory_vector_backend_available(env, rag_stack)
    session_manager = build_session_manager_from_environment(
        env,
        tenant_id=config.tenant_id,
        integration_profile=integration_profile,
        memory_wiring=memory_wiring,
        rag_stack=rag_stack,
        plugin_provenance=plugin_provenance,
    )
    if config.tool_wiring_context is not None:
        extras = dict(config.tool_wiring_context.extras)
        extras["session_manager"] = session_manager
        if request.canonical_identity is not None:
            extras["request_identity"] = request.canonical_identity
        replace_kwargs: dict[str, object] = {"extras": extras}
        if session_manager.user_profile_manager is not None:
            replace_kwargs["user_profile_manager"] = session_manager.user_profile_manager
        host_plane = session_manager.memory_control_plane
        if host_plane is not None:
            extras["memory_control_plane"] = host_plane
        config.tool_wiring_context = replace(config.tool_wiring_context, **replace_kwargs)
    prompt_registry = resolve_prompt_registry(env.prompt_profile)
    return RuntimeContext.build(
        config=config,
        session_manager=session_manager,
        prompt_registry=prompt_registry,
        governance_service=governance_service,
    )
