# © Artur Czarnecki. All rights reserved.

"""Wrap artifact-authorized factories with strict GCA host injection (R3-F01)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from intergrax.applications._shared.application_composition_context import (
    ApplicationCompositionContext,
)
from intergrax.applications._shared.memory_vector_wiring import (
    assert_memory_vector_backend_available,
    resolve_rag_stack_for_memory_wiring,
)
from intergrax.applications._shared.memory_wiring import (
    build_session_manager_from_environment,
    resolve_memory_platform_wiring,
)
from intergrax.applications._shared.prompt_wiring import resolve_prompt_registry
from intergrax.applications._shared.runtime_agent_factory_resolver import (
    RuntimeAgentFactoryResolutionError,
)
from intergrax.applications._shared.runtime_config_bridge import (
    materialize_runtime_config,
)
from intergrax.applications.contracts.build_context import ApplicationBuildContext
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.factory import CanonicalAgentFactory
from intergrax.applications.contracts.manifest import AgentBinding
from intergrax.contracts.dependency_concurrency_admission import (
    DependencyConcurrencyAdmissionConfiguration,
)
from intergrax.contracts.runtime_policy_bundle import ImmutableRuntimePolicyBundle
from intergrax.contracts.sanctioned_external_work_operation import (
    SanctionedExternalWorkOperationPort,
)
from intergrax.integrations.contracts.external_work import ExternalWorkIntegration
from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter
from intergrax.runtime.execution.agent_runtime_context import RuntimeContext
from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest
from intergrax.runtime.governance.service import GovernanceService
from intergrax.runtime.policy.meaningful_side_effect_authorization import (
    MeaningfulSideEffectAuthorizationBoundary,
)
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead

from external_contractor_adapter.strict_host_dependency_injection import (
    StrictExternalWorkHostAgentInjectionError,
    StrictExternalWorkHostRuntimeMaterialization,
    materialize_with_strict_external_work_host_dependencies,
    validate_strict_external_work_host_runtime_authority,
)
from governed_contractor_application.host.governed_contractor_host_runtime_composition import (
    GovernedContractorHostRuntimeComposition,
)
from governed_contractor_application.host.settings import GovernedContractorBackendSettings


@dataclass(frozen=True, slots=True)
class StrictExternalWorkHostAgentInjection:
    """Frozen host ports applied only after authoritative factory materialization."""

    external_work: ExternalWorkIntegration
    authorization_boundary: MeaningfulSideEffectAuthorizationBoundary | None
    sanctioned_operation_port: SanctionedExternalWorkOperationPort
    require_sanctioned_external_work_mutations: bool = True
    environment: ApplicationEnvironmentProfile | None = None
    immutable_policy_bundle: ImmutableRuntimePolicyBundle | None = None
    governance_service: GovernanceService | None = None
    trace_db_path: Path | None = None


def strict_external_work_host_agent_injection_from_runtime(
    host_runtime: GovernedContractorHostRuntimeComposition,
) -> StrictExternalWorkHostAgentInjection:
    if not host_runtime.require_sanctioned_external_work_mutations:
        raise ValueError(
            "strict external work injection requires require_sanctioned_external_work_mutations",
        )
    port = host_runtime.sanctioned_external_work_operation_port
    if port is None:
        raise ValueError(
            "strict external work injection requires sanctioned_external_work_operation_port",
        )
    integration = host_runtime.external_work_integration
    if integration is None:
        raise ValueError(
            "strict external work injection requires external_work_integration",
        )
    return StrictExternalWorkHostAgentInjection(
        external_work=integration,
        authorization_boundary=host_runtime.meaningful_side_effect_authorization_boundary,
        sanctioned_operation_port=port,
        require_sanctioned_external_work_mutations=True,
    )


def _resolve_effective_host_environment(
    ctx: ApplicationBuildContext[GovernedContractorBackendSettings],
    *,
    injection: StrictExternalWorkHostAgentInjection,
    composition: ApplicationCompositionContext | None,
) -> ApplicationEnvironmentProfile:
    if injection.environment is not None:
        return injection.environment
    if ctx.environment is not None:
        return ctx.environment
    if composition is not None and composition.factory_context.environment is not None:
        return composition.factory_context.environment
    settings = ctx.settings
    if settings is None:
        raise StrictExternalWorkHostAgentInjectionError(
            "strict host injection requires qualified application environment or settings",
        )
    from governed_contractor_application.host.environment_profile import (
        build_governed_contractor_environment_profile,
    )

    return build_governed_contractor_environment_profile(settings)


def _assert_build_context_environment_compatible(
    ctx_env: ApplicationEnvironmentProfile | None,
    host_env: ApplicationEnvironmentProfile,
) -> None:
    if ctx_env is None:
        return
    ctx_admission = ctx_env.reliability_profile.dependency_concurrency_admission
    host_admission = host_env.reliability_profile.dependency_concurrency_admission
    if ctx_admission is not None and host_admission is not None and ctx_admission != host_admission:
        raise StrictExternalWorkHostAgentInjectionError(
            "build_context environment admission contradicts host authority",
        )


def _runtime_policy_bundle_from_settings(
    settings: GovernedContractorBackendSettings | None,
) -> ImmutableRuntimePolicyBundle | None:
    if settings is None:
        return None
    return settings.runtime_policy_bundle


def _build_strict_runtime_materializer(
    *,
    build_context: ApplicationBuildContext[GovernedContractorBackendSettings],
    environment: ApplicationEnvironmentProfile,
    composition: ApplicationCompositionContext | None,
    authorization_boundary: MeaningfulSideEffectAuthorizationBoundary,
    governance_service: GovernanceService | None,
    trace_db_path: Path | None,
) -> Callable[[RuntimeRequest, LLMAdapter | None], RuntimeContext]:
    def _materialize(
        request: RuntimeRequest,
        llm_adapter: LLMAdapter | None,
    ) -> RuntimeContext:
        config = materialize_runtime_config(
            request,
            build_context,
            environment,
            llm_adapter=llm_adapter,
            composition=composition,
        )
        # Host-sanctioned boundary (same instance): the bridge never sets this field and
        # offers no pre-build seam, so attach it before RuntimeContext.build.
        config.meaningful_side_effect_authorization = authorization_boundary
        # Mirrors runtime_config_bridge.build_runtime_context_from_environment (lines ~275-317),
        # which cannot be reused because it materializes the config internally.
        integration_profile = config.integration_profile or environment.integration_profile
        plugin_provenance = composition.plugin_provenance if composition is not None else None
        memory_wiring = resolve_memory_platform_wiring(
            environment,
            integration_profile=integration_profile,
            plugin_provenance=plugin_provenance,
        )
        rag_stack = resolve_rag_stack_for_memory_wiring(
            environment,
            tenant_id=config.tenant_id,
            integration_profile=integration_profile,
            llm_adapter=config.llm_adapter,
            plugin_provenance=plugin_provenance,
        )
        assert_memory_vector_backend_available(environment, rag_stack)
        session_manager = build_session_manager_from_environment(
            environment,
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
        if trace_db_path is not None:
            config.trace_db_path = str(trace_db_path)
        prompt_registry = resolve_prompt_registry(environment.prompt_profile)
        return RuntimeContext.build(
            config=config,
            session_manager=session_manager,
            prompt_registry=prompt_registry,
            governance_service=governance_service,
        )

    return _materialize


def _build_strict_host_runtime_materialization(
    ctx: ApplicationBuildContext[GovernedContractorBackendSettings],
    *,
    injection: StrictExternalWorkHostAgentInjection,
    composition: ApplicationCompositionContext | None,
) -> StrictExternalWorkHostRuntimeMaterialization:
    host_env = _resolve_effective_host_environment(
        ctx,
        injection=injection,
        composition=composition,
    )
    _assert_build_context_environment_compatible(ctx.environment, host_env)
    admission: DependencyConcurrencyAdmissionConfiguration | None = (
        host_env.reliability_profile.dependency_concurrency_admission
    )
    policy_bundle = _runtime_policy_bundle_from_settings(ctx.settings)
    if policy_bundle is None:
        policy_bundle = injection.immutable_policy_bundle
    authority = validate_strict_external_work_host_runtime_authority(
        dependency_concurrency_admission=admission,
        immutable_policy_bundle=policy_bundle,
    )
    if injection.authorization_boundary is None:
        raise StrictExternalWorkHostAgentInjectionError(
            "strict host injection requires meaningful side effect authorization boundary",
        )
    resolved_build_context = ctx if ctx.environment is not None else replace(ctx, environment=host_env)
    materializer = _build_strict_runtime_materializer(
        build_context=resolved_build_context,
        environment=host_env,
        composition=composition,
        authorization_boundary=injection.authorization_boundary,
        governance_service=injection.governance_service,
        trace_db_path=injection.trace_db_path,
    )
    return StrictExternalWorkHostRuntimeMaterialization(
        authority=authority,
        materialize_runtime_context=materializer,
    )


def rebind_strict_external_work_serving_runtime_materialization(
    *,
    agent_registry: AgentRegistryRead,
    build_context: ApplicationBuildContext[GovernedContractorBackendSettings],
    injection: StrictExternalWorkHostAgentInjection,
    composition: ApplicationCompositionContext | None,
) -> None:
    """Refresh instance-scoped strict runtime binding once serving agent_registry exists."""
    from dataclasses import replace as dc_replace

    from intergrax.applications._shared.application_composition_context import (
        composition_for_factory_context,
    )

    from external_contractor_adapter.external_contractor_adapter_agent import (
        ExternalContractorAdapterAgent,
    )

    host_env = injection.environment
    if host_env is None:
        host_env = _resolve_effective_host_environment(
            build_context,
            injection=injection,
            composition=composition,
        )
    resolved_build_context = (
        build_context if build_context.environment is not None else replace(build_context, environment=host_env)
    )
    serving_composition = composition_for_factory_context(
        resolved_build_context,
        agent_registry=agent_registry,
        tool_profile=host_env.capabilities.tools if host_env.capabilities is not None else None,
    )
    if composition is not None:
        serving_composition = dc_replace(
            serving_composition,
            integration_profile=composition.integration_profile or serving_composition.integration_profile,
            tool_profile=composition.tool_profile or serving_composition.tool_profile,
            tool_wiring_context=composition.tool_wiring_context or serving_composition.tool_wiring_context,
            skill_profile=composition.skill_profile or serving_composition.skill_profile,
            skill_registry=composition.skill_registry or serving_composition.skill_registry,
            tool_registry=composition.tool_registry or serving_composition.tool_registry,
            policy_bundle=composition.policy_bundle or serving_composition.policy_bundle,
            runtime_event_bus=composition.runtime_event_bus or serving_composition.runtime_event_bus,
            plugin_provenance=composition.plugin_provenance,
        )
    materialization = _build_strict_host_runtime_materialization(
        resolved_build_context,
        injection=injection,
        composition=serving_composition,
    )
    for agent_id in agent_registry.list_agent_ids():
        agent = agent_registry.get(agent_id)
        if isinstance(agent, ExternalContractorAdapterAgent):
            agent.inject_strict_external_work_host_runtime_materialization(materialization)


def build_strict_external_work_authoritative_factory_wrapper(
    injection: StrictExternalWorkHostAgentInjection,
    *,
    composition: ApplicationCompositionContext | None = None,
) -> Callable[[CanonicalAgentFactory], CanonicalAgentFactory]:
    """Return a wrapper that preserves authoritative factory invocation semantics."""

    def _wrap(
        authoritative: CanonicalAgentFactory,
    ) -> CanonicalAgentFactory:
        def _wrapped(
            ctx: ApplicationBuildContext[GovernedContractorBackendSettings],
            binding: AgentBinding,
        ):
            _ = binding
            try:
                agent = authoritative(ctx, binding)
            except Exception as exc:
                raise RuntimeAgentFactoryResolutionError(
                    f"authoritative factory materialization failed: {exc}",
                ) from exc
            try:
                materialization = _build_strict_host_runtime_materialization(
                    ctx,
                    injection=injection,
                    composition=composition,
                )
                return materialize_with_strict_external_work_host_dependencies(
                    agent,
                    external_work=injection.external_work,
                    authorization_boundary=injection.authorization_boundary,
                    sanctioned_operation_port=injection.sanctioned_operation_port,
                    require_sanctioned_external_work_mutations=(injection.require_sanctioned_external_work_mutations),
                    runtime_materialization=materialization,
                )
            except StrictExternalWorkHostAgentInjectionError as exc:
                raise RuntimeAgentFactoryResolutionError(str(exc)) from exc

        return _wrapped

    return _wrap


__all__ = [
    "StrictExternalWorkHostAgentInjection",
    "build_strict_external_work_authoritative_factory_wrapper",
    "rebind_strict_external_work_serving_runtime_materialization",
    "strict_external_work_host_agent_injection_from_runtime",
]
