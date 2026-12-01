# © Artur Czarnecki. All rights reserved.

"""Wrap artifact-authorized factories with strict GCA host injection (R3-F01)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from intergrax.applications._shared.application_composition_context import (
    ApplicationCompositionContext,
)
from intergrax.applications._shared.runtime_agent_factory_resolver import (
    RuntimeAgentFactoryResolutionError,
)
from intergrax.applications._shared.runtime_config_bridge import (
    build_runtime_context_from_environment,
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
from intergrax.runtime.policy.meaningful_side_effect_authorization import (
    MeaningfulSideEffectAuthorizationBoundary,
)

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
) -> Callable[[RuntimeRequest, LLMAdapter | None], RuntimeContext]:
    def _materialize(
        request: RuntimeRequest,
        llm_adapter: LLMAdapter | None,
    ) -> RuntimeContext:
        return build_runtime_context_from_environment(
            request,
            build_context,
            environment,
            llm_adapter=llm_adapter,
            composition=composition,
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
    resolved_build_context = ctx if ctx.environment is not None else replace(ctx, environment=host_env)
    materializer = _build_strict_runtime_materializer(
        build_context=resolved_build_context,
        environment=host_env,
        composition=composition,
    )
    return StrictExternalWorkHostRuntimeMaterialization(
        authority=authority,
        materialize_runtime_context=materializer,
    )


def rebind_strict_external_work_serving_runtime_materialization(
    *,
    agent_registry: object,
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
        )
    materialization = _build_strict_host_runtime_materialization(
        resolved_build_context,
        injection=injection,
        composition=serving_composition,
    )
    list_agent_ids = getattr(agent_registry, "list_agent_ids", None)
    get_agent = getattr(agent_registry, "get", None)
    if list_agent_ids is None or get_agent is None:
        return
    for agent_id in list_agent_ids():
        agent = get_agent(agent_id)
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
