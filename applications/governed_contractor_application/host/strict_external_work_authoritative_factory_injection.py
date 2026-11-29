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
from intergrax.applications.contracts.build_context import ApplicationBuildContext
from intergrax.applications.contracts.environment_profile import (
    ApplicationEnvironmentProfile,
)
from intergrax.applications.contracts.factory import CanonicalAgentFactory
from intergrax.applications.contracts.manifest import AgentBinding
from intergrax.contracts.sanctioned_external_work_operation import (
    SanctionedExternalWorkOperationPort,
)
from intergrax.integrations.contracts.external_work import ExternalWorkIntegration
from intergrax.runtime.policy.meaningful_side_effect_authorization import (
    MeaningfulSideEffectAuthorizationBoundary,
)

from external_contractor_adapter.strict_host_dependency_injection import (
    StrictExternalWorkHostAgentInjectionError,
    StrictExternalWorkHostRuntimeMaterialization,
    materialize_with_strict_external_work_host_dependencies,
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
            try:
                agent = authoritative(ctx, binding)
            except Exception as exc:
                raise RuntimeAgentFactoryResolutionError(
                    f"authoritative factory materialization failed: {exc}",
                ) from exc
            try:
                env = ctx.environment
                if env is None:
                    env = injection.environment
                if env is None and composition is not None:
                    env = composition.factory_context.environment
                if env is None:
                    settings = ctx.settings
                    if settings is not None:
                        from governed_contractor_application.host.environment_profile import (
                            build_governed_contractor_environment_profile,
                        )

                        env = build_governed_contractor_environment_profile(settings)
                materialization = None
                if env is not None:
                    materialization = StrictExternalWorkHostRuntimeMaterialization(
                        build_context=(ctx if ctx.environment is not None else replace(ctx, environment=env)),
                        environment=env,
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


def _build_strict_external_work_host_runtime_context(request, materialization, llm_adapter):
    from intergrax.applications._shared.application_composition_context import (
        ApplicationCompositionContext,
    )
    from intergrax.applications._shared.runtime_config_bridge import (
        build_runtime_context_from_environment,
    )
    from intergrax.applications.contracts.build_context import ApplicationBuildContext
    from intergrax.applications.contracts.environment_profile import (
        ApplicationEnvironmentProfile,
    )

    from external_contractor_adapter.strict_host_dependency_injection import (
        StrictExternalWorkHostRuntimeMaterialization,
    )

    if not isinstance(materialization, StrictExternalWorkHostRuntimeMaterialization):
        raise TypeError("materialization type mismatch")
    build_ctx = materialization.build_context
    env = materialization.environment
    composition = materialization.composition
    if not isinstance(build_ctx, ApplicationBuildContext) or not isinstance(env, ApplicationEnvironmentProfile):
        raise TypeError("strict host materialization requires typed build context and environment")
    comp = composition if isinstance(composition, ApplicationCompositionContext) else None
    return build_runtime_context_from_environment(
        request,
        build_ctx,
        env,
        llm_adapter=llm_adapter,
        composition=comp,
    )


__all__ = [
    "StrictExternalWorkHostAgentInjection",
    "build_strict_external_work_authoritative_factory_wrapper",
    "strict_external_work_host_agent_injection_from_runtime",
]
