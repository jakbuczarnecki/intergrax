# © Artur Czarnecki. All rights reserved.

"""Revision-bound registry reprojection with host-sanctioned AC3 factory (R2-F02)."""

from __future__ import annotations

from dataclasses import replace

from intergrax.agent_distribution._digest import content_digest_for_model
from intergrax.applications._shared.application_composition_context import (
    ApplicationCompositionContext,
    composition_for_factory_context,
)
from intergrax.applications._shared.host_overriding_runtime_agent_factory_resolver import (
    HostOverridingRuntimeAgentFactoryResolver,
    HostRuntimeAgentFactoryOverride,
)
from intergrax.applications._shared.registry_projection import (
    MaterializedRegistryProjection,
    RegistryProjectionError,
    RegistryProjectionEvidence,
    RegistryProjectionInputBundle,
    _expected_contract_ids,
    _registry_factory_wiring_digest,
    _validate_revision_bundle,
)
from intergrax.applications._shared.registry_snapshot import resolve_registry_snapshot
from intergrax.applications._shared.runtime_agent_factory_resolver import (
    RuntimeAgentFactoryResolutionError,
    RuntimeAgentFactoryResolver,
    _factory_key,
)
from intergrax.applications._shared.wiring import (
    _index_manifest_bindings,
    binding_from_roster_entry,
    build_application_registry,
    factory_reference_for_roster_entry,
)
from intergrax.applications.contracts.build_context import ApplicationBuildContext
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.manifest import ApplicationManifest
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.registry.agent_registry_read_view import freeze_agent_registry

from external_contractor_adapter.external_contractor_adapter_agent import (
    ExternalContractorAdapterAgent,
)
from external_contractor_adapter.strict_host_dependency_injection import (
    StrictExternalWorkHostRuntimeMaterialization,
)
from governed_contractor_application.host.governed_contractor_host_runtime_composition import (
    GovernedContractorHostRuntimeComposition,
)
from governed_contractor_application.host.strict_external_work_authoritative_factory_injection import (
    StrictExternalWorkHostAgentInjection,
    build_strict_external_work_authoritative_factory_wrapper,
    strict_external_work_host_agent_injection_from_runtime,
)

_EXTERNAL_CONTRACTOR_CONTRACT_ID = "external_contractor_adapter"


def _external_contractor_factory_keys(
    bundle: RegistryProjectionInputBundle,
) -> frozenset[tuple[str, str | None, str | None]]:
    manifest_bindings = _index_manifest_bindings(bundle.manifest)
    keys: set[tuple[str, str | None, str | None]] = set()
    for entry in bundle.effective_roster.entries:
        if not entry.effective_enablement:
            continue
        binding = binding_from_roster_entry(entry, manifest_bindings)
        if binding.contract_id != _EXTERNAL_CONTRACTOR_CONTRACT_ID:
            continue
        factory_reference = factory_reference_for_roster_entry(entry, manifest_bindings)
        keys.add(_factory_key(entry.package_digest, factory_reference))
    if not keys:
        raise ValueError(
            "strict sanctioned external work requires revision-bound "
            f"{_EXTERNAL_CONTRACTOR_CONTRACT_ID!r} roster entry",
        )
    return frozenset(keys)


def build_strict_sanctioned_external_work_runtime_agent_factory_resolver(
    bundle: RegistryProjectionInputBundle,
    delegate: RuntimeAgentFactoryResolver,
    *,
    host_runtime: GovernedContractorHostRuntimeComposition,
    manifest: ApplicationManifest,
    environment: ApplicationEnvironmentProfile | None = None,
) -> HostOverridingRuntimeAgentFactoryResolver:
    if not host_runtime.require_sanctioned_external_work_mutations:
        raise ValueError(
            "strict sanctioned external work resolver requires require_sanctioned_external_work_mutations",
        )
    injection = strict_external_work_host_agent_injection_from_runtime(host_runtime)
    if environment is not None:
        injection = StrictExternalWorkHostAgentInjection(
            external_work=injection.external_work,
            authorization_boundary=injection.authorization_boundary,
            sanctioned_operation_port=injection.sanctioned_operation_port,
            require_sanctioned_external_work_mutations=True,
            environment=environment,
        )
    wrap = build_strict_external_work_authoritative_factory_wrapper(
        injection,
        composition=bundle.composition,
    )
    override = HostRuntimeAgentFactoryOverride(
        factory_keys=_external_contractor_factory_keys(bundle),
        wrap_authoritative_factory=wrap,
    )
    return HostOverridingRuntimeAgentFactoryResolver(delegate, override=override)


def _bind_strict_external_work_serving_runtime_composition(
    registry: AgentRegistry,
    *,
    build_context: ApplicationBuildContext,
    environment: ApplicationEnvironmentProfile | None,
    host_composition: ApplicationCompositionContext | None,
) -> None:
    if environment is None and build_context.environment is None:
        return
    resolved_env = environment if environment is not None else build_context.environment
    assert resolved_env is not None
    resolved_build_context = (
        build_context if build_context.environment is not None else replace(build_context, environment=resolved_env)
    )
    policy_bundle = None
    settings = resolved_build_context.settings
    if settings is not None:
        policy_bundle = getattr(settings, "runtime_policy_bundle", None)
    serving_composition = composition_for_factory_context(
        resolved_build_context,
        agent_registry=freeze_agent_registry(registry),
        policy_bundle=policy_bundle,
        tool_profile=resolved_env.capabilities.tools if resolved_env.capabilities is not None else None,
    )
    if host_composition is not None:
        serving_composition = replace(
            serving_composition,
            integration_profile=host_composition.integration_profile or serving_composition.integration_profile,
            tool_profile=host_composition.tool_profile or serving_composition.tool_profile,
            tool_wiring_context=host_composition.tool_wiring_context or serving_composition.tool_wiring_context,
            skill_profile=host_composition.skill_profile or serving_composition.skill_profile,
            skill_registry=host_composition.skill_registry or serving_composition.skill_registry,
            tool_registry=host_composition.tool_registry or serving_composition.tool_registry,
            policy_bundle=host_composition.policy_bundle or serving_composition.policy_bundle,
            runtime_event_bus=host_composition.runtime_event_bus or serving_composition.runtime_event_bus,
        )
    materialization = StrictExternalWorkHostRuntimeMaterialization(
        build_context=resolved_build_context,
        environment=resolved_env,
        composition=serving_composition,
    )
    for agent_id in registry.list_agent_ids():
        agent = registry.get(agent_id)
        if isinstance(agent, ExternalContractorAdapterAgent):
            agent.inject_strict_external_work_host_runtime_materialization(materialization)


def _materialize_registry_projection_from_registry(
    bundle: RegistryProjectionInputBundle,
    registry: AgentRegistry,
) -> MaterializedRegistryProjection:
    expected_ids = _expected_contract_ids(bundle)
    registered_ids = tuple(sorted(registry.list_agent_ids()))
    if registered_ids != expected_ids:
        raise RegistryProjectionError(f"registry agent ids {registered_ids!r} do not match roster {expected_ids!r}")
    revision = bundle.runtime_revision
    roster = bundle.effective_roster
    wiring_digest = _registry_factory_wiring_digest(bundle)
    seed = RegistryProjectionEvidence(
        runtime_revision_id=revision.runtime_revision_id,
        application_id=roster.application_id,
        application_environment_id=roster.application_environment_id,
        application_release_id=revision.application_release_id,
        effective_roster_revision_id=roster.effective_roster_revision_id or "",
        materialized_runtime_lock_id=revision.materialized_runtime_lock_id,
        materialized_runtime_lock_digest=revision.materialized_runtime_lock_digest,
        runtime_graph_digest=revision.runtime_graph_digest,
        materialization_artifact_digest=bundle.materialization_artifact_digest,
        registry_factory_wiring_digest=wiring_digest,
        registered_agent_ids=registered_ids,
        readiness_token="projection-seed",
    )
    readiness_token = f"projection-ready:{revision.runtime_revision_id}:{content_digest_for_model(seed)}"
    evidence = seed.model_copy(update={"readiness_token": readiness_token})
    composition = bundle.composition or composition_for_factory_context(
        bundle.build_context,
    )
    harness_snapshot = resolve_registry_snapshot(
        composition,
        agent_registry=registry,
    )
    return MaterializedRegistryProjection(
        evidence=evidence,
        agent_registry=freeze_agent_registry(registry),
        harness_snapshot=harness_snapshot,
    )


def reproject_registry_with_strict_sanctioned_external_work(
    bundle: RegistryProjectionInputBundle,
    delegate_resolver: RuntimeAgentFactoryResolver,
    *,
    host_runtime: GovernedContractorHostRuntimeComposition,
    manifest: ApplicationManifest,
    environment: ApplicationEnvironmentProfile | None = None,
) -> MaterializedRegistryProjection:
    """Materialize one authoritative registry using host-injected AC3 factory only."""
    decorated = build_strict_sanctioned_external_work_runtime_agent_factory_resolver(
        bundle,
        delegate_resolver,
        host_runtime=host_runtime,
        manifest=manifest,
        environment=environment,
    )
    reprojection_bundle = RegistryProjectionInputBundle(
        runtime_revision=bundle.runtime_revision,
        effective_roster=bundle.effective_roster,
        manifest=bundle.manifest,
        build_context=bundle.build_context,
        composition=bundle.composition,
        factory_resolver=decorated,
        builders=None,
        materialization_artifact_digest=bundle.materialization_artifact_digest,
        roster_contract_authority=bundle.roster_contract_authority,
    )
    _validate_revision_bundle(reprojection_bundle)
    try:
        registry = build_application_registry(
            reprojection_bundle.manifest,
            reprojection_bundle.build_context,
            builders=None,
            effective_roster=reprojection_bundle.effective_roster,
            runtime_revision=reprojection_bundle.runtime_revision,
            factory_resolver=reprojection_bundle.factory_resolver,
            composition=reprojection_bundle.composition,
            roster_contract_authority=reprojection_bundle.roster_contract_authority,
        )
    except RuntimeAgentFactoryResolutionError as exc:
        raise RegistryProjectionError(str(exc)) from exc
    _bind_strict_external_work_serving_runtime_composition(
        registry,
        build_context=reprojection_bundle.build_context,
        environment=environment,
        host_composition=reprojection_bundle.composition,
    )
    return _materialize_registry_projection_from_registry(reprojection_bundle, registry)


__all__ = [
    "build_strict_sanctioned_external_work_runtime_agent_factory_resolver",
    "reproject_registry_with_strict_sanctioned_external_work",
]
