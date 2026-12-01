# © Artur Czarnecki. All rights reserved.

"""Revision-bound registry reprojection with host-sanctioned AC3 factory (R2-F02)."""

from __future__ import annotations

from intergrax.applications._shared.host_overriding_runtime_agent_factory_resolver import (
    HostOverridingRuntimeAgentFactoryResolver,
    HostRuntimeAgentFactoryOverride,
)
from intergrax.applications._shared.registry_projection import (
    MaterializedRegistryProjection,
    RegistryProjectionInputBundle,
    build_registry_projection,
)
from intergrax.applications._shared.runtime_agent_factory_resolver import (
    RuntimeAgentFactoryResolver,
    _factory_key,
)
from intergrax.applications._shared.wiring import (
    _index_manifest_bindings,
    binding_from_roster_entry,
    factory_reference_for_roster_entry,
)
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.manifest import ApplicationManifest
from intergrax.contracts.runtime_policy_bundle import ImmutableRuntimePolicyBundle

from governed_contractor_application.host.governed_contractor_host_runtime_composition import (
    GovernedContractorHostRuntimeComposition,
)
from governed_contractor_application.host.strict_external_work_authoritative_factory_injection import (
    StrictExternalWorkHostAgentInjection,
    build_strict_external_work_authoritative_factory_wrapper,
    rebind_strict_external_work_serving_runtime_materialization,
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
    immutable_policy_bundle: ImmutableRuntimePolicyBundle | None = None,
) -> HostOverridingRuntimeAgentFactoryResolver:
    if not host_runtime.require_sanctioned_external_work_mutations:
        raise ValueError(
            "strict sanctioned external work resolver requires require_sanctioned_external_work_mutations",
        )
    injection = strict_external_work_host_agent_injection_from_runtime(host_runtime)
    if environment is not None or immutable_policy_bundle is not None:
        injection = StrictExternalWorkHostAgentInjection(
            external_work=injection.external_work,
            authorization_boundary=injection.authorization_boundary,
            sanctioned_operation_port=injection.sanctioned_operation_port,
            require_sanctioned_external_work_mutations=True,
            environment=environment,
            immutable_policy_bundle=immutable_policy_bundle,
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


def reproject_registry_with_strict_sanctioned_external_work(
    bundle: RegistryProjectionInputBundle,
    delegate_resolver: RuntimeAgentFactoryResolver,
    *,
    host_runtime: GovernedContractorHostRuntimeComposition,
    manifest: ApplicationManifest,
    environment: ApplicationEnvironmentProfile | None = None,
    immutable_policy_bundle: ImmutableRuntimePolicyBundle | None = None,
) -> MaterializedRegistryProjection:
    """Materialize one authoritative registry using host-injected AC3 factory only."""
    decorated = build_strict_sanctioned_external_work_runtime_agent_factory_resolver(
        bundle,
        delegate_resolver,
        host_runtime=host_runtime,
        manifest=manifest,
        environment=environment,
        immutable_policy_bundle=immutable_policy_bundle,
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
    projection = build_registry_projection(reprojection_bundle)
    serving_injection = strict_external_work_host_agent_injection_from_runtime(host_runtime)
    if environment is not None or immutable_policy_bundle is not None:
        serving_injection = StrictExternalWorkHostAgentInjection(
            external_work=serving_injection.external_work,
            authorization_boundary=serving_injection.authorization_boundary,
            sanctioned_operation_port=serving_injection.sanctioned_operation_port,
            require_sanctioned_external_work_mutations=True,
            environment=environment,
            immutable_policy_bundle=immutable_policy_bundle,
        )
    rebind_strict_external_work_serving_runtime_materialization(
        agent_registry=projection.agent_registry,
        build_context=reprojection_bundle.build_context,
        injection=serving_injection,
        composition=reprojection_bundle.composition,
    )
    return projection


__all__ = [
    "build_strict_sanctioned_external_work_runtime_agent_factory_resolver",
    "reproject_registry_with_strict_sanctioned_external_work",
]
