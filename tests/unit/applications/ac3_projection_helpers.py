# © Artur Czarnecki. All rights reserved.

"""Test helpers for AC-3 revision-bound registry projection."""

from __future__ import annotations

from intergrax.agent_distribution.binding import AgentBindingFactoryReference
from intergrax.agent_distribution.roster import EffectiveRoster, EffectiveRosterEntry
from intergrax.agent_distribution.runtime_revision import (
    MaterializationTopology,
    RuntimeRevision,
    RuntimeRevisionState,
)
from intergrax.applications._shared.registry_projection import (
    MaterializedRegistryProjection,
    RegistryProjectionInputBundle,
    build_registry_projection,
)
from intergrax.applications._shared.runtime_agent_factory_resolver import (
    InMemoryRuntimeAgentFactoryResolver,
    RuntimeAgentFactoryResolutionError,
)
from intergrax.applications._shared.wiring import (
    BuilderMap,
    _index_manifest_bindings,
    _resolve_manifest_binding_for_entry,
    factory_reference_for_roster_entry,
)
from intergrax.applications.contracts.agent_ref import qualname_for_callable
from intergrax.applications.contracts.build_context import ApplicationBuildContext
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.utils import attribute_access
from intergrax.utils.attribute_access import optional

_TEST_DIGEST = "sha256:" + ("a" * 64)
_TEST_ROSTER_DIGEST = "sha256:" + ("e" * 64)
_TEST_LOCK_ID = "lock-1"
_TEST_LOCK_DIGEST = "sha256:" + ("b" * 64)
_TEST_GRAPH_DIGEST = "sha256:" + ("c" * 64)
_TEST_ARTIFACT = "sha256:" + ("d" * 64)
_TEST_RELEASE = "test-release-1"


def _binding_stem(binding: AgentBinding) -> str:
    if binding.contract_id is not None:
        return binding.contract_id
    import_path = binding.import_path or ""
    stem = import_path.rsplit(".", 1)[-1]
    if stem.endswith("Agent") and len(stem) > 5:
        return stem[:-5].lower()
    return stem.lower()


def _roster_entry_from_binding(
    binding: AgentBinding,
    *,
    package_digest: str = _TEST_DIGEST,
) -> EffectiveRosterEntry:
    contract_id = binding.contract_id
    import_path = binding.import_path
    if contract_id is not None:
        logical_id = contract_id
    elif import_path is not None:
        logical_id = import_path.rsplit(".", 1)[0].rsplit(".", 1)[-1]
    else:
        logical_id = "agent"
    manifest_ref = f"manifest:agents/{logical_id}"
    return EffectiveRosterEntry(
        logical_agent_id=logical_id,
        installation_slot_id=f"slot-{logical_id}",
        package_digest=package_digest,
        distribution_package_id=f"pkg-{logical_id}",
        effective_enablement=binding.enabled,
        effective_default_agent=binding.default,
        manifest_origin_ref=manifest_ref,
    )


def _factory_for_binding(
    binding: AgentBinding,
    builders: BuilderMap | None,
) -> object:
    if binding.factory is not None:
        return binding.factory
    if builders is not None and binding.agent_type is not None:
        factory = builders.get(binding.agent_type)
        if factory is not None:
            return factory
    raise ValueError(f"missing factory for binding {binding.display_name()}")


def _resolver_for_bindings(
    manifest: ApplicationManifest,
    entries: tuple[EffectiveRosterEntry, ...],
    *,
    package_digest: str = _TEST_DIGEST,
    builders: BuilderMap | None = None,
) -> InMemoryRuntimeAgentFactoryResolver:
    manifest_bindings = _index_manifest_bindings(manifest)
    resolver = InMemoryRuntimeAgentFactoryResolver()
    for entry in entries:
        if not entry.effective_enablement:
            continue
        binding = _resolve_manifest_binding_for_entry(entry, manifest_bindings)
        if binding is None:
            raise ValueError(f"missing manifest binding for roster entry {entry.logical_agent_id!r}")
        factory = _factory_for_binding(binding, builders)
        try:
            factory_ref = factory_reference_for_roster_entry(entry, manifest_bindings)
        except RuntimeAgentFactoryResolutionError:
            if binding.builder_key is not None:
                factory_ref = AgentBindingFactoryReference(builder_key=binding.builder_key)
            elif binding.factory_path is not None:
                factory_ref = AgentBindingFactoryReference(factory_path=binding.factory_path)
            elif builders is not None and binding.agent_type in builders:
                factory_ref = AgentBindingFactoryReference(
                    builder_key=binding.agent_type.__name__.lower().replace("agent", "")
                )
            else:
                raise
        resolver.register(
            package_digest=package_digest,
            factory_reference=factory_ref,
            factory=factory,
        )
    return resolver


def _manifest_with_builder_factories(
    manifest: ApplicationManifest,
    builders: BuilderMap | None,
) -> ApplicationManifest:
    if builders is None:
        return manifest
    agents: list[AgentBinding] = []
    for binding in manifest.agents:
        if binding.factory is None and binding.agent_type is not None:
            factory = builders.get(binding.agent_type)
            if factory is not None:
                agents.append(
                    binding.model_copy(
                        update={
                            "factory": factory,
                            "factory_path": qualname_for_callable(factory),
                        }
                    )
                )
                continue
        agents.append(binding)
    return manifest.model_copy(update={"agents": agents})


def _manifest_with_contract_ids(manifest: ApplicationManifest) -> ApplicationManifest:
    agents: list[AgentBinding] = []
    for binding in manifest.agents:
        if binding.contract_id is not None:
            agents.append(binding)
            continue
        class_contract = attribute_access.optional(binding.agent_type, "contract_id", None)
        if isinstance(class_contract, str) and class_contract.strip():
            agents.append(binding.model_copy(update={"contract_id": class_contract.strip()}))
            continue
        import_path = binding.import_path
        if import_path is None:
            agents.append(binding)
            continue
        stem = import_path.rsplit(".", 1)[-1]
        if stem.endswith("Agent") and len(stem) > 5:
            stem = stem[:-5].lower()
        agents.append(binding.model_copy(update={"contract_id": stem}))
    return manifest.model_copy(update={"agents": agents})


def build_test_registry_projection(
    manifest: ApplicationManifest,
    environment: ApplicationEnvironmentProfile,
    *,
    enabled_bindings: tuple[AgentBinding, ...] | None = None,
    enabled_contract_stems: frozenset[str] | None = None,
    builders: BuilderMap | None = None,
    revision_id: str = "test-runtime-revision",
    release_id: str = _TEST_RELEASE,
    package_digest: str = _TEST_DIGEST,
    artifact_digest: str = _TEST_ARTIFACT,
    settings: object | None = None,
    agent_contract_authority: object | None = None,
) -> MaterializedRegistryProjection:
    """Build a revision-bound projection for harness/factory integration tests."""
    import pytest

    patcher: pytest.MonkeyPatch | None = None
    if settings is not None:
        from testing_support.mcp_ac3_strict_product_memory_test_wiring import (
            apply_strict_product_memory_test_patches,
        )

        patcher = pytest.MonkeyPatch()
        apply_strict_product_memory_test_patches(patcher)
    try:
        bundle = build_test_registry_projection_bundle(
            manifest,
            environment,
            enabled_bindings=enabled_bindings,
            enabled_contract_stems=enabled_contract_stems,
            builders=builders,
            revision_id=revision_id,
            release_id=release_id,
            package_digest=package_digest,
            artifact_digest=artifact_digest,
            settings=settings,
            agent_contract_authority=agent_contract_authority,
        )
        return build_registry_projection(bundle)
    finally:
        if patcher is not None:
            patcher.undo()


def _ac3_test_tenant_id(settings: object) -> str:
    host_tenant_id = optional(settings, "host_tenant_id", None)
    if isinstance(host_tenant_id, str) and host_tenant_id.strip():
        return host_tenant_id.strip()
    api_keys_map = optional(settings, "api_keys_map", None)
    if isinstance(api_keys_map, dict) and api_keys_map:
        identity = next(iter(api_keys_map.values()))
        tenant_id = optional(identity, "tenant_id", None)
        if isinstance(tenant_id, str) and tenant_id.strip():
            return tenant_id.strip()
    return "ac3-projection-test-tenant"


def build_test_registry_projection_bundle(
    manifest: ApplicationManifest,
    environment: ApplicationEnvironmentProfile,
    *,
    enabled_bindings: tuple[AgentBinding, ...] | None = None,
    enabled_contract_stems: frozenset[str] | None = None,
    builders: BuilderMap | None = None,
    revision_id: str = "test-runtime-revision",
    release_id: str = _TEST_RELEASE,
    package_digest: str = _TEST_DIGEST,
    artifact_digest: str = _TEST_ARTIFACT,
    settings: object | None = None,
    agent_contract_authority: object | None = None,
) -> RegistryProjectionInputBundle:
    """Build frozen AP-10 projection inputs for lifecycle activation tests."""
    manifest = _manifest_with_contract_ids(manifest)
    manifest = _manifest_with_builder_factories(manifest, builders)
    bindings = enabled_bindings or tuple(manifest.enabled_agents())
    if enabled_contract_stems is not None:
        bindings = tuple(
            binding for binding in bindings if (binding.contract_id or _binding_stem(binding)) in enabled_contract_stems
        )
    entries = tuple(_roster_entry_from_binding(binding, package_digest=package_digest) for binding in bindings)
    roster = EffectiveRoster(
        application_id=manifest.app_id,
        application_environment_id=environment.profile_id,
        manifest_release_id=release_id,
        entries=entries,
    ).with_revision_id()
    revision = RuntimeRevision(
        runtime_revision_id=revision_id,
        application_id=manifest.app_id,
        application_environment_id=environment.profile_id,
        application_release_id=release_id,
        platform_version="0.1.0",
        effective_roster_revision_id=roster.effective_roster_revision_id or _TEST_ROSTER_DIGEST,
        installed_agent_package_digests=(package_digest,),
        materialized_runtime_lock_id=_TEST_LOCK_ID,
        materialized_runtime_lock_digest=_TEST_LOCK_DIGEST,
        runtime_graph_digest=_TEST_GRAPH_DIGEST,
        materialization_artifact_digest=artifact_digest,
        materialization_topology=MaterializationTopology.VENV_BUNDLE,
        revision_state=RuntimeRevisionState.CANDIDATE,
        activated_at=None,
    )
    ctx = ApplicationBuildContext.for_manifest(manifest)
    if settings is not None:
        from intergrax.applications._shared.environment_wiring import wire_application_environment
        from intergrax.applications._shared.roster_agent_contract_authority import (
            materialize_manifest_contract_authority_lab_compat,
        )

        resolved_authority = agent_contract_authority
        if resolved_authority is None:
            resolved_authority = materialize_manifest_contract_authority_lab_compat(manifest)
        ctx = wire_application_environment(
            manifest,
            environment,
            settings=settings,
            tenant_id=_ac3_test_tenant_id(settings),
            agent_contract_authority=resolved_authority,
        ).build_context
    return RegistryProjectionInputBundle(
        runtime_revision=revision,
        effective_roster=roster,
        manifest=manifest,
        build_context=ctx,
        factory_resolver=_resolver_for_bindings(
            manifest,
            entries,
            package_digest=package_digest,
            builders=builders,
        ),
        builders=builders,
        materialization_artifact_digest=artifact_digest,
    )
