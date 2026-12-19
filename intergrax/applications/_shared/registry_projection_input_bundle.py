# © Artur Czarnecki. All rights reserved.

"""REFERENCE / DEMO / TEST ONLY projection input synthesis (AC-3).

**Not production authority.** Builds synthetic ``EffectiveRoster``, lock/revision
digests, and ``InMemoryRuntimeAgentFactoryResolver`` instances from manifest-local
data for explicit reference lifecycle proofs.

Production revision-bound startup must use
``production_registry_projection_input_bundle.build_production_registry_projection_input_bundle_for_revision``
with canonical lifecycle stores and ``VenvBundleRuntimeAgentFactoryResolver``.
"""

from __future__ import annotations

from collections.abc import Mapping

from intergrax.agent_distribution.admin_models import ActivateRuntimeRevisionRequest
from intergrax.agent_distribution.binding import AgentBindingFactoryReference
from intergrax.agent_distribution.roster import EffectiveRoster, EffectiveRosterEntry
from intergrax.agent_distribution.runtime_revision import (
    MaterializationTopology,
    RuntimeRevision,
    RuntimeRevisionState,
)
from intergrax.applications._shared.reference_package_release import (
    BuiltReferencePackage,
    reference_installation_id,
)
from intergrax.applications._shared.reference_runtime_materialization import (
    build_reference_runtime_identity_digests,
)
from intergrax.applications._shared.registry_projection import (
    RegistryProjectionInputBundle,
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
from intergrax.applications.contracts.environment_profile import (
    ApplicationEnvironmentProfile,
)
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.contracts.canonical_payload_hash import stable_payload_hash
from intergrax.core.distribution import normalize_distribution_package_name
from intergrax.memory.contracts.provider_admission_evidence import MemoryProviderAdmissionEvidenceContext
from intergrax.utils import attribute_access

_REFERENCE_ROSTER_DIGEST = "sha256:" + ("e" * 64)
_REFERENCE_RELEASE = "reference-release-1"
_REFERENCE_ARTIFACT_LOCATOR = "reference://process-local/venv-bundle"


def reference_artifact_locator_for_revision(runtime_revision_id: str) -> str:
    """Deterministic process-local artifact locator for reference lifecycle activation."""
    return f"{_REFERENCE_ARTIFACT_LOCATOR}/{runtime_revision_id}"


def _binding_stem(binding: AgentBinding) -> str:
    if binding.contract_id is not None:
        return binding.contract_id
    import_path = binding.import_path or ""
    stem = import_path.rsplit(".", 1)[-1]
    if stem.endswith("Agent") and len(stem) > 5:
        return stem[:-5].lower()
    return stem.lower()


def _logical_agent_id(binding: AgentBinding) -> str:
    if binding.contract_id is not None:
        return binding.contract_id
    if binding.import_path is not None:
        return binding.import_path.rsplit(".", 1)[0].rsplit(".", 1)[-1]
    return "agent"


def _distribution_package_id(logical_id: str) -> str:
    """Normalized exactly as ``AgentPackageIdentity`` stores it."""
    return normalize_distribution_package_name(f"pkg-{logical_id}")


def _reference_package_digests(
    manifest: ApplicationManifest,
    bindings: tuple[AgentBinding, ...],
) -> dict[str, str]:
    """Content-derived package digests: each reference package is identified by its AgentContract."""
    from intergrax.applications._shared.strict_product_manifest_ci_gates import (
        manifest_ci_contract_authority,
    )

    authority = manifest_ci_contract_authority(manifest.model_copy(update={"agents": list(bindings)}))
    digests: dict[str, str] = {}
    for binding in bindings:
        logical_id = _logical_agent_id(binding)
        payload: dict[str, object] = {"distribution_package_id": _distribution_package_id(logical_id)}
        # Disabled bindings publish no contract authority, so their identity carries no contract.
        if binding.enabled:
            payload["contract"] = authority.contract_for_binding(binding).model_dump(mode="json")
        digests[logical_id] = stable_payload_hash(payload)
    return digests


def _roster_entry_from_binding(
    binding: AgentBinding,
    *,
    package_digests: Mapping[str, str],
    installation_ids: Mapping[str, str],
) -> EffectiveRosterEntry:
    logical_id = _logical_agent_id(binding)
    manifest_ref = f"manifest:agents/{logical_id}"
    return EffectiveRosterEntry(
        logical_agent_id=logical_id,
        installation_slot_id=f"slot-{logical_id}",
        package_digest=package_digests[logical_id],
        distribution_package_id=_distribution_package_id(logical_id),
        active_installation_id=installation_ids.get(logical_id),
        effective_enablement=binding.enabled,
        effective_default_agent=binding.default,
        manifest_origin_ref=manifest_ref,
    )


def _reference_materialization_digest(entries: tuple[EffectiveRosterEntry, ...]) -> str:
    """Content identity of the process-local bundle: the enabled packages it is composed of."""
    return stable_payload_hash(
        {
            "packages": sorted(
                [entry.distribution_package_id, entry.package_digest] for entry in entries if entry.effective_enablement
            )
        }
    )


def _factory_for_binding(binding: AgentBinding, builders: BuilderMap | None) -> object:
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
            package_digest=entry.package_digest,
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


def build_reference_registry_projection_input_bundle(
    manifest: ApplicationManifest,
    environment: ApplicationEnvironmentProfile,
    *,
    enabled_bindings: tuple[AgentBinding, ...] | None = None,
    enabled_contract_stems: frozenset[str] | None = None,
    builders: BuilderMap | None = None,
    runtime_revision_id: str = "reference-runtime-revision",
    application_release_id: str = _REFERENCE_RELEASE,
    package_digest: str | None = None,
    materialization_artifact_digest: str | None = None,
    reference_packages: Mapping[str, BuiltReferencePackage] | None = None,
    settings: object | None = None,
    tenant_id: str | None = None,
    memory_admission_evidence: MemoryProviderAdmissionEvidenceContext | None = None,
) -> RegistryProjectionInputBundle:
    """Build frozen AP-10 projection inputs for explicit reference deploy/activate.

    ``reference_packages`` (built artifacts keyed by logical agent id) pins each roster entry to the
    artifact byte digest and to the installation id ``install_reference_packages`` writes. It claims
    no trust: admission still requires that installation and its trust record.
    """
    manifest = _manifest_with_contract_ids(manifest)
    manifest = _manifest_with_builder_factories(manifest, builders)
    bindings = enabled_bindings or tuple(manifest.enabled_agents())
    if enabled_contract_stems is not None:
        bindings = tuple(
            binding for binding in bindings if (binding.contract_id or _binding_stem(binding)) in enabled_contract_stems
        )
    installation_ids: dict[str, str] = {}
    if reference_packages is not None:
        if package_digest is not None:
            raise ValueError("package_digest and reference_packages are mutually exclusive")
        package_digests: dict[str, str] = {}
        for binding in bindings:
            logical_id = _logical_agent_id(binding)
            package = reference_packages.get(logical_id)
            if package is None:
                raise ValueError(f"no reference package for roster agent {logical_id!r}")
            package_digests[logical_id] = package.identity.package_digest
            installation_ids[logical_id] = reference_installation_id(environment.profile_id, package.identity)
    elif package_digest is None:
        package_digests = _reference_package_digests(manifest, bindings)
    else:
        package_digests = {_logical_agent_id(binding): package_digest for binding in bindings}
    entries = tuple(
        _roster_entry_from_binding(binding, package_digests=package_digests, installation_ids=installation_ids)
        for binding in bindings
    )
    roster = EffectiveRoster(
        application_id=manifest.app_id,
        application_environment_id=environment.profile_id,
        manifest_release_id=application_release_id,
        entries=entries,
    ).with_revision_id()
    artifact_digest = materialization_artifact_digest or _reference_materialization_digest(entries)
    identity = build_reference_runtime_identity_digests(roster)
    installed_digests = tuple(entry.package_digest for entry in roster.entries if entry.effective_enablement)
    revision = RuntimeRevision(
        runtime_revision_id=runtime_revision_id,
        application_id=manifest.app_id,
        application_environment_id=environment.profile_id,
        application_release_id=application_release_id,
        platform_version="0.1.0",
        effective_roster_revision_id=roster.effective_roster_revision_id or _REFERENCE_ROSTER_DIGEST,
        installed_agent_package_digests=installed_digests,
        materialized_runtime_lock_id=identity.materialized_runtime_lock_id,
        materialized_runtime_lock_digest=identity.materialized_runtime_lock_digest,
        runtime_graph_digest=identity.runtime_graph_digest,
        materialization_artifact_digest=artifact_digest,
        materialization_topology=MaterializationTopology.VENV_BUNDLE,
        revision_state=RuntimeRevisionState.CANDIDATE,
        activated_at=None,
    )
    ctx = ApplicationBuildContext.for_manifest(manifest)
    if settings is not None:
        from intergrax.applications._shared.environment_wiring import (
            wire_application_environment,
        )
        from intergrax.applications._shared.strict_product_manifest_ci_gates import (
            manifest_ci_contract_authority,
        )

        wiring = wire_application_environment(
            manifest,
            environment,
            settings=settings,
            tenant_id=tenant_id,
            agent_contract_authority=manifest_ci_contract_authority(manifest),
            memory_admission_evidence=memory_admission_evidence,
        )
        composition = wiring.composition
        ctx = composition.factory_context
    else:
        composition = None
    return RegistryProjectionInputBundle(
        runtime_revision=revision,
        effective_roster=roster,
        manifest=manifest,
        build_context=ctx,
        composition=composition,
        factory_resolver=_resolver_for_bindings(
            manifest,
            entries,
            builders=builders,
        ),
        builders=builders,
        materialization_artifact_digest=artifact_digest,
    )


def reference_admission_mutation_id(runtime_revision_id: str) -> str:
    """Explicit caller-stable mutation identity for reference revision admission."""
    normalized = runtime_revision_id.strip()
    if not normalized:
        raise ValueError("runtime_revision_id must be non-empty")
    return f"reference-admit:{normalized}"


def build_reference_activation_request(
    projection_input: RegistryProjectionInputBundle,
    *,
    expected_serving_pointer_revision: int = 0,
    expected_prior_traffic_revision_id: str | None = None,
) -> ActivateRuntimeRevisionRequest:
    """Canonical activation request aligned with one reference projection input bundle."""
    revision_id = projection_input.runtime_revision.runtime_revision_id
    artifact_digest = projection_input.materialization_artifact_digest
    if artifact_digest is None:
        raise ValueError("projection input requires materialization_artifact_digest")
    return ActivateRuntimeRevisionRequest(
        mutation_id=f"reference-activate:{revision_id}",
        runtime_revision_id=revision_id,
        artifact_locator=reference_artifact_locator_for_revision(revision_id),
        expected_artifact_digest=artifact_digest,
        expected_serving_pointer_revision=expected_serving_pointer_revision,
        expected_prior_traffic_revision_id=expected_prior_traffic_revision_id,
    )


__all__ = [
    "build_reference_activation_request",
    "build_reference_registry_projection_input_bundle",
    "reference_admission_mutation_id",
    "reference_artifact_locator_for_revision",
]
