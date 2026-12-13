# © Artur Czarnecki. All rights reserved.

"""AFS-W3-22-P7: the registry built or rebuilt on the projection path is clamped by the pinned profiles."""

from __future__ import annotations

import pytest
from intergrax.agent_distribution.binding import AgentBindingFactoryReference
from intergrax.agent_distribution.roster import EffectiveRoster, EffectiveRosterEntry
from intergrax.agent_distribution.runtime_revision import (
    MaterializationTopology,
    RuntimeRevision,
    RuntimeRevisionState,
)
from intergrax.applications._shared.agent_runtime_governance_wiring import (
    capability_grants_from_application_manifest,
)
from intergrax.applications._shared.registry_projection import (
    RegistryProjectionInputBundle,
    build_registry_projection,
    registry_projection_input_semantic_fingerprint,
)
from intergrax.applications._shared.registry_projection_descriptor import (
    BuildContextDescriptorSnapshot,
)
from intergrax.applications._shared.runtime_agent_factory_resolver import (
    InMemoryRuntimeAgentFactoryResolver,
)
from intergrax.applications.contracts.build_context import ApplicationBuildContext
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.environment_profile.bundles import CapabilityBundle, HostMeta
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.skills.registry.profile import SkillProfile
from intergrax.tools.registry.profile import ToolProfile

from local_indexer.local_indexer_agent import LocalIndexerAgent

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_APP = "app_p7"
_ENV = "env-p7"
_INGEST = "rag.ingest_document"
_DIGEST = "sha256:" + ("a" * 64)
_ARTIFACT = "sha256:" + ("d" * 64)
_REF = AgentBindingFactoryReference(builder_key="local_indexer")


def _factory(_ctx: ApplicationBuildContext, _binding: AgentBinding) -> LocalIndexerAgent:
    return LocalIndexerAgent()


def _manifest() -> ApplicationManifest:
    return ApplicationManifest.lab(
        app_id=_APP,
        name="P7",
        agents=[AgentBinding.mount(LocalIndexerAgent, contract_id="local_indexer", factory=_factory)],
    )


def _context(
    manifest: ApplicationManifest,
    *,
    tool_profile: ToolProfile | None,
    skill_profile: SkillProfile | None = None,
) -> ApplicationBuildContext:
    if tool_profile is None:
        return ApplicationBuildContext.for_manifest(manifest)
    environment = ApplicationEnvironmentProfile(
        meta=HostMeta(profile_id=_ENV),
        capabilities=CapabilityBundle(
            tools=tool_profile,
            skills=skill_profile or SkillProfile(enabled_bundles=["local"]),
        ),
    )
    return ApplicationBuildContext(manifest=manifest, environment=environment)


def _bundle(ctx: ApplicationBuildContext) -> RegistryProjectionInputBundle:
    entry = EffectiveRosterEntry(
        logical_agent_id="local_indexer",
        installation_slot_id="slot-local_indexer",
        package_digest=_DIGEST,
        distribution_package_id="pkg-local_indexer",
        effective_enablement=True,
        effective_default_agent=True,
        factory_reference=_REF,
        manifest_origin_ref="manifest:agents/local_indexer",
    )
    roster = EffectiveRoster(
        application_id=_APP,
        application_environment_id=_ENV,
        manifest_release_id="rel-1",
        entries=(entry,),
    ).with_revision_id()
    revision = RuntimeRevision(
        runtime_revision_id="rev-p7",
        application_id=_APP,
        application_environment_id=_ENV,
        application_release_id="rel-1",
        platform_version="0.1.0",
        effective_roster_revision_id=roster.effective_roster_revision_id,
        installed_agent_package_digests=(_DIGEST,),
        materialized_runtime_lock_id="lock-1",
        materialized_runtime_lock_digest="sha256:" + ("b" * 64),
        runtime_graph_digest="sha256:" + ("c" * 64),
        materialization_artifact_digest=_ARTIFACT,
        materialization_topology=MaterializationTopology.VENV_BUNDLE,
        revision_state=RuntimeRevisionState.VALIDATED,
    )
    resolver = InMemoryRuntimeAgentFactoryResolver()
    resolver.register(package_digest=_DIGEST, factory_reference=_REF, factory=_factory)
    return RegistryProjectionInputBundle(
        runtime_revision=revision,
        effective_roster=roster,
        manifest=ctx.manifest,
        build_context=ctx,
        factory_resolver=resolver,
        builders=None,
        materialization_artifact_digest=_ARTIFACT,
    )


def _tool_ids(ctx: ApplicationBuildContext) -> frozenset[str]:
    projection = build_registry_projection(_bundle(ctx))
    grants = capability_grants_from_application_manifest(
        ctx.manifest,
        tenant_id="tenant-a",
        agent_registry=projection.agent_registry,
    )
    return grants[0].allowed_tool_ids


def _rehydrated(ctx: ApplicationBuildContext) -> ApplicationBuildContext:
    snapshot = BuildContextDescriptorSnapshot.from_build_context(ctx)
    restored = BuildContextDescriptorSnapshot.model_validate_json(snapshot.model_dump_json())
    return restored.to_build_context(ctx.manifest)


_PROFILE = ToolProfile(enabled=[_INGEST])


def test_direct_projection_grants_declared_tool() -> None:
    assert _tool_ids(_context(_manifest(), tool_profile=_PROFILE)) == frozenset({_INGEST})


def test_rehydrated_projection_grants_declared_tool() -> None:
    ctx = _context(_manifest(), tool_profile=_PROFILE)
    assert _tool_ids(_rehydrated(ctx)) == frozenset({_INGEST})


def test_rehydrated_context_keeps_projection_fingerprint() -> None:
    ctx = _context(_manifest(), tool_profile=_PROFILE)
    assert registry_projection_input_semantic_fingerprint(
        _bundle(_rehydrated(ctx)),
    ) == registry_projection_input_semantic_fingerprint(_bundle(ctx))


def test_profile_excluding_the_tool_gives_no_grant() -> None:
    ctx = _context(_manifest(), tool_profile=ToolProfile(enabled=["rag.retrieve"]))
    with pytest.raises(Exception, match="exceed host ToolProfile"):
        _tool_ids(ctx)
    with pytest.raises(Exception, match="exceed host ToolProfile"):
        _tool_ids(_rehydrated(ctx))


def test_no_profile_gives_empty_grant() -> None:
    ctx = _context(_manifest(), tool_profile=None)
    assert _tool_ids(ctx) == frozenset()
    assert _tool_ids(_rehydrated(ctx)) == frozenset()
