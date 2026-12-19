# © Artur Czarnecki. All rights reserved.

"""Negative tests for the SKILL-X independent review findings D1-D7 and D9 (ECS-S5-34)."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
from intergrax.context.bootstrap import materialize_context_plugin_registry
from intergrax.contracts.execution_identity import (
    ExecutionId,
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    reset_active_execution_identity,
)
from intergrax.contracts.lifecycle_handoff.ack import DomainLifecycleHandoffDisposition
from intergrax.llm.messages import ChatMessage
from intergrax.prompts.registry.yaml_registry import YamlPromptRegistry
from intergrax.runtime.nexus.context.context_engine import DefaultNexusContextEngine
from intergrax.runtime.nexus.context.iterative_tool_context_assembly import (
    assemble_iterative_tool_planner_messages,
)
from intergrax.runtime.nexus.context.runtime_state_handle_bridge import (
    extract_provider_metadata_from_runtime_state,
)
from intergrax.runtime.nexus.tools.plan_context_invocation import _accept_skill_prompt_instructions
from intergrax.runtime.nexus.tools.tool_selection import SkillPackSelectionStrategy, ToolSelectionContext
from intergrax.runtime.policy.policy_bundle import RuntimePolicyBundle
from intergrax.runtime.security.security_audit_trail import SecurityAuditTrail
from intergrax.skills.catalog import SkillPackageResolution
from intergrax.skills.contracts.skill_runtime_binding_metadata import SkillRuntimeBindingMetadata
from intergrax.skills.core.contracts import SkillManifest
from intergrax.skills.execution_binding import (
    InMemorySkillExecutionPinningStore,
    bind_resolved_skill_pack,
    resolve_bound_skill_pack,
)
from intergrax.skills.host_lifecycle import (
    SecurityAuditSkillLifecycleEvidence,
    SkillLifecycleOutcome,
)
from intergrax.skills.registry.bootstrap import reset_default_skills_for_tests
from intergrax.skills.registry.catalog import SkillBundleEntry, register_skill_bundle
from intergrax.skills.registry.factory import build_registry_from_profile, enabled_skill_ids_for_profile
from intergrax.skills.registry.profile import SkillProfile
from intergrax.skills.registry.runtime import SkillRegistry
from intergrax.skills.resolver import SkillResolutionError
from intergrax.tools.registry import ToolRegistry
from testing_support.builder import FakeLLMAdapter, build_runtime_state_for_tests
from tests.qualification.pdc_x.d1.test_d1_skill_lifecycle import (
    _HOST,
    _SKILL,
    _installed,
    _Materializer,
    _resolution,
    _upgrade,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_TENANT = "tenant-review"
_PACK = "a.pack"
_BODY = "Always cite the contract clause."


def _prompts(tmp_path: Path) -> YamlPromptRegistry:
    prompt_dir = tmp_path / "demo.prompt"
    prompt_dir.mkdir(parents=True, exist_ok=True)
    (prompt_dir / "1.yaml").write_text(
        f'id: demo.prompt\nversion: 1\nlocales:\n  en:\n    content:\n      system: "{_BODY}"\n'
        "      developer: null\n      user_template: null\n"
        "meta:\n  model_family: generic\n  output_schema_id: test.v1\n  tags: [test]\n",
        encoding="utf-8",
    )
    (prompt_dir / "stable.yaml").write_text("stable: 1\n", encoding="utf-8")
    registry = YamlPromptRegistry(catalog_dir=tmp_path)
    registry.load_all()
    return registry


def _manifest(skill_id: str = _PACK, **kwargs: object) -> SkillManifest:
    return SkillManifest(skill_id=skill_id, version="1.0.0", **{"description": "d", **kwargs})


def _metadata(digest: str, skill_id: str = _PACK) -> SkillRuntimeBindingMetadata:
    return SkillRuntimeBindingMetadata(
        catalog_source_id="catalog.test",
        logical_skill_id=skill_id,
        package_reference=f"pkg://{skill_id}",
        version_label="1.0.0",
        content_digest=digest,
    )


def _bundle(limit: int) -> RuntimePolicyBundle:
    return RuntimePolicyBundle(domain_fragments={"frag.a": {"limit": limit}})


def _pinned(
    *, bound: bool = True, manifest: SkillManifest | None = None
) -> tuple[SkillRegistry, InMemorySkillExecutionPinningStore, ExecutionId]:
    registry = SkillRegistry()
    registry.register(
        manifest or _manifest(policy_fragment_id="frag.a"),
        binding=_metadata("sha256:trusted") if bound else None,
    )
    store = InMemorySkillExecutionPinningStore()
    execution_id = mint_execution_id()
    bind_resolved_skill_pack(
        tenant_id=_TENANT,
        execution_id=execution_id,
        skill_profile=SkillProfile(enabled=[_PACK]),
        skill_registry=registry,
        pinning_store=store,
        host_policy_bundle=_bundle(1),
    )
    return registry, store, execution_id


def _resume(
    registry: SkillRegistry,
    store: InMemorySkillExecutionPinningStore,
    execution_id: ExecutionId,
    *,
    recovery: bool,
    policy: RuntimePolicyBundle | None,
) -> None:
    resolve_bound_skill_pack(
        tenant_id=_TENANT,
        skill_profile=SkillProfile(enabled=[_PACK]),
        skill_registry=registry,
        pinning_store=store,
        execution_id=execution_id,
        skill_execution_recovery_required=recovery,
        host_policy_bundle=policy,
    )


# --- D1: recovery verifies exactly like the non-recovery path


@pytest.mark.parametrize("recovery", [True, False])
def test_d1_changed_policy_fragment_is_rejected(recovery: bool) -> None:
    registry, store, execution_id = _pinned()
    with pytest.raises(SkillResolutionError, match="policy fragment digest mismatch"):
        _resume(registry, store, execution_id, recovery=recovery, policy=_bundle(999))


@pytest.mark.parametrize("recovery", [True, False])
def test_d1_missing_host_policy_bundle_is_rejected(recovery: bool) -> None:
    registry, store, execution_id = _pinned()
    with pytest.raises(SkillResolutionError, match="host policy bundle required"):
        _resume(registry, store, execution_id, recovery=recovery, policy=None)


@pytest.mark.parametrize("recovery", [True, False])
def test_d1_substituted_same_version_package_digest_is_rejected(recovery: bool) -> None:
    registry, store, execution_id = _pinned()
    registry.register_or_replace(_manifest(policy_fragment_id="frag.a"), binding=_metadata("sha256:other"))
    with pytest.raises(SkillResolutionError, match="catalog witness"):
        _resume(registry, store, execution_id, recovery=recovery, policy=_bundle(1))


@pytest.mark.parametrize("recovery", [True, False])
def test_d4_substituted_manifest_of_unbound_skill_is_rejected(recovery: bool) -> None:
    registry, store, execution_id = _pinned(bound=False)
    registry.register_or_replace(_manifest(policy_fragment_id="frag.a", description="substituted"))
    with pytest.raises(SkillResolutionError, match="manifest content mismatch"):
        _resume(registry, store, execution_id, recovery=recovery, policy=_bundle(1))


def test_d4_mixed_bound_and_unbound_pack_fails_closed() -> None:
    registry = SkillRegistry()
    registry.register(_manifest(), binding=_metadata("sha256:trusted"))
    registry.register(_manifest("b.pack"))
    with pytest.raises(SkillResolutionError, match="no runtime binding metadata"):
        bind_resolved_skill_pack(
            tenant_id=_TENANT,
            execution_id=mint_execution_id(),
            skill_profile=SkillProfile(enabled=[_PACK, "b.pack"]),
            skill_registry=registry,
            pinning_store=InMemorySkillExecutionPinningStore(),
        )


# --- D5


def test_d5_empty_tenant_with_pinning_store_fails_closed() -> None:
    registry = SkillRegistry()
    registry.register(_manifest())
    with pytest.raises(SkillResolutionError, match="tenant_id"):
        resolve_bound_skill_pack(
            tenant_id="",
            skill_profile=SkillProfile(enabled=[_PACK]),
            skill_registry=registry,
            pinning_store=InMemorySkillExecutionPinningStore(),
            execution_id=mint_execution_id(),
        )


# --- D2


def test_d2_enabled_does_not_hide_enabled_bundles() -> None:
    reset_default_skills_for_tests()

    def _register(registry: SkillRegistry) -> None:
        registry.register(_manifest("bundle.skill"))

    def _register_other(registry: SkillRegistry) -> None:
        registry.register(_manifest("other.skill"))

    try:
        register_skill_bundle(SkillBundleEntry("bundle", ("bundle.skill",), _register))
        register_skill_bundle(SkillBundleEntry("other", ("other.skill",), _register_other))
        profile = SkillProfile(enabled=["other.skill"], enabled_bundles=["bundle"])

        assert enabled_skill_ids_for_profile(profile) == ["bundle.skill", "other.skill"]
        assert build_registry_from_profile(profile).skill_ids() == ["bundle.skill", "other.skill"]
    finally:
        reset_default_skills_for_tests()


# --- D3: pinned prompt instructions reach the composed prompt


def _selected_state(tmp_path: Path, engine: DefaultNexusContextEngine | None):
    state = build_runtime_state_for_tests(run_id="run-skill-prompt")
    state.context.config.context_engine = engine
    state.context.config.llm_adapter = FakeLLMAdapter()
    registry = SkillRegistry()
    registry.register(_manifest(prompt_instruction_ids=("demo.prompt",)))
    received: list[tuple[str, ...]] = []
    token = bind_active_execution_identity(
        run_id=mint_run_id(), attempt_id=mint_attempt_id(), execution_id=mint_execution_id()
    )
    try:
        SkillPackSelectionStrategy().select_tool_ids(
            ToolSelectionContext(
                registry=ToolRegistry(),
                query="q",
                skill_profile=SkillProfile(enabled=[_PACK]),
                skill_registry=registry,
                skill_pinning_store=InMemorySkillExecutionPinningStore(),
                prompt_registry=_prompts(tmp_path),
                tenant_id=_TENANT,
                skill_prompt_instruction_sink=received.append,
            )
        )
    finally:
        reset_active_execution_identity(token)
    _accept_skill_prompt_instructions(state, received[-1])
    return state


@pytest.mark.asyncio
async def test_d3_pinned_instructions_reach_context_engine_composition(tmp_path: Path) -> None:
    engine = DefaultNexusContextEngine(registry=materialize_context_plugin_registry(["intergrax.builtin"]))
    state = _selected_state(tmp_path, engine)

    assert extract_provider_metadata_from_runtime_state(state)["system_instructions"] == _BODY
    assert state.request.metadata["system_instructions"] == _BODY

    history = [ChatMessage(role="user", content="use tool")]
    planner = await assemble_iterative_tool_planner_messages(state, engine, history)
    assert any(_BODY in message.content for message in planner)

    appended_view = await assemble_iterative_tool_planner_messages(
        state, engine, history, include_skill_instructions=False
    )
    assert not any(_BODY in message.content for message in appended_view)


def test_d3_instructions_without_context_engine_fail_closed(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="context_engine is required"):
        _selected_state(tmp_path, None)


# --- D6 / D7 / D9


def test_d6_enable_waits_for_the_host_lock() -> None:
    lifecycle = _installed(enabled=False)
    worker = threading.Thread(target=lifecycle.enable_installed_skill, args=(_SKILL,))
    with lifecycle._bind_lock:
        worker.start()
        worker.join(timeout=0.2)
        assert worker.is_alive()
        assert _SKILL not in lifecycle.skill_profile.enabled
    worker.join(timeout=5)
    assert _SKILL in lifecycle.skill_profile.enabled


def test_d7_readers_see_the_installed_release_while_upgrading() -> None:
    lifecycle = _installed()
    seen: list[str] = []
    inner = _Materializer(lifecycle.registry)

    class _Observing:
        def materialize(self, resolution: SkillPackageResolution) -> tuple[str, SkillRuntimeBindingMetadata]:
            result = inner.materialize(resolution)
            seen.append(lifecycle.registry.get(_SKILL).manifest.version)
            return result

    result = _upgrade(lifecycle, _resolution("1.1.0", "b"), materializer=_Observing())

    assert result.outcome is SkillLifecycleOutcome.APPLIED
    assert seen == ["1.0.0"]
    assert lifecycle.registry.get(_SKILL).manifest.version == "1.1.0"


def test_d9_applied_transitions_are_recorded_on_the_audit_trail() -> None:
    lifecycle = _installed()
    trail = SecurityAuditTrail()
    lifecycle.lifecycle_evidence = SecurityAuditSkillLifecycleEvidence(trail=trail, tenant_id=_TENANT)

    _upgrade(lifecycle, _resolution("1.1.0", "b"))
    lifecycle.disable_skill(_SKILL)
    lifecycle.remove_skill(_SKILL)

    entries = trail.list_entries(tenant_id=_TENANT)
    assert [entry.action for entry in entries] == ["skill.upgraded", "skill.disabled", "skill.removed"]
    assert entries[0].metadata["host_profile_id"] == _HOST


def test_d9_failed_recording_leaves_the_skill_unchanged() -> None:
    class _Failing:
        def record(self, host_profile_id: str, transition: object) -> None:
            raise RuntimeError("audit unavailable")

    lifecycle = _installed()
    lifecycle.lifecycle_evidence = _Failing()

    for operation in (
        lambda: _upgrade(lifecycle, _resolution("1.1.0", "b")),
        lambda: lifecycle.disable_skill(_SKILL),
        lambda: lifecycle.remove_skill(_SKILL),
    ):
        with pytest.raises(RuntimeError, match="audit unavailable"):
            operation()

    assert lifecycle.registry.get(_SKILL).manifest.version == "1.0.0"
    assert _SKILL in lifecycle.skill_profile.enabled
    ack = lifecycle.bind(
        operation_id="op-install",
        host_profile_id=_HOST,
        resolved=_resolution("1.0.0", "a"),
        materializer=_Materializer(lifecycle.registry),
    )
    assert ack.disposition is DomainLifecycleHandoffDisposition.ACCEPTED
