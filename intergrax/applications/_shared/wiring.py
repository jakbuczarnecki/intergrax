# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""
Unified Tier-3 agent materialization (Phase N.2.1).

Manifest roster + :class:`ApplicationBuildContext` + typed factories/builders.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, TypeVar

from intergrax.agent_distribution._immutable_json import DistributionJsonValue
from intergrax.agent_distribution.binding import AgentBindingFactoryReference
from intergrax.agent_distribution.roster import EffectiveRoster, EffectiveRosterEntry
from intergrax.agent_distribution.runtime_revision import RuntimeRevision
from intergrax.agents.agent_contract import Agent
from intergrax.applications._shared.application_composition_context import (
    ApplicationCompositionContext,
)
from intergrax.applications._shared.runtime_agent_factory_resolver import (
    RuntimeAgentFactoryResolutionError,
    RuntimeAgentFactoryResolver,
)

if TYPE_CHECKING:
    from intergrax.applications._shared.roster_agent_contract_authority import (
        RosterAgentContractAuthority,
    )
from intergrax.applications._shared.import_allowlist import ImportPrefixAllowlist, require_import_allowed
from intergrax.applications._shared.import_policy import (
    UNRESTRICTED,
    ImportPolicy,
    import_policy_for_environment,
    import_policy_for_manifest,
    registered_agent_prefixes,
)
from intergrax.applications.contracts.build_context import ApplicationBuildContext
from intergrax.applications.contracts.errors import (
    AgentImportError,
    ApplicationManifestConformanceError,
)
from intergrax.applications.contracts.factory import CanonicalAgentFactory
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.contracts.tier2_agent import Tier2Agent
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.skills.registry.bootstrap import register_default_skills
from intergrax.skills.registry.factory import build_registry_from_profile
from intergrax.skills.registry.runtime import SkillRegistry

LegacyAgentFactoryCallable = Callable[..., Tier2Agent]

TBuildSettings = TypeVar("TBuildSettings")

BuilderMap = Mapping[type[Agent], CanonicalAgentFactory] | Mapping[str, CanonicalAgentFactory]


def load_callable(
    import_path: str,
    *,
    allowed_prefixes: ImportPrefixAllowlist | None = None,
    fail_closed: bool = False,
) -> Callable[..., Any]:
    """Resolve ``package.module.function`` to a callable (serialized manifests).

    ``allowed_prefixes`` restricts the importable packages (checked before the import runs);
    ``fail_closed`` refuses a call that supplies no allowlist.
    """
    module_path, _, attr_name = import_path.rpartition(".")
    if not module_path or not attr_name:
        raise AgentImportError(f"Invalid callable path: {import_path!r}")
    require_import_allowed(
        module_path,
        allowed_prefixes,
        fail_closed=fail_closed,
        purpose="load_callable",
    )

    try:
        module = importlib.import_module(module_path)
    except ModuleNotFoundError as exc:
        raise AgentImportError(f"Cannot import module {module_path!r} for {import_path!r}") from exc

    namespace = vars(module)
    if attr_name not in namespace:
        raise AgentImportError(f"Module {module_path!r} has no attribute {attr_name!r}")
    target = namespace[attr_name]

    if not callable(target):
        raise AgentImportError(f"{import_path!r} is not callable")
    return target


def _import_policy_for_context(ctx: ApplicationBuildContext) -> ImportPolicy:
    """Import policy of a build context: its environment when set, else the manifest's resolved one."""
    if ctx.environment is not None:
        return import_policy_for_environment(ctx.environment)
    return import_policy_for_manifest(ctx.manifest)


def resolve_builder(
    binding: AgentBinding,
    builders: BuilderMap | None,
    *,
    import_policy: ImportPolicy = UNRESTRICTED,
) -> CanonicalAgentFactory | None:
    """Resolve factory: typed callable on binding, then type-keyed, then string key.

    ``import_policy`` restricts the class import of a serialized binding (A4-007 seam b1).
    """
    if binding.factory is not None:
        return binding.factory

    if builders is None:
        return None

    if binding.builder_key is not None:
        keyed = builders.get(binding.builder_key)
        if keyed is not None:
            return keyed

    from intergrax.applications._shared.agent_resolution import resolve_agent_type_from_binding

    agent_type = resolve_agent_type_from_binding(
        binding,
        allowed_prefixes=import_policy.agent_modules,
        fail_closed=import_policy.fail_closed,
    )
    typed = builders.get(agent_type)
    if typed is not None:
        return typed

    return None


def _validate_factory_result(
    result: object,
    factory: object,
    binding: AgentBinding,
    *,
    import_policy: ImportPolicy = UNRESTRICTED,
) -> Tier2Agent:
    if not isinstance(result, Tier2Agent):
        raise AgentImportError(f"Factory {factory!r} must return Tier2Agent, got {type(result)!r}")
    if binding.agent_type is not None or binding.import_path is not None:
        from intergrax.applications._shared.agent_resolution import resolve_agent_type_from_binding

        expected = resolve_agent_type_from_binding(
            binding,
            allowed_prefixes=import_policy.agent_modules,
            fail_closed=import_policy.fail_closed,
        )
        if not isinstance(result, expected):
            raise AgentImportError(
                f"Factory for {binding.display_name()} returned {type(result)!r}, "
                f"expected instance of {expected.__name__}"
            )
    return result


def invoke_canonical_agent_factory(
    factory: CanonicalAgentFactory,
    ctx: ApplicationBuildContext,
    binding: AgentBinding,
    *,
    composition: ApplicationCompositionContext | None = None,
) -> Tier2Agent:
    """Strict production invocation: exactly ``(ctx, binding)`` with no signature probing.

    ``composition`` is accepted for call-site compatibility; factories must receive
    dependencies via composition-bound closures, not ambient lookup.
    """
    _ = composition
    result = factory(ctx, binding)
    return _validate_factory_result(result, factory, binding, import_policy=_import_policy_for_context(ctx))


def invoke_legacy_compatible_agent_factory(
    factory: LegacyAgentFactoryCallable,
    ctx: ApplicationBuildContext,
    binding: AgentBinding,
    *,
    composition: ApplicationCompositionContext | None = None,
) -> Tier2Agent:
    """
    DEV / LAB / COMPATIBILITY ONLY — multi-signature factory invocation.

    Attempts ``(ctx, binding)``, ``(settings,)``, ``(ctx,)``, then ``()``.
    Production revision-bound assembly must use
    :func:`invoke_canonical_agent_factory` instead.
    """
    _ = composition
    attempts: list[tuple[tuple[Any, ...], dict[str, Any]]] = [
        ((ctx, binding), {}),
    ]
    if ctx.settings is not None:
        attempts.append(((ctx.settings,), {}))
    attempts.extend([((ctx,), {}), ((), {})])

    last_error: Exception | None = None
    for args, kwargs in attempts:
        try:
            result = factory(*args, **kwargs)
        except TypeError as exc:
            last_error = exc
            continue
        return _validate_factory_result(result, factory, binding, import_policy=_import_policy_for_context(ctx))

    message = f"Cannot invoke factory for {binding.display_name()!r}"
    if last_error is not None:
        raise AgentImportError(message) from last_error
    raise AgentImportError(message)


def invoke_agent_factory(
    factory: LegacyAgentFactoryCallable,
    ctx: ApplicationBuildContext,
    binding: AgentBinding,
    *,
    composition: ApplicationCompositionContext | None = None,
) -> Tier2Agent:
    """Backward-compatible alias for :func:`invoke_legacy_compatible_agent_factory`."""
    return invoke_legacy_compatible_agent_factory(factory, ctx, binding, composition=composition)


def build_agent_from_binding(
    binding: AgentBinding,
    ctx: ApplicationBuildContext,
    *,
    builders: BuilderMap | None = None,
    composition: ApplicationCompositionContext | None = None,
) -> Tier2Agent:
    """Materialize one agent: typed factory → builders map → serialized path → ctor.

    Serialized ``import_path`` / ``factory_path`` imports follow the context's import policy.
    """
    policy = _import_policy_for_context(ctx)
    factory = resolve_builder(binding, builders, import_policy=policy)
    if factory is not None:
        return invoke_canonical_agent_factory(factory, ctx, binding, composition=composition)

    if binding.factory_path is not None and binding.factory is None:
        loaded = load_callable(
            binding.factory_path,
            allowed_prefixes=policy.factory_modules,
            fail_closed=policy.fail_closed,
        )
        return invoke_legacy_compatible_agent_factory(loaded, ctx, binding, composition=composition)

    from intergrax.applications._shared.agent_resolution import resolve_agent_type_from_binding

    agent_cls = resolve_agent_type_from_binding(
        binding,
        allowed_prefixes=policy.agent_modules,
        fail_closed=policy.fail_closed,
    )
    try:
        agent = agent_cls()
    except TypeError as exc:
        raise AgentImportError(
            f"{binding.display_name()} requires factory= on AgentBinding.mount() "
            f"or a builders entry (zero-arg construction failed)"
        ) from exc
    if not isinstance(agent, agent_cls):
        raise AgentImportError(f"{binding.display_name()}: constructor did not return {agent_cls.__name__}")
    return agent


def contract_for_binding(agent: Tier2Agent, binding: AgentBinding) -> AgentContract | None:
    if binding.contract_id is None:
        return None
    return agent.get_contract().model_copy(update={"id": binding.contract_id})


def validate_manifest_wiring(manifest: ApplicationManifest) -> list[str]:
    errors: list[str] = []
    if not manifest.enabled_agents():
        errors.append(f"{manifest.app_id}: no enabled agents in roster")

    seen_contract_ids: dict[str, str] = {}
    for binding in manifest.enabled_agents():
        contract_id = binding.contract_id
        if contract_id is None:
            continue
        prior = seen_contract_ids.get(contract_id)
        label = binding.display_name()
        if prior is not None:
            errors.append(f"{manifest.app_id}: duplicate contract_id {contract_id!r} ({prior} and {label})")
        else:
            seen_contract_ids[contract_id] = label

    if len([b for b in manifest.enabled_agents() if b.default]) > 1:
        errors.append(f"{manifest.app_id}: multiple default agents")

    return errors


def _index_manifest_bindings(manifest: ApplicationManifest) -> dict[str, AgentBinding]:
    """Index manifest roster rows by contract id and manifest origin ref keys."""
    index: dict[str, AgentBinding] = {}
    for binding in manifest.agents:
        contract_id = binding.contract_id
        if contract_id is not None:
            index[contract_id] = binding
            index[f"manifest:agents/{contract_id}"] = binding
        import_path = binding.import_path
        if import_path is not None:
            class_name = import_path.rsplit(".", 1)[-1]
            if class_name.endswith("Agent") and len(class_name) > 5:
                stem = class_name[:-5].lower()
                index.setdefault(stem, binding)
                index.setdefault(f"manifest:agents/{stem}", binding)
    return index


def _resolve_manifest_binding_for_entry(
    entry: EffectiveRosterEntry,
    manifest_bindings: Mapping[str, AgentBinding],
) -> AgentBinding | None:
    if entry.manifest_origin_ref is not None:
        origin = entry.manifest_origin_ref
        if origin in manifest_bindings:
            return manifest_bindings[origin]
        suffix = origin.rsplit("/", 1)[-1]
        if suffix in manifest_bindings:
            return manifest_bindings[suffix]
        keyed = f"manifest:agents/{suffix}"
        if keyed in manifest_bindings:
            return manifest_bindings[keyed]
    if entry.logical_agent_id in manifest_bindings:
        return manifest_bindings[entry.logical_agent_id]
    keyed = f"manifest:agents/{entry.logical_agent_id}"
    if keyed in manifest_bindings:
        return manifest_bindings[keyed]
    return None


def _roster_entry_binding_overrides(
    entry: EffectiveRosterEntry,
    roster_config: Mapping[str, DistributionJsonValue],
    *,
    base: AgentBinding | None,
) -> AgentBinding:
    """Apply frozen roster overrides onto a manifest binding row."""
    factory_reference = entry.factory_reference
    if base is not None:
        if factory_reference is None:
            return base.model_copy(
                update={
                    "enabled": True,
                    "default": entry.effective_default_agent,
                    "config": roster_config,
                }
            )
        if factory_reference.factory_path is not None:
            return base.model_copy(
                update={
                    "enabled": True,
                    "default": entry.effective_default_agent,
                    "config": roster_config,
                    "factory_path": factory_reference.factory_path,
                    "factory": None,
                }
            )
        return base.model_copy(
            update={
                "enabled": True,
                "default": entry.effective_default_agent,
                "config": roster_config,
                "builder_key": factory_reference.builder_key,
                "factory": None,
            }
        )

    if factory_reference is None:
        raise ApplicationManifestConformanceError(
            f"roster entry {entry.logical_agent_id!r} lacks manifest binding and factory_reference"
        )
    if factory_reference.factory_path is not None:
        return AgentBinding(
            contract_id=entry.logical_agent_id,
            enabled=True,
            default=entry.effective_default_agent,
            config=roster_config,
            factory_path=factory_reference.factory_path,
            factory=None,
        )
    return AgentBinding(
        contract_id=entry.logical_agent_id,
        enabled=True,
        default=entry.effective_default_agent,
        config=roster_config,
        builder_key=factory_reference.builder_key,
        factory=None,
    )


def binding_from_roster_entry(
    entry: EffectiveRosterEntry,
    manifest_bindings: Mapping[str, AgentBinding],
) -> AgentBinding:
    """Materialize one manifest binding row from a frozen effective roster entry."""
    base = _resolve_manifest_binding_for_entry(entry, manifest_bindings)
    roster_config = entry.merged_config
    return _roster_entry_binding_overrides(
        entry,
        roster_config,
        base=base,
    )


def factory_reference_for_roster_entry(
    entry: EffectiveRosterEntry,
    manifest_bindings: Mapping[str, AgentBinding],
) -> AgentBindingFactoryReference:
    """Return the explicit string factory reference for one roster entry."""
    factory_reference = entry.factory_reference
    if factory_reference is not None:
        return factory_reference
    binding = _resolve_manifest_binding_for_entry(entry, manifest_bindings)
    if binding is None:
        raise RuntimeAgentFactoryResolutionError(
            f"operator-added agent {entry.logical_agent_id!r} requires immutable factory_reference authority"
        )
    builder_key = binding.builder_key
    if builder_key is not None:
        return AgentBindingFactoryReference(builder_key=builder_key)
    factory_path = binding.factory_path
    if factory_path is not None:
        return AgentBindingFactoryReference(factory_path=factory_path)
    raise RuntimeAgentFactoryResolutionError(
        f"roster entry {entry.logical_agent_id!r} lacks explicit factory reference"
    )


def _register_binding(
    registry: AgentRegistry,
    binding: AgentBinding,
    ctx: ApplicationBuildContext,
    *,
    builders: BuilderMap | None,
    skill_registry: SkillRegistry | None,
    composition: ApplicationCompositionContext | None = None,
    resolved_factory: CanonicalAgentFactory | None = None,
    roster_contract_authority: RosterAgentContractAuthority | None = None,
) -> None:
    if resolved_factory is not None:
        agent = invoke_canonical_agent_factory(resolved_factory, ctx, binding, composition=composition)
    else:
        agent = build_agent_from_binding(binding, ctx, builders=builders, composition=composition)
    active = composition
    tool_registry = active.tool_registry if active is not None else None
    tool_profile = active.tool_profile if active is not None else None
    skill_profile = active.skill_profile if active is not None else None
    event_bus = active.runtime_event_bus if active is not None else None
    if roster_contract_authority is not None:
        contract = roster_contract_authority.contract_for_binding(binding)
    else:
        contract = contract_for_binding(agent, binding)
    if composition is not None and contract.skills and skill_profile is None:
        raise ApplicationManifestConformanceError(
            "skill_profile required when registering skill-bearing agents with "
            "ApplicationCompositionContext; use manifest-only registry assembly "
            "for explicit profile-free dev/test contexts",
        )
    registry.register(
        agent,
        contract=contract,
        skill_registry=skill_registry,
        skill_profile=skill_profile,
        tool_registry=tool_registry,
        tool_profile=tool_profile,
        event_bus=event_bus,
        requires_uaep=binding.requires_uaep,
    )


def build_manifest_development_registry(
    manifest: ApplicationManifest,
    ctx: ApplicationBuildContext,
    *,
    builders: BuilderMap | None = None,
    require_enabled: bool = True,
    composition: ApplicationCompositionContext | None = None,
) -> AgentRegistry:
    """Explicit non-production manifest-only registry assembly (dev/test/lab/scaffold)."""
    return build_application_registry(
        manifest,
        ctx,
        builders=builders,
        require_enabled=require_enabled,
        composition=composition,
    )


def build_application_registry(
    manifest: ApplicationManifest,
    ctx: ApplicationBuildContext,
    *,
    builders: BuilderMap | None = None,
    require_enabled: bool = True,
    effective_roster: EffectiveRoster | None = None,
    runtime_revision: RuntimeRevision | None = None,
    factory_resolver: RuntimeAgentFactoryResolver | None = None,
    composition: ApplicationCompositionContext | None = None,
    roster_contract_authority: RosterAgentContractAuthority | None = None,
) -> AgentRegistry:
    """Canonical Tier-3 registry builder: manifest roster + context + optional builders.

    Revision-bound AP-10 projection (``effective_roster`` + ``runtime_revision``)
    resolves factories through ``factory_resolver`` and must not fall back to
    the host builders map.

    Direct manifest-only callers in production hosts are forbidden; use
    :func:`build_manifest_development_registry` for explicit dev/test assembly.
    """
    active = composition
    skill_registry = active.skill_registry if active is not None else None
    skill_profile = active.skill_profile if active is not None else None
    if skill_registry is None and skill_profile is not None:
        register_default_skills()
        skill_registry = build_registry_from_profile(skill_profile)

    if effective_roster is None:
        structural = validate_manifest_wiring(manifest)
        if structural:
            raise ApplicationManifestConformanceError("; ".join(structural))

        if require_enabled:
            manifest.require_enabled_agents()

        registry = AgentRegistry()
        for binding in manifest.agents:
            if not binding.enabled:
                continue
            _register_binding(
                registry,
                binding,
                ctx,
                builders=builders,
                skill_registry=skill_registry,
                composition=composition,
            )
        return registry

    if effective_roster.application_id != manifest.app_id:
        raise ApplicationManifestConformanceError(
            f"effective roster application_id {effective_roster.application_id!r} "
            f"does not match manifest {manifest.app_id!r}"
        )

    enabled_entries = [entry for entry in effective_roster.entries if entry.effective_enablement]
    if require_enabled and not enabled_entries:
        raise ApplicationManifestConformanceError(f"{manifest.app_id}: effective roster has no enabled agents")
    default_entries = [entry for entry in enabled_entries if entry.effective_default_agent]
    if len(default_entries) > 1:
        raise ApplicationManifestConformanceError(f"{manifest.app_id}: multiple default agents in effective roster")

    revision_bound_resolver: RuntimeAgentFactoryResolver | None = None
    if runtime_revision is not None:
        if factory_resolver is None:
            raise RuntimeAgentFactoryResolutionError(
                "revision-bound registry projection requires RuntimeAgentFactoryResolver; "
                "host builders fallback is forbidden"
            )
        revision_bound_resolver = factory_resolver

    manifest_bindings = _index_manifest_bindings(manifest)
    registry = AgentRegistry()
    for entry in effective_roster.entries:
        if not entry.effective_enablement:
            continue
        binding = binding_from_roster_entry(entry, manifest_bindings)
        if runtime_revision is not None and revision_bound_resolver is not None:
            factory_reference = factory_reference_for_roster_entry(
                entry,
                manifest_bindings,
            )
            resolved = revision_bound_resolver.resolve_factory(
                runtime_revision=runtime_revision,
                package_digest=entry.package_digest,
                factory_reference=factory_reference,
            )
            _register_binding(
                registry,
                binding,
                ctx,
                builders=None,
                skill_registry=skill_registry,
                composition=composition,
                resolved_factory=resolved,
                roster_contract_authority=roster_contract_authority,
            )
            continue
        _register_binding(
            registry,
            binding,
            ctx,
            builders=builders,
            skill_registry=skill_registry,
            composition=composition,
        )
    return registry


def build_registry_from_manifest(  # noqa: UP047 - source pinned by test_production_factory_invocation_ac5
    manifest: ApplicationManifest,
    *,
    settings: TBuildSettings | None = None,
    builders: BuilderMap | None = None,
    require_enabled: bool = True,
) -> AgentRegistry:
    """Backward-compatible entry: builds context from manifest + optional settings."""
    ctx = ApplicationBuildContext.for_manifest(manifest, settings=settings)
    return build_application_registry(
        manifest,
        ctx,
        builders=builders,
        require_enabled=require_enabled,
    )


def load_agent_from_binding(
    binding: AgentBinding,
    ctx: ApplicationBuildContext | None = None,
    *,
    builders: BuilderMap | None = None,
) -> Agent:
    """Build one agent; synthesizes minimal context when ``ctx`` is omitted."""
    if ctx is None:
        ctx = ApplicationBuildContext.for_manifest(
            ApplicationManifest.lab(
                app_id="inline",
                name="Inline",
                agents=[binding],
            )
        )
    return build_agent_from_binding(binding, ctx, builders=builders)


def load_agent_class(import_path: str) -> type[Agent]:
    """Resolve serialized class path (prefer :meth:`AgentBinding.mount` in application code).

    This helper has no environment to derive a posture from, so it always fails closed: only a
    package named by a registered product manifest is imported (A4-007).
    """
    from intergrax.applications._shared.agent_resolution import resolve_agent_type

    return resolve_agent_type(
        agent_type=None,
        import_path=import_path,
        allowed_prefixes=registered_agent_prefixes(),
        fail_closed=True,
    )
