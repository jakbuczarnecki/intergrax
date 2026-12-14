# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import threading
from collections.abc import Sequence

from intergrax.skills.registry.catalog import catalog_snapshot
from intergrax.skills.registry.plugin_register import register_skill_plugin
from intergrax.skills.registry.shipped_plugins import SHIPPED_SKILL_BUNDLE_IDS, SHIPPED_SKILL_PLUGINS

_BOOTSTRAPPED = False
_BOOTSTRAP_LOCK = threading.RLock()


def _shipped_bundles_present() -> bool:
    snap = catalog_snapshot()
    return all(plugin_type.skill_bundle_manifest().bundle_id in snap for plugin_type in SHIPPED_SKILL_PLUGINS)


def register_default_skills(
    *,
    bundle_ids: Sequence[str] | None = None,
    override: bool = False,
) -> None:
    """Idempotent, thread-safe registration of shipped skill bundles via ``SkillPlugin``.

    The latch short-circuits only while the catalog still holds every shipped bundle; a cleared
    or partly cleared catalog is registered again.
    """
    with _BOOTSTRAP_LOCK:
        _register_default_skills_locked(bundle_ids=bundle_ids, override=override)


def _register_default_skills_locked(
    *,
    bundle_ids: Sequence[str] | None,
    override: bool,
) -> None:
    global _BOOTSTRAPPED
    if _BOOTSTRAPPED and not override and bundle_ids is None and _shipped_bundles_present():
        return

    allowed = None
    if bundle_ids is not None:
        allowed = {bid.strip().lower() for bid in bundle_ids if bid.strip()}
        unknown = allowed - SHIPPED_SKILL_BUNDLE_IDS
        if unknown:
            raise ValueError(f"Unknown skill bundle_id(s): {', '.join(sorted(unknown))}")

    snap = catalog_snapshot()
    for plugin_type in SHIPPED_SKILL_PLUGINS:
        manifest = plugin_type.skill_bundle_manifest()
        bundle_id = manifest.bundle_id
        if allowed is not None and bundle_id not in allowed:
            continue
        if bundle_id in snap and not override:
            continue
        register_skill_plugin(plugin_type, override=override or bundle_id in snap)
        snap = catalog_snapshot()

    if bundle_ids is None:
        _BOOTSTRAPPED = True


def reset_default_skills_for_tests() -> None:
    global _BOOTSTRAPPED
    with _BOOTSTRAP_LOCK:
        _reset_default_skills_locked()


def _reset_default_skills_locked() -> None:
    global _BOOTSTRAPPED
    from intergrax.core.catalog_bootstrap import reset_tier0_catalog_bootstrap_for_tests
    from intergrax.skills.registry.catalog import clear_skill_catalog

    clear_skill_catalog()
    reset_tier0_catalog_bootstrap_for_tests()
    _BOOTSTRAPPED = False
