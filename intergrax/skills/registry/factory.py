# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from intergrax.skills.registry.catalog import iter_bundles
from intergrax.skills.registry.profile import SkillProfile
from intergrax.skills.registry.runtime import SkillRegistry


def build_registry_from_profile(
    profile: SkillProfile,
    *,
    registry: SkillRegistry | None = None,
) -> SkillRegistry:
    target = registry or SkillRegistry()
    for entry in iter_bundles():
        if not profile.should_register_bundle(entry.bundle_id, skill_ids=entry.skill_ids):
            continue
        entry.register_bundle(target)

    if profile.enabled and not profile.register_all_catalog_bundles:
        enabled = set(enabled_skill_ids_for_profile(profile))
        for skill_id in list(target.skill_ids()):
            if skill_id not in enabled:
                target.unregister(skill_id)

    return target


def enabled_skill_ids_for_profile(profile: SkillProfile) -> list[str]:
    """Enabled skill ids: union of ``enabled`` and the skills of every ``enabled_bundles`` bundle.

    A bundle in ``enabled_bundles`` enables all of its skills. To select single skills of a
    bundle, list only those in ``enabled`` (naming a skill registers its bundle).
    """
    ids: set[str] = set(profile.enabled)
    for entry in iter_bundles():
        if entry.bundle_id.strip().lower() in profile.enabled_bundles:
            ids.update(entry.skill_ids)
    return sorted(ids)
