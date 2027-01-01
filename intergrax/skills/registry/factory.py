# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from intergrax.skills.contracts.registered_skill import RegisteredSkill
from intergrax.skills.registry.catalog import SkillBundleEntry, iter_bundles
from intergrax.skills.registry.profile import SkillProfile
from intergrax.skills.registry.runtime import SkillRegistry


class SkillBundleManifestViolation(ValueError):
    """A skill bundle registered a skill its manifest does not declare."""


def build_registry_from_profile(
    profile: SkillProfile,
    *,
    registry: SkillRegistry | None = None,
) -> SkillRegistry:
    target = registry or SkillRegistry()
    for entry in iter_bundles():
        if not profile.should_register_bundle(entry.bundle_id, skill_ids=entry.skill_ids):
            continue
        _register_within_manifest(entry, target)

    if profile.enabled and not profile.register_all_catalog_bundles:
        enabled = set(enabled_skill_ids_for_profile(profile))
        for skill_id in list(target.skill_ids()):
            if skill_id not in enabled:
                target.unregister(skill_id)

    return target


def _register_within_manifest(entry: SkillBundleEntry, target: SkillRegistry) -> None:
    """Run a bundle registration; refuse removals and any change beyond its manifest.

    A bundle that raises, is interrupted or is refused leaves the registry as it was before.
    """
    before = {skill_id: target.get(skill_id) for skill_id in target.skill_ids()}
    try:
        entry.register_bundle(target)
    except BaseException:
        _restore(target, before)
        raise
    beyond = [
        skill_id
        for skill_id in target.skill_ids()
        if skill_id not in entry.skill_ids and before.get(skill_id) is not target.get(skill_id)
    ]
    replaced = [
        skill_id
        for skill_id in entry.skill_ids
        if skill_id in before and target.has(skill_id) and before[skill_id] is not target.get(skill_id)
    ]
    removed = [skill_id for skill_id in before if not target.has(skill_id)]
    refused = beyond + replaced + removed
    if not refused:
        return
    _restore(target, before)
    raise SkillBundleManifestViolation(
        f"Skill bundle '{entry.bundle_id}' changed skills beyond its manifest: {refused}"
    )


def _restore(target: SkillRegistry, before: dict[str, RegisteredSkill]) -> None:
    for skill_id in list(target.skill_ids()):
        if skill_id not in before:
            target.unregister(skill_id)
    for skill_id, previous in before.items():
        if not target.has(skill_id) or target.get(skill_id) is not previous:
            target.register_or_replace(previous.manifest, binding=previous.binding)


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
