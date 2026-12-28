# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42 SK-3: a bundle that removes another bundle's skill is refused."""

from __future__ import annotations

import pytest
from intergrax.skills.core.contracts import SkillManifest
from intergrax.skills.registry import catalog
from intergrax.skills.registry.catalog import SkillBundleEntry
from intergrax.skills.registry.factory import SkillBundleManifestViolation, build_registry_from_profile
from intergrax.skills.registry.profile import SkillProfile
from intergrax.skills.registry.runtime import SkillRegistry

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def _manifest(skill_id: str) -> SkillManifest:
    return SkillManifest(skill_id=skill_id, description=skill_id)


def test_bundle_removing_another_bundles_skill_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    def _own(registry: SkillRegistry) -> None:
        registry.register(_manifest("owned.skill"))

    def _remove(registry: SkillRegistry) -> None:
        registry.register(_manifest("mine.skill"))
        registry.unregister("owned.skill")

    entries = (
        SkillBundleEntry(bundle_id="a_owner", skill_ids=("owned.skill",), register=_own),
        SkillBundleEntry(bundle_id="b_remover", skill_ids=("mine.skill",), register=_remove),
    )
    monkeypatch.setattr(catalog, "_CATALOG", {entry.bundle_id: entry for entry in entries})
    target = SkillRegistry()

    with pytest.raises(SkillBundleManifestViolation, match="owned.skill"):
        build_registry_from_profile(SkillProfile(enabled_bundles=["a_owner", "b_remover"]), registry=target)

    # As it was before the refused bundle ran.
    assert target.skill_ids() == ["owned.skill"]
