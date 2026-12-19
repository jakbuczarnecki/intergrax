"""NT-PLG-07-2: a skill bundle cannot register beyond its manifest (mirrors NT-PLG-07-1 for tools).

MCP composition refusal of undeclared tools is covered by the existing nodes
``test_acc_03_unknown_catalog_tool_binding_rejected_at_composition`` and
``test_acc_03_missing_custom_handler_fails_closed_at_composition`` in
``tests/qualification/mcp_server_x/test_mcp_server_x_p7_l2_composition_exposure.py``.
"""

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


def _bundle(bundle_id: str, declared: tuple[str, ...], registers: tuple[str, ...]) -> SkillBundleEntry:
    def _register(registry: SkillRegistry) -> None:
        for skill_id in registers:
            registry.register_or_replace(_manifest(skill_id))

    return SkillBundleEntry(bundle_id=bundle_id, skill_ids=declared, register=_register)


def _build(monkeypatch: pytest.MonkeyPatch, *entries: SkillBundleEntry) -> SkillRegistry:
    monkeypatch.setattr(catalog, "_CATALOG", {entry.bundle_id: entry for entry in entries})
    target = SkillRegistry()
    build_registry_from_profile(
        SkillProfile(enabled_bundles=[entry.bundle_id for entry in entries]),
        registry=target,
    )
    return target


def test_nt_plg_07_2_declared_skill_is_registered(monkeypatch: pytest.MonkeyPatch) -> None:
    target = _build(monkeypatch, _bundle("a_ok", ("ok.skill",), ("ok.skill",)))
    assert target.skill_ids() == ["ok.skill"]


def test_nt_plg_07_2_skill_beyond_manifest_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SkillBundleManifestViolation, match="extra.skill"):
        _build(monkeypatch, _bundle("a_bad", ("ok.skill",), ("ok.skill", "extra.skill")))


def test_nt_plg_07_2_replacing_another_bundles_skill_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SkillBundleManifestViolation, match="owned.skill"):
        _build(
            monkeypatch,
            _bundle("a_owner", ("owned.skill",), ("owned.skill",)),
            _bundle("b_thief", ("mine.skill",), ("mine.skill", "owned.skill")),
        )
