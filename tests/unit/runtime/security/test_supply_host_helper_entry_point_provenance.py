# © Artur Czarnecki. All rights reserved.

"""T-IGX-210-A: host helpers without a host environment never import unattested entry points."""

from __future__ import annotations

from collections.abc import Callable, Iterator

import pytest
from intergrax.applications._shared import registry_ops_wiring
from intergrax.applications._shared.skill_wiring import build_application_skill_wiring
from intergrax.applications._shared.tool_wiring import build_application_tool_wiring
from intergrax.core.catalog_bootstrap import reset_tier0_catalog_bootstrap_for_tests
from intergrax.core.plugin_env import INTERGRAX_DISCOVER_PLUGINS_ENV
from intergrax.core.plugins import discovery
from intergrax.core.plugins.discovery import EntryPointSpec
from intergrax.skills.registry import SkillProfile
from intergrax.tools.registry.profile import ToolProfile

pytestmark = [pytest.mark.unit]


@pytest.fixture
def imported(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    loaded: list[str] = []

    def _specs(group: str) -> tuple[EntryPointSpec, ...]:
        return (EntryPointSpec(name="unattested", value=f"evil.{group}:Plugin", group=group),)

    monkeypatch.setattr(discovery, "iter_entry_point_specs", _specs)
    monkeypatch.setattr(discovery, "load_entry_point_value", lambda value: loaded.append(value))
    monkeypatch.setenv(INTERGRAX_DISCOVER_PLUGINS_ENV, "1")
    reset_tier0_catalog_bootstrap_for_tests()
    yield loaded
    reset_tier0_catalog_bootstrap_for_tests()


@pytest.mark.parametrize(
    "helper",
    [
        lambda: build_application_tool_wiring(ToolProfile()),
        lambda: build_application_skill_wiring(SkillProfile()),
        registry_ops_wiring._bootstrap_registry_validation,
    ],
    ids=["tool_wiring", "skill_wiring", "registry_ops"],
)
def test_helper_without_provenance_imports_no_entry_point(imported: list[str], helper: Callable[[], object]) -> None:
    helper()

    assert imported == []
