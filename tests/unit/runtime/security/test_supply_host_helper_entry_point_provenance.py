# © Artur Czarnecki. All rights reserved.

"""T-IGX-210-A: host helpers without a host environment never import unattested entry points."""

from __future__ import annotations

import sys
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from intergrax.applications._shared import registry_ops_wiring
from intergrax.applications._shared.integration_wiring import bootstrap_application_integration_catalog
from intergrax.applications._shared.skill_wiring import build_application_skill_wiring
from intergrax.applications._shared.tool_wiring import build_application_tool_wiring
from intergrax.core.catalog_bootstrap import reset_tier0_catalog_bootstrap_for_tests
from intergrax.core.plugin_env import INTERGRAX_DISCOVER_PLUGINS_ENV
from intergrax.core.plugins import discovery
from intergrax.core.plugins.discovery import EP_INTEGRATIONS, EntryPointSpec
from intergrax.skills.registry import SkillProfile
from intergrax.tools.registry.profile import ToolProfile
from tests.support.entry_point_distribution import publish_entry_point_distribution

from dispute_sim_application.host.integration_wiring import wire_dispute_sim_integrations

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


@pytest.fixture
def published_integration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """Publish one real unattested integration entry point; yield its target module name."""
    module = f"sec06_integration_{uuid.uuid4().hex}"
    publish_entry_point_distribution(tmp_path, group=EP_INTEGRATIONS, name="sec06", module=module)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv(INTERGRAX_DISCOVER_PLUGINS_ENV, "1")
    discovery.reset_entry_point_spec_cache_for_tests()
    reset_tier0_catalog_bootstrap_for_tests()
    yield module
    discovery.reset_entry_point_spec_cache_for_tests()
    reset_tier0_catalog_bootstrap_for_tests()
    sys.modules.pop(module, None)


@pytest.mark.parametrize("helper", ["dispute_sim", "integration_catalog"])
def test_sec_06_integration_helper_without_posture_imports_no_entry_point(
    published_integration: str,
    tmp_path: Path,
    helper: str,
) -> None:
    if helper == "dispute_sim":
        wire_dispute_sim_integrations(
            trace_db_path=tmp_path / "trace.db",
            runtime_events_db_path=tmp_path / "events.db",
        )
    else:
        bootstrap_application_integration_catalog()

    assert published_integration not in sys.modules


def test_sec_06_integration_helper_still_discovers_when_provenance_is_not_required(
    published_integration: str,
) -> None:
    bootstrap_application_integration_catalog(require_plugin_provenance=False)

    assert published_integration in sys.modules
