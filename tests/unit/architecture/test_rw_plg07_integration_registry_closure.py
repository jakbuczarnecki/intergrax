"""FRZ-PLG-07 / R22 option b: the integration registry cannot be self-expanded by a package.

(a) a slug outside the provider layout is refused; (b) ``override`` cannot replace another provider's
row; (c) ``override`` stays allowed for the owning row and under the test scope; (d) the test scope is
private, refuses to open outside pytest and is referenced by no production tier; (e) entry-point plugin
admission refuses a non-layout slug with the policy enforced.

Residual limit: in-process code can still monkeypatch module state. In-process plugins are inside the
trust boundary; the closure guards against accidental and declarative expansion, not hostile in-process code.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from intergrax.core.catalog_bootstrap import bootstrap_catalogs, reset_tier0_catalog_bootstrap_for_tests
from intergrax.integrations.contracts.base import IntegrationCategory, IntegrationEntry
from intergrax.integrations.registry import catalog
from intergrax.integrations.registry.bootstrap import reset_default_integrations_state
from intergrax.integrations.registry.catalog import (
    catalog_snapshot,
    clear_catalog,
    isolated_catalog_registration,
    register_integration,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO = Path(__file__).resolve().parents[3]
_MECHANISM_NAMES = (
    "_unrestricted_registration_for_tests",
    "_enforced_registration_policy_for_tests",
    "_registration_policy_scope",
    "_UNRESTRICTED_REGISTRATION",
)


@pytest.fixture(autouse=True)
def _unrestricted_integration_registration():
    """Override of the root autouse fixture: this module runs with the production policy enforced."""
    yield


def _entry(slug: str, env_prefix: str | None = None) -> IntegrationEntry:
    return IntegrationEntry(
        slug=slug,
        categories=(IntegrationCategory.MESSAGE_BUS,),
        factory=lambda **_: object(),
        env_prefix=env_prefix,
    )


def test_plg07_registry_layout_slug_is_registered() -> None:
    sink: dict[str, IntegrationEntry] = {}
    with isolated_catalog_registration(sink):
        register_integration(_entry("kafka", "KAFKA"))
    assert "kafka" in sink


def test_plg07_registry_non_layout_slug_is_refused() -> None:
    sink: dict[str, IntegrationEntry] = {}
    with isolated_catalog_registration(sink):
        with pytest.raises(ValueError, match="outside the provider layout"):
            register_integration(_entry("rogue_pkg"))
    assert not sink


def test_plg07_registry_override_of_another_providers_slug_is_refused() -> None:
    sink: dict[str, IntegrationEntry] = {}
    with isolated_catalog_registration(sink):
        register_integration(_entry("kafka", "KAFKA"))
        with pytest.raises(ValueError, match="belongs to another provider"):
            register_integration(_entry("kafka", "ROGUE"), override=True)
    assert sink["kafka"].env_prefix == "KAFKA"


def test_plg07_registry_override_of_the_owning_row_is_allowed() -> None:
    sink: dict[str, IntegrationEntry] = {}
    with isolated_catalog_registration(sink):
        register_integration(_entry("kafka", "KAFKA"))
        register_integration(_entry("kafka", "KAFKA"), override=True)
    assert "kafka" in sink


def test_plg07_registry_test_scope_lifts_the_policy() -> None:
    sink: dict[str, IntegrationEntry] = {}
    with catalog._unrestricted_registration_for_tests(), isolated_catalog_registration(sink):
        register_integration(_entry("rogue_pkg"))
        register_integration(_entry("rogue_pkg", "OTHER"), override=True)
    assert "rogue_pkg" in sink


def test_plg07_registry_test_scope_refuses_outside_pytest(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "_pytest")
    with pytest.raises(RuntimeError, match="tests only"):
        with catalog._unrestricted_registration_for_tests():
            pass
    assert catalog._UNRESTRICTED_REGISTRATION[0] is False


def test_plg07_registry_test_scope_names_are_not_used_by_production_code() -> None:
    offenders = []
    for tier in ("intergrax", "agents", "applications", "scripts", "examples"):
        for path in (_REPO / tier).rglob("*.py"):
            if tier == "intergrax" and path.as_posix().endswith("integrations/registry/catalog.py"):
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            if any(name in text for name in _MECHANISM_NAMES):
                offenders.append(path.relative_to(_REPO).as_posix())
    assert not offenders


@pytest.mark.usefixtures("catalog_fixture_installed")
def test_plg07_registry_entry_point_plugin_with_non_layout_slug_is_refused() -> None:
    clear_catalog()
    reset_default_integrations_state()
    reset_tier0_catalog_bootstrap_for_tests()
    try:
        result = bootstrap_catalogs(register_shipped=False, discover_entry_points=True)
        report = result.integration_plugin_load_report
        assert result.integration_plugins == 0
        assert report.rejected
        assert all(item.fail_closed for item in report.rejected)
        assert {item.reason_code.name for item in report.rejected} == {"MANIFEST_INVALID"}
        assert not catalog_snapshot()
    finally:
        clear_catalog()
        reset_default_integrations_state()
        reset_tier0_catalog_bootstrap_for_tests()


def test_plg07_registry_full_preset_bootstraps_under_enforced_policy() -> None:
    from intergrax.integrations.providers.layout import SLUG_CATEGORY
    from intergrax.integrations.registry.bootstrap import register_default_integrations

    sink: dict[str, IntegrationEntry] = {}
    reset_default_integrations_state()
    try:
        with catalog._enforced_registration_policy_for_tests(), isolated_catalog_registration(sink):
            register_default_integrations(preset="full")
    finally:
        reset_default_integrations_state()
    assert sink
    assert not sorted(set(sink) - set(SLUG_CATEGORY))
    assert {"neptune", "orientdb", "arangodb"} <= set(sink)
