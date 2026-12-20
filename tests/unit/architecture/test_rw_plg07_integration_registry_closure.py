"""FRZ-PLG-07 / R22 option b: the integration registry cannot be self-expanded by a package.

(a) a slug outside the provider layout is refused; (b) ``override`` cannot replace another provider's
row; (c) ``override`` stays allowed for the owning row and under the test isolation scope.
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import pytest
from intergrax.integrations.contracts.base import IntegrationCategory, IntegrationEntry
from intergrax.integrations.registry import catalog
from intergrax.integrations.registry.catalog import isolated_catalog_registration, register_integration

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO = Path(__file__).resolve().parents[3]


def _enforced():
    # Before the closure the scope does not exist; the nullcontext keeps the probe runnable (red, not an import error).
    scope = getattr(catalog, "enforced_registration_policy", None)
    return scope() if scope is not None else contextlib.nullcontext()


def _entry(slug: str, env_prefix: str | None = None) -> IntegrationEntry:
    return IntegrationEntry(
        slug=slug,
        categories=(IntegrationCategory.MESSAGE_BUS,),
        factory=lambda **_: object(),
        env_prefix=env_prefix,
    )


def test_plg07_registry_layout_slug_is_registered() -> None:
    sink: dict[str, IntegrationEntry] = {}
    with _enforced(), isolated_catalog_registration(sink):
        register_integration(_entry("kafka", "KAFKA"))
    assert "kafka" in sink


def test_plg07_registry_non_layout_slug_is_refused() -> None:
    sink: dict[str, IntegrationEntry] = {}
    with _enforced(), isolated_catalog_registration(sink):
        with pytest.raises(ValueError, match="outside the provider layout"):
            register_integration(_entry("rogue_pkg"))
    assert not sink


def test_plg07_registry_override_of_another_providers_slug_is_refused() -> None:
    sink: dict[str, IntegrationEntry] = {}
    with _enforced(), isolated_catalog_registration(sink):
        register_integration(_entry("kafka", "KAFKA"))
        with pytest.raises(ValueError, match="belongs to another provider"):
            register_integration(_entry("kafka", "ROGUE"), override=True)
    assert sink["kafka"].env_prefix == "KAFKA"


def test_plg07_registry_override_of_the_owning_row_is_allowed() -> None:
    sink: dict[str, IntegrationEntry] = {}
    with _enforced(), isolated_catalog_registration(sink):
        register_integration(_entry("kafka", "KAFKA"))
        register_integration(_entry("kafka", "KAFKA"), override=True)
    assert "kafka" in sink


def test_plg07_registry_test_scope_lifts_the_policy() -> None:
    sink: dict[str, IntegrationEntry] = {}
    with catalog.unrestricted_registration_for_tests(), isolated_catalog_registration(sink):
        register_integration(_entry("rogue_pkg"))
        register_integration(_entry("rogue_pkg", "OTHER"), override=True)
    assert "rogue_pkg" in sink


def test_plg07_registry_test_scope_is_not_used_by_production_code() -> None:
    offenders = []
    for tier in ("intergrax", "agents", "applications"):
        for path in (_REPO / tier).rglob("*.py"):
            if path.name == "catalog.py" and path.parent.name == "registry" and tier == "intergrax":
                continue
            if "unrestricted_registration_for_tests" in path.read_text(encoding="utf-8", errors="ignore"):
                offenders.append(path.relative_to(_REPO).as_posix())
    assert not offenders
