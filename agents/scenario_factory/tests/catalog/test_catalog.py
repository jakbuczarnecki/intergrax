# © Artur Czarnecki. All rights reserved.

"""Catalog sidecar: metadata only, tenant scoped, manifest untouched."""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.scenario_factory import catalog, dossier
from agents.scenario_factory import contracts as c
from agents.scenario_factory.catalog import CatalogError, ScenarioCatalog
from agents.scenario_factory.persistence import SfxNotFound, SfxPersistenceError
from agents.scenario_factory.tests.catalog.support import ACTOR, FOREIGN, SCENARIO, SCOPE, Chain, World, later


def list_ref1(world: World, chain: Chain, **overrides: object) -> c.ScenarioCatalogEntry:
    arguments: dict[str, object] = {
        "scenario_id": SCENARIO,
        "engineering_job_ref": chain.ref("job"),
        "blueprint_ref": chain.ref("blueprint"),
        "qualification_record_ref": chain.ref("qualification"),
        "title": "Invoice matching",
        "summary": "LAB sandbox",
        "tags": ("finance",),
        "actor": ACTOR,
        "at": later(1),
        **overrides,
    }
    return ScenarioCatalog(world.records).list_package(SCOPE, **arguments)  # type: ignore[arg-type]


def test_the_entry_takes_package_identity_from_the_recorded_job() -> None:
    world = World()
    chain = world.chain()
    entry = list_ref1(world, chain)
    assert entry.package_checksum == chain.records["job"].output.package.package_checksum
    assert entry.certification_scope == "SANDBOX_ONLY"
    assert ScenarioCatalog(world.records).entries(SCOPE) == (entry,)


def test_listing_and_lookup_are_tenant_scoped() -> None:
    world = World()
    entry = list_ref1(world, world.chain())
    service = ScenarioCatalog(world.records)
    assert service.entries(FOREIGN) == ()
    assert service.lookup(FOREIGN, entry.package_id, entry.package_version) is None


def test_a_foreign_tenant_cannot_list_recorded_artifacts() -> None:
    world = World()
    chain = world.chain()
    with pytest.raises(SfxPersistenceError):
        ScenarioCatalog(world.records).list_package(
            FOREIGN,
            scenario_id=SCENARIO,
            engineering_job_ref=chain.ref("job"),
            blueprint_ref=chain.ref("blueprint"),
            qualification_record_ref=None,
            title="t",
            summary="s",
            tags=(),
            actor=ACTOR,
            at=later(1),
        )


def test_an_unknown_or_tampered_reference_is_refused() -> None:
    world = World()
    chain = world.chain()
    with pytest.raises(SfxNotFound):
        list_ref1(
            world,
            chain,
            blueprint_ref=chain.ref("blueprint"),
            engineering_job_ref=chain.ref("job").model_copy(update={"version": 9}),
        )
    with pytest.raises((CatalogError, SfxPersistenceError)):
        list_ref1(
            world,
            chain,
            blueprint_ref=chain.ref("blueprint").model_copy(update={"canonical_digest": "sha256:" + "0" * 64}),
        )


def test_a_package_version_is_listed_once_and_retired_is_final() -> None:
    world = World()
    chain = world.chain()
    entry = list_ref1(world, chain)
    with pytest.raises(CatalogError, match="already_listed"):
        list_ref1(world, chain)
    service = ScenarioCatalog(world.records)
    change = {
        "package_id": entry.package_id,
        "package_version": entry.package_version,
        "reason": "replaced",
        "replacement_package_id": None,
        "actor": ACTOR,
    }
    retired = service.set_listing_state(SCOPE, state="retired", at=later(2), **change)
    assert retired.version == 2 and service.entries(SCOPE) == ()
    with pytest.raises(CatalogError, match="state"):
        service.set_listing_state(SCOPE, state="deprecated", at=later(3), **change)


def test_the_sidecar_does_not_touch_the_application_manifest_or_registry() -> None:
    for package in (catalog, dossier):
        for source in Path(package.__file__ or "").parent.glob("*.py"):
            assert "intergrax.applications" not in source.read_text(encoding="utf-8"), source.name
