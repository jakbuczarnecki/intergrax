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
            qualification_record_ref=chain.ref("qualification"),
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
        list_ref1(world, chain, qualification_record_ref=chain.ref("qualification").model_copy(update={"version": 9}))
    with pytest.raises((CatalogError, SfxPersistenceError)):
        list_ref1(
            world,
            chain,
            qualification_record_ref=chain.ref("qualification").model_copy(
                update={"canonical_digest": "sha256:" + "0" * 64}
            ),
        )


@pytest.mark.parametrize(
    "change",
    [
        {"qualification_level": "SANDBOX_TESTED", "verifier": None},
        {"verdict": "FAIL"},
        None,
    ],
    ids=["only tested", "failed", "superseded"],
)
def test_only_the_current_passing_certification_is_listed(change: dict[str, object] | None) -> None:
    world = World()
    chain = world.chain()
    first = chain.records["qualification"]
    second = world.put(type(first).sealed(**{**_unsealed(first), "version": 2, **(change or {})}))
    reference = first.artifact_ref() if change is None else second.artifact_ref()
    with pytest.raises(CatalogError, match="not_certified"):
        list_ref1(world, chain, qualification_record_ref=reference)
    assert ScenarioCatalog(world.records).entries(SCOPE) == ()


def _unsealed(record: c.SfxArtifactRecord) -> dict[str, object]:
    return {name: value for name, value in dict(record).items() if name != "canonical_digest"}


def test_a_package_version_is_listed_once_and_retired_is_final() -> None:
    world = World()
    chain = world.chain()
    entry = list_ref1(world, chain)
    assert list_ref1(world, chain, at=later(5)) == entry
    with pytest.raises(CatalogError, match="already_listed"):
        list_ref1(world, chain, title="Another title")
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
    assert service.set_listing_state(SCOPE, state="retired", at=later(4), **change) == retired
    with pytest.raises(CatalogError, match="already_listed"):
        list_ref1(world, chain)
    with pytest.raises(CatalogError, match="state"):
        service.set_listing_state(SCOPE, state="deprecated", at=later(3), **change)


def test_the_sidecar_does_not_touch_the_application_manifest_or_registry() -> None:
    for package in (catalog, dossier):
        for source in Path(package.__file__ or "").parent.glob("*.py"):
            assert "intergrax.applications" not in source.read_text(encoding="utf-8"), source.name
