# © Artur Czarnecki. All rights reserved.

"""Catalog sidecar: metadata only, tenant scoped, manifest untouched."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
from pydantic import ValidationError

from agents.scenario_factory import catalog, dossier
from agents.scenario_factory import contracts as c
from agents.scenario_factory.catalog import CatalogError, ScenarioCatalog
from agents.scenario_factory.engineering import generated_tree_digest
from agents.scenario_factory.persistence import SfxNotFound, SfxPersistenceError, SfxScopeViolation
from agents.scenario_factory.persistence.scope import CATALOG_WORK_ITEM
from agents.scenario_factory.tests.catalog.support import ACTOR, FOREIGN, SCENARIO, SCOPE, Chain, World, later
from agents.scenario_factory.tests.engineering.test_scaffold import blueprint_of_ref1, build_package
from agents.scenario_factory.tests.ref1_fixtures import build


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
    assert entry.scenario_work_item_id == chain.records["job"].work_item_id
    assert entry.work_item_id == CATALOG_WORK_ITEM != entry.scenario_work_item_id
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
    assert service.entries(SCOPE, include_retired=True) == (retired,)
    assert service.set_listing_state(SCOPE, state="retired", at=later(4), **change) == retired
    with pytest.raises(CatalogError, match="already_listed"):
        list_ref1(world, chain)
    with pytest.raises(CatalogError, match="state"):
        service.set_listing_state(SCOPE, state="deprecated", at=later(3), **change)


def test_the_sidecar_does_not_touch_the_application_manifest_or_registry() -> None:
    for package in (catalog, dossier):
        for source in Path(package.__file__ or "").parent.glob("*.py"):
            assert "intergrax.applications" not in source.read_text(encoding="utf-8"), source.name


@pytest.mark.parametrize("checksum", ["", "sha256:", None])
def test_an_entry_without_a_package_checksum_is_refused(checksum: str | None) -> None:
    with pytest.raises(ValidationError):
        build(c.ScenarioCatalogEntry, package_checksum=checksum)


def test_a_generated_package_stays_the_same_and_installable_after_it_is_retired() -> None:
    """The install is pinned by identity and checksum; the catalog changes neither (ADR-SFX-005)."""
    blueprint = blueprint_of_ref1()
    with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
        pinned = build_package(Path(first), blueprint).output
        before = {path: path.read_bytes() for path in Path(first).rglob("*") if path.is_file()}
        assert pinned.package is not None and before
        world = World()
        chain = world.chain(built=pinned.package)
        recorded = dict(world.content.objects)

        entry = list_ref1(world, chain)
        service = ScenarioCatalog(world.records)
        for minute, state in ((2, "deprecated"), (3, "retired")):
            service.set_listing_state(
                SCOPE,
                package_id=entry.package_id,
                package_version=entry.package_version,
                state=state,  # type: ignore[arg-type]
                reason="replaced",
                replacement_package_id=None,
                actor=ACTOR,
                at=later(minute),
            )

        assert {path: path.read_bytes() for path in Path(first).rglob("*") if path.is_file()} == before
        assert generated_tree_digest(Path(first)) == pinned.generated_tree_digest
        assert {key: world.content.objects[key] for key in recorded} == recorded
        found = service.lookup(SCOPE, entry.package_id, entry.package_version)
        assert found is not None and found.listing_state == "retired"
        again = build_package(Path(second), blueprint).output
        assert again.package == pinned.package
        assert again.generated_tree_digest == pinned.generated_tree_digest
        assert found.package_checksum == pinned.package.package_checksum


def test_the_catalog_work_item_holds_catalog_entries_and_nothing_else() -> None:
    world = World()
    chain = world.chain()
    entry = list_ref1(world, chain)
    foreign = build(c.ScenarioTestPlan, artifact_id=f"sfx:{SCENARIO}:test-plan-2", work_item_id=CATALOG_WORK_ITEM)

    with pytest.raises(SfxScopeViolation, match="catalog"):
        world.records.append(SCOPE, foreign)
    with pytest.raises(SfxScopeViolation, match="catalog"):
        world.put(build(c.ScenarioCatalogEntry, artifact_id=f"sfx:{SCENARIO}:catalog-entry:x"))

    assert ScenarioCatalog(world.records).entries(SCOPE) == (entry,)
