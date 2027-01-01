# © Artur Czarnecki. All rights reserved.

"""SFP-S16-01: the register is computed from the records, says what is missing and hides nothing."""

from __future__ import annotations

import pytest

from agents.scenario_factory.persistence import SfxScope, sfx_artifact_id
from agents.scenario_factory.register import RegisterRefused, declare_owner
from agents.scenario_factory.tests.register.support import AT, AUTHOR, FOREIGN, SCOPE, WORK_ITEM, World

pytestmark = pytest.mark.unit


def _full(world: World) -> None:
    world.scenario(SCOPE, "alpha")
    world.deployed(SCOPE, "alpha")
    world.qualified(SCOPE, "alpha")
    declare_owner(
        world.records,
        SCOPE,
        scenario_id="alpha",
        work_item_id=WORK_ITEM,
        customer_owner=AUTHOR,
        actor=AUTHOR,
        at=AT,
    )


def test_the_register_says_what_the_customer_has(world: World) -> None:
    _full(world)

    (entry,) = world.register().scenarios

    assert (entry.scenario_id, entry.package_id, entry.package_version) == ("alpha", "pkg.alpha", "1.0.0")
    assert (entry.lifecycle_state, entry.listing_state, entry.retired) == ("APPROVED", "listed", False)
    assert entry.customer_owner == AUTHOR
    assert [item.item_id for item in entry.needs or ()] == ["invoice"]
    assert [item.item_id for item in entry.produces or ()] == ["decision"]
    assert [item.deployment_id for item in entry.deployments] == ["dep-1"]
    (used,) = entry.integrations
    assert (used.system_name, used.operation_ids, used.basis) == ("Synthetic ERP", ("read_orders",), "QUALIFIED_HERE")
    assert (used.approved, used.connection_state) == (True, "ACTIVE")
    assert world.register().complete


def test_a_rebuild_gives_the_same_content_and_digest(world: World) -> None:
    _full(world)

    first, second = world.register(), world.register()

    assert first == second and first.canonical_digest == second.canonical_digest
    world.listed(SCOPE, "gamma")
    assert world.register().canonical_digest != first.canonical_digest


def test_an_undeclared_owner_is_reported_as_not_declared(world: World) -> None:
    world.scenario(SCOPE, "alpha")

    assert world.register().scenarios[0].customer_owner is None


def test_an_owner_is_a_person_of_an_existing_scenario(world: World) -> None:
    world.state(SCOPE, "alpha")
    agent = AUTHOR.model_copy(update={"actor_kind": "AGENT"})
    for scenario_id, owner, code in (("alpha", agent, "invalid_owner"), ("ghost", AUTHOR, "unknown_scenario")):
        with pytest.raises(RegisterRefused) as refused:
            declare_owner(
                world.records,
                SCOPE,
                scenario_id=scenario_id,
                work_item_id=WORK_ITEM,
                customer_owner=owner,
                actor=AUTHOR,
                at=AT,
            )
        assert refused.value.code == f"sfx.register.{code}"


def test_a_retired_scenario_stays_visible_as_retired(world: World) -> None:
    world.scenario(SCOPE, "alpha", listing_state="retired")

    (entry,) = world.register().scenarios

    assert entry.retired and entry.listing_state == "retired"


def test_nothing_of_another_customer_is_in_the_register(world: World) -> None:
    _full(world)
    before = world.register()
    world.scenario(FOREIGN, "secret-plan")
    world.qualified(FOREIGN, "secret-plan")
    world.scenario(FOREIGN, "alpha", version="9.9.9")

    after = world.register()

    assert after == before
    assert "secret-plan" not in after.model_dump_json() and "9.9.9" not in after.model_dump_json()
    assert {entry.scenario_id for entry in world.register(FOREIGN).scenarios} == {"alpha", "secret-plan"}


def test_a_broken_record_of_another_customer_changes_nothing_here(world: World) -> None:
    _full(world)
    world.scenario(FOREIGN, "secret-plan")
    before = world.register()
    for artifact_id in world.records.workspace_artifact_ids(FOREIGN):
        _damage(world, artifact_id, FOREIGN)

    assert world.register() == before


def _damage(world: World, artifact_id: str, scope: SfxScope = SCOPE) -> None:
    """Delete the stored bytes of one record, found by its digest."""
    version = world.records.current_version_number(scope, artifact_id)
    stored = world.records._version(scope, artifact_id, version)
    assert stored is not None
    wanted = stored.content_ref.integrity_digest.removeprefix("sha256:")
    keys = [key for key in world.content.objects if wanted in key]
    assert keys
    for key in keys:
        del world.content.objects[key]


@pytest.mark.parametrize(
    ("artifact_id", "source"),
    [
        (sfx_artifact_id("alpha", "catalog-entry", "1-0-0"), "CATALOG"),
        (sfx_artifact_id("alpha", "blueprint"), "BLUEPRINT"),
        (sfx_artifact_id("alpha", "specification"), "SPECIFICATION"),
        (sfx_artifact_id("alpha", "deployment-record", "dep-1"), "DEPLOYMENT"),
        (sfx_artifact_id("alpha", "lifecycle"), "LIFECYCLE"),
        (sfx_artifact_id("alpha", "scenario-owner"), "OWNER"),
        (sfx_artifact_id("alpha", "connection-qualification", "erp"), "INTEGRATION"),
        (sfx_artifact_id("alpha", "system-inventory"), "INTEGRATION"),
    ],
)
def test_an_unreadable_source_is_named_and_the_scenario_stays(world: World, artifact_id: str, source: str) -> None:
    _full(world)
    _damage(world, artifact_id)

    register = world.register()

    assert not register.complete
    assert source in {gap.source for gap in register.gaps}
    assert {entry.scenario_id for entry in register.scenarios} == {"alpha"}


def test_a_deployed_version_without_catalog_entry_is_shown_and_named(world: World) -> None:
    world.state(SCOPE, "alpha")
    world.deployed(SCOPE, "alpha")

    register = world.register()

    (entry,) = register.scenarios
    assert (entry.package_version, entry.needs, entry.produces) == ("1.0.0", None, None)
    assert [gap.source for gap in register.gaps] == ["CATALOG"]


def test_a_missing_connection_is_named(world: World) -> None:
    _full(world)
    world.connections.items.clear()

    register = world.register()

    assert register.scenarios[0].integrations[0].connection_state == "UNKNOWN"
    assert [gap.source for gap in register.gaps] == ["CONNECTION"]


def test_a_changed_connection_is_shown_as_changed(world: World) -> None:
    _full(world)
    world.connections.change(configuration_version=2)

    assert world.register().scenarios[0].integrations[0].connection_state == "CHANGED"


def test_a_scenario_that_is_not_approved_has_no_approved_integration(world: World) -> None:
    world.state(SCOPE, "alpha", "BLUEPRINTED")
    world.qualified(SCOPE, "alpha")

    assert world.register().scenarios[0].integrations[0].approved is False
