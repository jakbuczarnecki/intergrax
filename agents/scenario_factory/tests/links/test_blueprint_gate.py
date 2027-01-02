# © Artur Czarnecki. All rights reserved.

"""SFP-S16-02: a customer with other scenarios gets no blueprint until it states its links."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agents.scenario_factory import contracts as c
from agents.scenario_factory.canonical import canonical_json_bytes
from agents.scenario_factory.links import LinkRefused, require_link_declaration
from agents.scenario_factory.persistence import sfx_artifact_id
from agents.scenario_factory.services import commands
from agents.scenario_factory.services.policy import SfxRequestContext
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.services.product import _store_blueprint
from agents.scenario_factory.tests.blueprint.support import composed
from agents.scenario_factory.tests.links.support import confirm, offer, specify, use
from agents.scenario_factory.tests.register.support import AT, FOREIGN, SCOPE, World
from agents.scenario_factory.tests.resolution.support import catalog, claims

pytestmark = pytest.mark.unit


def _refusal(code: str, world: World, specification: c.BusinessScenarioSpecification) -> LinkRefused:
    with pytest.raises(LinkRefused) as refused:
        require_link_declaration(world.records, SCOPE, specification)
    assert refused.value.code == code, str(refused.value)
    return refused.value


def _store(world: World, scenario_id: str) -> c.ScenarioBlueprint:
    """The product step that creates blueprints, over the real store."""
    ports = SfxPorts(records=world.records, capability_catalog=catalog(), clock=lambda: AT)
    command = commands.StoreBlueprintCommand(workspace_id=SCOPE.workspace_id, scenario_id=scenario_id, claims=claims())
    context = SfxRequestContext(door="MCP", tenant_id=SCOPE.tenant_id, principal_id="user-composer", credential="NONE")
    _store_blueprint(ports, command, context)
    artifact_id = sfx_artifact_id(scenario_id, "blueprint")
    stored = world.records.current(SCOPE, artifact_id, c.ScenarioBlueprint)
    assert stored is not None
    return stored


def test_the_first_scenario_of_a_customer_needs_no_declaration(world: World) -> None:
    assert require_link_declaration(world.records, SCOPE, specify(world, "scn-a")) is None


def test_the_blueprint_step_refuses_a_second_scenario_without_a_statement(world: World) -> None:
    specify(world, "scn-a")
    specify(world, "ref1")

    with pytest.raises(LinkRefused) as refused:
        _store(world, "ref1")

    assert refused.value.code == "sfx.links.undeclared"
    assert world.records.current(SCOPE, sfx_artifact_id("ref1", "blueprint"), c.ScenarioBlueprint) is None


def test_the_stated_absence_of_links_is_part_of_the_blueprint(world: World) -> None:
    specify(world, "scn-a")
    specify(world, "ref1")
    declaration = confirm(world, "ref1")

    blueprint = _store(world, "ref1")

    assert declaration.states_no_links
    assert blueprint.link_declaration_ref == declaration.artifact_ref()


def test_declared_links_are_part_of_the_blueprint(world: World) -> None:
    specify(world, "scn-a", outputs=("invoice",))
    spec = specify(world, "scn-b")
    declaration = confirm(world, "scn-b", uses=(use("scn-a", "invoice"),))

    assert require_link_declaration(world.records, SCOPE, spec) == declaration.artifact_ref()


def test_a_newer_specification_needs_its_own_statement(world: World) -> None:
    specify(world, "scn-a")
    specify(world, "scn-b")
    confirm(world, "scn-b")

    newer = specify(world, "scn-b", version=2, outputs=("decision", "reason"))

    _refusal("sfx.links.undeclared", world, newer)


def test_a_retired_scenario_is_not_a_scenario_to_link_with(world: World) -> None:
    world.listed(SCOPE, "scn-old", listing_state="retired")

    assert require_link_declaration(world.records, SCOPE, specify(world, "scn-b")) is None


def test_scenarios_of_another_customer_neither_count_nor_link(world: World) -> None:
    specify(world, "scn-a", outputs=("invoice",), scope=FOREIGN)
    spec = specify(world, "scn-b")

    assert require_link_declaration(world.records, SCOPE, spec) is None
    with pytest.raises(LinkRefused) as refused:
        confirm(world, "scn-b", uses=(use("scn-a", "invoice"),))
    assert refused.value.code == "sfx.links.unknown_source"


def test_an_unreadable_declaration_of_a_neighbour_is_a_refusal(world: World) -> None:
    neighbour = specify(world, "scn-a", outputs=("invoice",))
    spec = specify(world, "scn-c")
    confirm(world, "scn-c")
    # Something else lies where the neighbour's declaration belongs.
    damaged = neighbour.model_dump(exclude={"canonical_digest"})
    damaged["artifact_id"] = sfx_artifact_id("scn-a", "link-declaration")
    world.put(SCOPE, c.BusinessScenarioSpecification.sealed(**damaged))

    _refusal("sfx.links.source_unreadable", world, spec)


def test_blueprints_made_before_the_field_stay_readable_byte_for_byte() -> None:
    old = composed().blueprint

    assert b"link_declaration_ref" not in canonical_json_bytes(old)
    assert c.ScenarioBlueprint.model_validate_json(old.model_dump_json()) == old


@pytest.mark.parametrize("extra", ["approval_ref", "authority_level", "credential_ref", "permissions"])
def test_a_link_carries_no_approval_right_or_credential(extra: str) -> None:
    with pytest.raises(ValidationError):
        type(use("scn-a", "invoice")).model_validate({**use("scn-a", "invoice").model_dump(), extra: "x"})
    with pytest.raises(ValidationError):
        type(offer("invoice")).model_validate({**offer("invoice").model_dump(), extra: "x"})
