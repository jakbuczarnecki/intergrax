# © Artur Czarnecki. All rights reserved.

"""SFP-S16-02: a person confirms, circles are refused, a changed output names every dependent first."""

from __future__ import annotations

from typing import Any

import pytest
from intergrax.contracts.human_approver import HumanApproverAuthMode

from agents.scenario_factory.blueprint import ApprovalError
from agents.scenario_factory.links import LinkRefused, ScenarioLinkDeclaration, propose_links
from agents.scenario_factory.persistence import sfx_artifact_id
from agents.scenario_factory.tests.blueprint.support import evidence
from agents.scenario_factory.tests.links.support import confirm, offer, specify, use
from agents.scenario_factory.tests.register.support import SCOPE, World

pytestmark = pytest.mark.unit


def _refused(code: str, world: World, scenario_id: str, **arguments: Any) -> LinkRefused:
    with pytest.raises(LinkRefused) as refused:
        confirm(world, scenario_id, **arguments)
    assert refused.value.code == code, str(refused.value)
    return refused.value


def _version(world: World, scenario_id: str) -> int:
    return world.records.current_version_number(SCOPE, sfx_artifact_id(scenario_id, "link-declaration"))


def _chain(world: World) -> None:
    """``scn-b`` uses ``scn-a``; ``scn-c`` uses ``scn-b``; ``scn-d`` uses nothing."""
    specify(world, "scn-a", outputs=("invoice", "extra"))
    specify(world, "scn-b", outputs=("invoice",))
    specify(world, "scn-c")
    specify(world, "scn-d")
    confirm(world, "scn-a", offers=(offer("invoice"),))
    confirm(world, "scn-b", offers=(offer("invoice"),), uses=(use("scn-a", "invoice"),))
    confirm(world, "scn-c", uses=(use("scn-b", "invoice"),))
    confirm(world, "scn-d")


def test_only_an_identity_provider_person_confirms(world: World) -> None:
    specify(world, "scn-a")

    with pytest.raises(ApprovalError) as refused:
        confirm(world, "scn-a", approver=evidence(auth_mode=HumanApproverAuthMode.API_KEY))

    assert refused.value.code == "sfx.approval.not_attributable"
    assert _version(world, "scn-a") == 0


def test_the_statement_is_explicit_and_repeating_it_stores_nothing(world: World) -> None:
    specify(world, "scn-a")
    specify(world, "scn-b", outputs=("invoice",))

    _refused("sfx.links.invalid", world, "scn-a", states_no_links=False)
    _refused("sfx.links.invalid", world, "scn-a", uses=(use("scn-b", "invoice"),), states_no_links=True)
    _refused("sfx.links.invalid", world, "scn-a", uses=(use("scn-a", "decision"),))
    first = confirm(world, "scn-a")

    assert confirm(world, "scn-a") == first
    assert _version(world, "scn-a") == 1


@pytest.mark.parametrize(
    ("link", "code"),
    [
        (use("scn-x", "invoice"), "sfx.links.unknown_source"),
        (use("scn-a", "ghost"), "sfx.links.output_not_offered"),
        (use("scn-a", "invoice", meaning="something else"), "sfx.links.meaning_differs"),
        (use("scn-a", "invoice", input_id="ghost"), "sfx.links.unknown_input"),
    ],
)
def test_a_link_must_name_what_exists_and_means_the_same(world: World, link: Any, code: str) -> None:
    specify(world, "scn-a", outputs=("invoice",))
    specify(world, "scn-b")

    _refused(code, world, "scn-b", uses=(link,))


def test_an_offered_result_is_an_output_of_the_specification(world: World) -> None:
    specify(world, "scn-a")

    _refused("sfx.links.unknown_output", world, "scn-a", offers=(offer("ghost"),))


@pytest.mark.parametrize("length", [2, 3])
def test_a_circle_of_links_is_refused(world: World, length: int) -> None:
    names = [f"scn-{index}" for index in range(length)]
    for name in names:
        specify(world, name, inputs=("invoice",), outputs=("invoice",))
    for user, source in zip(names[1:], names, strict=False):
        confirm(world, user, offers=(offer("invoice"),), uses=(use(source, "invoice"),))

    _refused("sfx.links.circle", world, names[0], offers=(offer("invoice"),), uses=(use(names[-1], "invoice"),))


@pytest.mark.parametrize("offers", [(), (offer("invoice", meaning="net amount only"),), (offer("extra"),)])
def test_a_changed_or_removed_output_names_direct_and_indirect_dependents(world: World, offers: Any) -> None:
    _chain(world)

    refused = _refused("sfx.links.breaks_dependents", world, "scn-a", offers=offers)

    assert refused.dependents == ("scn-b", "scn-c")
    assert "scn-b" in str(refused) and "scn-c" in str(refused)
    assert _version(world, "scn-a") == 1


def test_the_change_is_accepted_only_by_naming_exactly_the_dependents(world: World) -> None:
    _chain(world)

    _refused("sfx.links.breaks_dependents", world, "scn-a", accepted_dependents=("scn-b",))
    _refused("sfx.links.breaks_dependents", world, "scn-a", accepted_dependents=("scn-b", "scn-c", "scn-d"))
    stored = confirm(world, "scn-a", accepted_dependents=("scn-c", "scn-b"))

    assert stored.offers == ()


def test_a_new_output_breaks_nothing(world: World) -> None:
    _chain(world)

    stored = confirm(world, "scn-a", offers=(offer("invoice"), offer("extra")))

    assert stored.version == 2


def test_a_scenario_without_a_declaration_names_its_users_too(world: World) -> None:
    specify(world, "scn-a", outputs=("invoice",))
    specify(world, "scn-b")
    confirm(world, "scn-b", uses=(use("scn-a", "invoice"),))

    refused = _refused("sfx.links.breaks_dependents", world, "scn-a")

    assert refused.dependents == ("scn-b",)


def test_the_register_proposes_and_stores_nothing(world: World) -> None:
    world.listed(SCOPE, "scn-a")
    spec = specify(world, "scn-b", inputs=("decision", "invoice"))

    proposals = propose_links(world.register(), spec)

    assert [(item.source_scenario_id, item.output_id, item.input_id) for item in proposals] == [
        ("scn-a", "decision", "decision")
    ]
    assert world.records.current(SCOPE, sfx_artifact_id("scn-b", "link-declaration"), ScenarioLinkDeclaration) is None
