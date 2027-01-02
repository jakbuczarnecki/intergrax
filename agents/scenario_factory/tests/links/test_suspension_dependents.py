# © Artur Czarnecki. All rights reserved.

"""SFP-S16-02: a person who suspends a scenario that others use names them first."""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.scenario_factory.contracts import PrincipalRef
from agents.scenario_factory.deployment import DeploymentRefused, IncidentService, SuspensionBoard
from agents.scenario_factory.tests.deployment.support import DurableStore
from agents.scenario_factory.tests.links.support import confirm, offer, specify, use
from agents.scenario_factory.tests.register.support import AT, AUTHOR, SCOPE, World

pytestmark = pytest.mark.unit

AUTOMATION = PrincipalRef(principal_id="monitor-1", actor_kind="SYSTEM")


def _linked(world: World) -> None:
    specify(world, "scn-a", outputs=("invoice",))
    specify(world, "scn-b")
    confirm(world, "scn-a", offers=(offer("invoice"),))
    confirm(world, "scn-b", uses=(use("scn-a", "invoice"),))
    world.deployed(SCOPE, "scn-a")


def _service(world: World, board: SuspensionBoard) -> IncidentService:
    return IncidentService(records=world.records, board=board, clock=lambda: AT)


def _suspend(service: IncidentService, by: PrincipalRef, accepted: tuple[str, ...] = ()) -> object:
    return service.suspend(
        SCOPE, "scn-a", "dep-1", cause_code="wrong-results", suspended_by=by, accepted_dependents=accepted
    )


def test_a_person_names_the_dependents_before_the_stop(world: World, tmp_path: Path) -> None:
    _linked(world)
    board = SuspensionBoard(DurableStore(tmp_path / "board.jsonl"))
    service = _service(world, board)

    with pytest.raises(DeploymentRefused) as refused:
        _suspend(service, AUTHOR)
    assert refused.value.code == "sfx.suspension.dependents" and "scn-b" in str(refused.value)
    assert board.holder(SCOPE, "scn-a", "dep-1") is None

    _suspend(service, AUTHOR, ("scn-b",))
    assert board.holder(SCOPE, "scn-a", "dep-1") is not None


def test_the_automatic_safety_stop_is_never_delayed(world: World, tmp_path: Path) -> None:
    _linked(world)
    board = SuspensionBoard(DurableStore(tmp_path / "board.jsonl"))

    _suspend(_service(world, board), AUTOMATION)

    assert board.holder(SCOPE, "scn-a", "dep-1") is not None
