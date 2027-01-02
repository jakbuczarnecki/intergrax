# © Artur Czarnecki. All rights reserved.

"""SFP-S16-02: the kill switch stops at once and then names the dependents."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from agents.scenario_factory.contracts import PrincipalRef
from agents.scenario_factory.deployment import IncidentRecord, IncidentService, SuspensionBoard
from agents.scenario_factory.links import LinkRefused, dependents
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


def _suspend(service: IncidentService, by: PrincipalRef = AUTHOR) -> IncidentRecord:
    return service.suspend(SCOPE, "scn-a", "dep-1", cause_code="wrong-results", suspended_by=by)


@pytest.fixture
def board(tmp_path: Path) -> SuspensionBoard:
    return SuspensionBoard(DurableStore(tmp_path / "board.jsonl"))


@pytest.mark.parametrize("by", [AUTHOR, AUTOMATION], ids=["person", "automation"])
def test_the_first_request_stops_and_then_says_who_is_hit(
    world: World, board: SuspensionBoard, by: PrincipalRef
) -> None:
    _linked(world)

    incident = _suspend(_service(world, board), by)

    assert board.holder(SCOPE, "scn-a", "dep-1") == incident.incident_id
    assert incident.dependents == ("scn-b",)
    assert _service(world, board).current(SCOPE, "scn-a", incident.incident_id).dependents == ("scn-b",)


@pytest.mark.parametrize("failure", [OSError("gone"), LinkRefused("sfx.links.source_unreadable", "damaged")])
def test_the_stop_succeeds_when_the_dependents_cannot_be_read(
    world: World, board: SuspensionBoard, failure: Exception
) -> None:
    _linked(world)
    service = _service(world, board)

    def fail(*_: object) -> tuple[str, ...]:
        assert board.holder(SCOPE, "scn-a", "dep-1") is not None  # the stop holds before anything is read
        raise failure

    with patch.object(dependents, "dependents_of", fail):
        incident = _suspend(service)

    assert board.holder(SCOPE, "scn-a", "dep-1") == incident.incident_id
    assert incident.dependents is None
    later = service.assess(SCOPE, "scn-a", incident.incident_id, assessed_by=AUTHOR)
    assert later.dependents == ("scn-b",)
