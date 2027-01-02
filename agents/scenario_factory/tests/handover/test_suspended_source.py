# © Artur Czarnecki. All rights reserved.

"""SFP-S16-04: a result of a suspended source is not used until a person resumes the source."""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.scenario_factory.deployment import IncidentService, SuspensionBoard
from agents.scenario_factory.handover import HandoverRefused, ResultReceiver
from agents.scenario_factory.tests.deployment.support import DurableStore
from agents.scenario_factory.tests.handover.support import Handover, linked
from agents.scenario_factory.tests.register.support import AUTHOR, SCOPE, World

pytestmark = pytest.mark.unit


class _Source:
    """``scn-a`` deployed, with its kill switch."""

    def __init__(self, world: World, tmp_path: Path, *chain: str) -> None:
        self.handover: Handover = linked(world, *chain)
        world.deployed(SCOPE, "scn-a")
        self.board = SuspensionBoard(DurableStore(tmp_path / "board.jsonl"))
        self.board.register(SCOPE, "scn-a", "dep-1")
        self.incidents = IncidentService(records=world.records, board=self.board, clock=self.handover.clock)
        self.handover.receiver = ResultReceiver(
            records=world.records, content=self.handover.content, clock=self.handover.clock, board=self.board
        )

    def suspend(self) -> None:
        self.incidents.suspend(SCOPE, "scn-a", "dep-1", cause_code="wrong-results", suspended_by=AUTHOR)

    def resume(self) -> None:
        self.incidents.resume(SCOPE, "scn-a", "dep-1", resumed_by=AUTHOR, reason_code="cause-fixed")

    def require_step(self) -> None:
        self.handover.receiver.require_step(SCOPE, "scn-b", run_id="run-1")


def _refused(code: str, call: object) -> None:
    with pytest.raises(HandoverRefused) as refused:
        call()  # type: ignore[operator]
    assert refused.value.code == code


def test_take_refuses_while_the_source_is_suspended_and_works_after_the_resume(world: World, tmp_path: Path) -> None:
    source = _Source(world, tmp_path)
    source.handover.publish()
    source.suspend()

    _refused("sfx.handover.source_suspended", source.handover.take)
    source.resume()

    assert source.handover.take()[0].version == 1


def test_a_run_that_took_the_result_stops_while_the_source_is_suspended(world: World, tmp_path: Path) -> None:
    source = _Source(world, tmp_path)
    source.handover.publish()
    source.handover.take()
    source.require_step()
    source.suspend()

    _refused("sfx.handover.source_suspended", source.require_step)
    _refused("sfx.handover.source_suspended", source.handover.take)
    source.resume()

    source.require_step()
    source.handover.take()


def test_a_result_withdrawn_during_the_suspension_stays_refused(world: World, tmp_path: Path) -> None:
    source = _Source(world, tmp_path)
    source.handover.publish()
    source.handover.take()
    source.suspend()
    source.handover.withdraw()
    source.resume()

    _refused("sfx.handover.withdrawn", source.require_step)
    _refused("sfx.handover.withdrawn", source.handover.take)


def test_a_result_made_from_a_suspended_source_is_refused_too(world: World, tmp_path: Path) -> None:
    source = _Source(world, tmp_path, "scn-a", "scn-b", "scn-c")
    source.handover.publish()
    source.handover.take()
    source.handover.publish("scn-b", run_id="run-1")
    source.suspend()

    _refused("sfx.handover.source_suspended", lambda: source.handover.take("scn-c", "scn-b"))


def test_a_deployed_source_is_not_used_without_its_suspension_state(world: World, tmp_path: Path) -> None:
    source = _Source(world, tmp_path)
    source.handover.publish()
    for board, code in (
        (None, "sfx.handover.no_board"),
        (SuspensionBoard(DurableStore(tmp_path / "empty.jsonl")), "sfx.handover.source_state_unknown"),
    ):
        source.handover.receiver = ResultReceiver(
            records=world.records, content=source.handover.content, clock=source.handover.clock, board=board
        )
        _refused(code, source.handover.take)
