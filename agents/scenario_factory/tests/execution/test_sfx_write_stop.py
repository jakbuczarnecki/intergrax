# © Artur Czarnecki. All rights reserved.

"""SFP-S11-05 at the governed write path: no write starts after a suspension; one in progress ends known."""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.scenario_factory.deployment import SuspensionBoard
from agents.scenario_factory.deployment.partitions import suspension_partition
from agents.scenario_factory.execution.errors import ActionRefused
from agents.scenario_factory.execution.write_ports import ConnectorError, DryRunResult, LookupStatus, WriteRequest
from agents.scenario_factory.tests.deployment.support import DurableStore
from agents.scenario_factory.tests.execution.write_support import SCOPE, World

pytestmark = pytest.mark.unit

INCIDENT = "inc-1"
DEPLOYMENT = "dep-1"


def world_with_board(tmp_path: Path) -> tuple[World, SuspensionBoard]:
    board = SuspensionBoard(DurableStore(tmp_path / "state.jsonl"))
    world = World(tmp_path, stop=board)
    board.register(SCOPE, world.inventory.scenario_id, DEPLOYMENT)
    return world, board


def stop(world: World, board: SuspensionBoard) -> None:
    board.suspend(SCOPE, world.inventory.scenario_id, DEPLOYMENT, INCIDENT)


def states(world: World, board: SuspensionBoard) -> list[str]:
    rows = board.journal.write_rows(suspension_partition(SCOPE, world.inventory.scenario_id))
    return [str(row["state"]) for row in rows.values()]


async def test_a_suspension_made_after_every_check_still_stops_the_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world, board = world_with_board(tmp_path)
    proposal = world.propose()
    approval = world.approve(proposal)
    dry_run = world.system.dry_run

    def suspend_during_the_last_check(request: WriteRequest) -> DryRunResult:
        stop(world, board)
        return dry_run(request)

    monkeypatch.setattr(world.system, "dry_run", suspend_during_the_last_check)

    with pytest.raises(ActionRefused) as caught:
        await world.execute(proposal, approval)

    assert caught.value.code == "sfx.suspension.suspended"
    assert world.system.writes == 0
    assert states(world, board) == ["REFUSED"]


async def test_no_write_and_no_compensation_begins_while_suspended(tmp_path: Path) -> None:
    world, board = world_with_board(tmp_path)
    proposal = world.propose()
    approval = world.approve(proposal)
    assert (await world.execute(proposal, approval)).status == "APPLIED"
    stop(world, board)

    with pytest.raises(ActionRefused) as caught:
        await world.compensate(proposal, approval)

    assert caught.value.code == "sfx.suspension.suspended"
    assert world.compensation.inputs == []


async def test_a_write_in_progress_ends_done(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    world, board = world_with_board(tmp_path)
    proposal = world.propose()
    approval = world.approve(proposal)
    apply = world.system.apply

    def suspend_in_the_middle(request: WriteRequest, *, idempotency_key: str) -> None:
        stop(world, board)
        apply(request, idempotency_key=idempotency_key)

    monkeypatch.setattr(world.system, "apply", suspend_in_the_middle)

    assert (await world.execute(proposal, approval)).status == "APPLIED"
    assert states(world, board) == ["DONE"]


async def test_a_write_with_an_unknown_outcome_is_not_repeated_blind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world, board = world_with_board(tmp_path)
    proposal = world.propose()
    approval = world.approve(proposal)
    calls: list[str] = []

    def lost(request: WriteRequest, *, idempotency_key: str) -> None:
        calls.append(idempotency_key)
        stop(world, board)
        raise ConnectorError("erp.timeout", "no answer")

    monkeypatch.setattr(world.system, "apply", lost)
    monkeypatch.setattr(world.system, "lookup", lambda key: LookupStatus.UNKNOWN)

    assert (await world.execute(proposal, approval)).status == "UNKNOWN"
    assert states(world, board) == ["OUTCOME_UNKNOWN"]

    board.lift(SCOPE, world.inventory.scenario_id, DEPLOYMENT, INCIDENT)
    assert (await world.execute(proposal, approval)).status == "UNKNOWN"
    assert len(calls) == 1


async def test_a_write_refused_by_the_system_ends_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    world, board = world_with_board(tmp_path)
    proposal = world.propose()
    approval = world.approve(proposal)

    def rejected(request: WriteRequest, *, idempotency_key: str) -> None:
        raise ConnectorError("erp.rejected", "no")

    monkeypatch.setattr(world.system, "apply", rejected)

    assert (await world.execute(proposal, approval)).status == "NOT_APPLIED"
    assert states(world, board) == ["REFUSED"]
