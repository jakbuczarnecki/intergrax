# © Artur Czarnecki. All rights reserved.

"""Pause, stop, resume, revoke and revocation races."""

from __future__ import annotations

import json
from collections.abc import Callable
from unittest.mock import patch

import pytest
from intergrax.contracts.collaborative_work import PrincipalKind

from agents.scenario_factory.mission import (
    MISSION_OPERATIONS,
    MissionCommand,
    MissionRefused,
    mission_handlers,
)
from agents.scenario_factory.services.catalog import CORE_CATALOG
from agents.scenario_factory.services.errors import SfxError
from agents.scenario_factory.tests.blueprint.support import evidence, principal
from agents.scenario_factory.tests.mission.support import (
    ADDRESS,
    AGENT,
    MISSION,
    SCENARIO,
    SCOPE,
    WORK_ITEM,
    World,
)


def _human() -> dict[str, object]:
    return {"approver": evidence(), "principal": principal()}


def test_revocation_between_steps(world: World) -> None:
    world.steps(2)
    champion = world.mission().champion_candidate_id
    world.revoke()
    assert world.control.status(SCOPE, ADDRESS).state == "PAUSED"
    assert world.step().action == "IDLE"
    assert world.runner.runs == []
    assert world.mission().champion_candidate_id == champion


@pytest.mark.parametrize("effect", ["engineering", "runner"])
def test_revocation_during_an_effect(world: World, effect: str) -> None:
    double = world.engineering if effect == "engineering" else world.runner
    double.during.append(world.revoke)
    result = world.drive()
    assert result.state == "PAUSED"
    assert len(world.engineering.submitted) == 1
    assert len(world.runner.runs) == (1 if effect == "runner" else 0)
    assert all(state != "OPEN" for _, state, _ in world.uses())
    assert world.step().action == "IDLE"


def test_pause_and_resume(world: World) -> None:
    world.steps(1)
    world.control.pause(SCOPE, ADDRESS, reason="look", by=AGENT)
    assert world.step().action == "IDLE"
    assert world.engineering.submitted == []
    world.control.resume(SCOPE, ADDRESS, reason="go", **_human())  # type: ignore[arg-type]
    assert world.drive().state == "ACCEPTANCE_MET"


def test_resume_needs_a_human(world: World) -> None:
    world.control.pause(SCOPE, ADDRESS, reason="look", by=AGENT)
    with pytest.raises(MissionRefused) as refusal:
        world.control.resume(
            SCOPE, ADDRESS, reason="go", approver=evidence(), principal=principal(kind=PrincipalKind.SERVICE)
        )
    assert refusal.value.reason == "not_human"
    assert world.control.status(SCOPE, ADDRESS).state == "PAUSED"


def test_revoked_mission_is_not_resumed(world: World) -> None:
    world.revoke()
    with pytest.raises(MissionRefused):
        world.control.resume(SCOPE, ADDRESS, reason="go", **_human())  # type: ignore[arg-type]


def test_stop_is_final(world: World) -> None:
    world.control.stop(SCOPE, ADDRESS, reason="enough", **_human())  # type: ignore[arg-type]
    assert world.control.pause(SCOPE, ADDRESS, reason="x", by=AGENT).state == "STOPPED"
    with pytest.raises(MissionRefused):
        world.control.resume(SCOPE, ADDRESS, reason="go", **_human())  # type: ignore[arg-type]
    assert world.step().action == "IDLE"


def test_operations_extend_the_catalog_and_check_the_tenant(world: World) -> None:
    CORE_CATALOG.extended(*MISSION_OPERATIONS)
    handlers = mission_handlers(world.control, scope=SCOPE, actor=AGENT, human=lambda: (evidence(), principal()))
    assert set(handlers) == {item.operation_id for item in MISSION_OPERATIONS}
    fields = {
        "tenant_id": SCOPE.tenant_id,
        "scenario_id": SCENARIO,
        "mission_id": MISSION,
        "work_item_id": WORK_ITEM,
        "reason": "look",
    }
    pause = handlers["sfx.mission_pause"]
    assert pause.run is not None
    content = json.dumps(MissionCommand.sealed(**fields).model_dump(mode="json")).encode()
    result = pause.run(pause.load(content))
    assert result.record is not None and result.record["state"] == "PAUSED"
    with pytest.raises(SfxError):
        pause.run(MissionCommand.sealed(**{**fields, "tenant_id": "tenant-other"}))


def _step_that_ends_between_the_reservation_and_the_run(world: World, end: Callable[[], object]) -> None:
    world.steps(3)  # planned, engineered, gated; the next step runs
    authorize = world.grants.authorize

    def authorize_then_end(scope, request, **keywords):  # type: ignore[no-untyped-def]
        permit = authorize(scope, request, **keywords)
        if request.effect_class == "SANDBOX_RUN":
            end()
        return permit

    with patch.object(world.grants, "authorize", side_effect=authorize_then_end):
        world.step()
    assert world.runner.runs == []


def test_a_pause_between_the_run_reservation_and_the_runner_only_delays_the_run(world: World) -> None:
    _step_that_ends_between_the_reservation_and_the_run(
        world, lambda: world.control.pause(SCOPE, ADDRESS, reason="look", by=AGENT)
    )
    assert world.step().action == "IDLE"
    assert ("SANDBOX_RUN", "OPEN", None) in world.uses()
    world.control.resume(SCOPE, ADDRESS, reason="go", **_human())  # type: ignore[arg-type]
    assert world.drive().state == "ACCEPTANCE_MET"
    assert len(world.runner.runs) == 1
    assert len([use for use in world.uses() if use[0] == "SANDBOX_RUN"]) == 1


@pytest.mark.parametrize("paused_first", [False, True])
@pytest.mark.parametrize("end", ["stop", "revoke"])
def test_an_end_between_the_run_reservation_and_the_runner_runs_nothing(
    world: World, end: str, paused_first: bool
) -> None:
    def finish() -> None:
        if end == "stop":
            world.control.stop(SCOPE, ADDRESS, reason="enough", **_human())  # type: ignore[arg-type]
        else:
            world.revoke()

    def pause() -> None:
        world.control.pause(SCOPE, ADDRESS, reason="look", by=AGENT)

    _step_that_ends_between_the_reservation_and_the_run(world, pause if paused_first else finish)
    if paused_first:
        finish()
    assert world.step().action == "IDLE"
    assert ("SANDBOX_RUN", "SETTLED", 0) in world.uses()
    assert world.runner.runs == []
