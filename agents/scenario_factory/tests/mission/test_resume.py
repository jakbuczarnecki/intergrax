# © Artur Czarnecki. All rights reserved.

"""A crash at any step, then a fresh driver: no second submit, run or charge."""

from __future__ import annotations

from typing import Any

import pytest

from agents.scenario_factory.autonomy import AutonomyGrantService
from agents.scenario_factory.candidates import CandidateComparisonService
from agents.scenario_factory.evaluation import ScenarioEvaluationService
from agents.scenario_factory.persistence import MissionStore
from agents.scenario_factory.tests.mission.support import Crash, World


def _crash(*args: Any, **kwargs: Any) -> Any:
    raise Crash


@pytest.mark.parametrize("completed", range(7))
def test_restart_between_steps(world: World, completed: int) -> None:
    world.steps(completed)
    world.driver = world.new_driver()
    assert world.drive().state == "ACCEPTANCE_MET"
    assert len(world.engineering.submitted) == len(world.runner.runs) == 1
    assert len(world.uses()) == 3


@pytest.mark.parametrize(
    "write",
    [
        (MissionStore, "append_iteration"),
        (AutonomyGrantService, "settle"),
        (ScenarioEvaluationService, "evaluate"),
        (CandidateComparisonService, "compare"),
    ],
)
def test_crash_before_a_write(world: World, write: tuple[type, str]) -> None:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(write[0], write[1], _crash)
        with pytest.raises(Crash):
            world.drive()
    world.driver = world.new_driver()
    assert world.drive().state == "ACCEPTANCE_MET"
    assert len(world.engineering.submitted) == len(world.runner.runs) == 1
    assert len(world.uses()) == 3


def test_crash_during_the_job_does_not_submit_again(world: World) -> None:
    def crash() -> None:
        raise Crash

    world.engineering.during.append(crash)
    with pytest.raises(Crash):
        world.drive()
    world.driver = world.new_driver()
    assert world.drive().state == "ACCEPTANCE_MET"
    assert len(world.engineering.submitted) == 1


def test_an_uncertain_run_is_never_repeated(world: World) -> None:
    world.runner.error = Crash()
    with pytest.raises(Crash):
        world.drive()
    world.runner.error = None
    world.driver = world.new_driver()
    result = world.drive()
    assert result.state == "ESCALATED"
    assert len(world.runner.runs) == 1
    assert ("SANDBOX_RUN", "UNMEASURED", None) in world.uses()


def test_a_failing_runner_stops_and_keeps_the_champion(world: World) -> None:
    world.runner.error = RuntimeError("sandbox unavailable")
    result = world.drive()
    assert result.state == "ESCALATED"
    assert len(world.runner.runs) == 1
    assert world.mission().champion_candidate_id is None
