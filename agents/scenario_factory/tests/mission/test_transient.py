# © Artur Czarnecki. All rights reserved.

"""A transient infrastructure failure is retried a bounded number of times, then escalated."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from agents.scenario_factory.mission.driver import TRANSIENT_ATTEMPTS
from agents.scenario_factory.tests.mission.support import World

pytestmark = pytest.mark.unit


def _flaky(world: World, failures: int) -> list[float]:
    """The next ``failures`` engineering calls lose the connection."""
    real = world.engineering.advance
    left = [failures]
    pauses: list[float] = []

    def advance(scope: Any, work: Any) -> Any:
        if left[0]:
            left[0] -= 1
            raise ConnectionError("lost")
        return real(scope, work)

    world.engineering.advance = advance  # type: ignore[method-assign]
    world.driver._pause = pauses.append
    return pauses


def _until_engineering(world: World) -> None:
    """Stop before the step that sends the job."""
    while world.step().action != "PLANNED":
        pass


def test_a_passing_failure_is_retried_and_the_mission_goes_on(make: Callable[..., World]) -> None:
    world = make()
    _until_engineering(world)
    pauses = _flaky(world, TRANSIENT_ATTEMPTS - 1)

    result = world.step()

    assert result.action == "ENGINEERED"
    assert len(pauses) == TRANSIENT_ATTEMPTS - 1
    assert len(world.engineering.submitted) == 1


def test_a_lasting_failure_escalates_after_the_bound(make: Callable[..., World]) -> None:
    world = make()
    _until_engineering(world)
    pauses = _flaky(world, TRANSIENT_ATTEMPTS)

    result = world.step()

    assert (result.action, result.state) == ("STOPPED", "ESCALATED")
    assert result.decision is not None and result.decision.reason == "state_unreadable:ConnectionError"
    assert len(pauses) == TRANSIENT_ATTEMPTS - 1
    assert world.engineering.submitted == []


def test_a_revocation_stops_the_retry(make: Callable[..., World]) -> None:
    world = make()
    _until_engineering(world)
    pauses = _flaky(world, TRANSIENT_ATTEMPTS)

    def revoke_while_waiting(seconds: float) -> None:
        pauses.append(seconds)
        world.revoke()

    world.driver._pause = revoke_while_waiting

    result = world.step()

    assert result.state != "ACTIVE"
    assert len(pauses) == 1
    assert world.engineering.submitted == []
