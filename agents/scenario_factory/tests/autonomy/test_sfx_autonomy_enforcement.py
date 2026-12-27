# © Artur Czarnecki. All rights reserved.

"""Each bound denies on its own; expiry, revocation, unmeasured cost and concurrency."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from typing import Any

import pytest

from agents.scenario_factory.autonomy import AutonomyRefused
from agents.scenario_factory.tests.autonomy.support import (
    AGENT,
    MISSION,
    SCENARIO,
    SCOPE,
    START,
    World,
)


def _refused(world: World, **changes: Any) -> str:
    with pytest.raises(AutonomyRefused) as refusal:
        world.service.authorize(SCOPE, world.use(**{"number": 9, **changes}), actor=AGENT)
    return refusal.value.reason


def _admit(world: World, number: int, **changes: Any) -> None:
    world.service.authorize(SCOPE, world.use(number, **changes), actor=AGENT)


def _settle(world: World, number: int, cost: int | None) -> None:
    world.service.settle(SCOPE, SCENARIO, MISSION, f"use-{number}", measured_cost=cost, actor=AGENT)


def test_bounded_autonomy_is_off_by_default(world: World) -> None:
    world.grant()
    world.service = world.new_service(enabled=False)

    assert _refused(world) == "not_activated"
    assert world.service.status(SCOPE, SCENARIO, MISSION).activated is False


def test_iteration_budget_denies(world: World) -> None:
    world.grant()
    for number in (1, 2, 3):
        _admit(world, number, estimated_cost=0)

    assert _refused(world, estimated_cost=0) == "iterations"


def test_iteration_cannot_be_reused_for_more_runs(world: World) -> None:
    world.grant()
    _admit(world, 1)

    assert _refused(world, iteration_id="iteration-1") == "iterations"


def test_parallel_candidate_limit_denies_until_one_is_settled(world: World) -> None:
    world.grant()
    _admit(world, 1, candidate_id="candidate-1")
    _admit(world, 2, candidate_id="candidate-2")

    assert _refused(world, candidate_id="candidate-3") == "parallel_candidates"
    _settle(world, 1, 1)
    _admit(world, 3, candidate_id="candidate-3")


def test_cost_budget_denies_and_an_overrun_blocks_free_uses(world: World) -> None:
    world.grant()
    assert _refused(world, estimated_cost=101) == "cost"
    _admit(world, 1, estimated_cost=100)
    assert _refused(world, estimated_cost=1) == "cost"

    _settle(world, 1, 150)

    assert _refused(world, estimated_cost=0) == "cost"


def test_zero_budget_is_never_unlimited(world: World) -> None:
    world.grant(world.envelope(cost_budget={"currency": "PLN", "max_amount": 0}))

    assert _refused(world, estimated_cost=1) == "cost"
    _admit(world, 1, estimated_cost=0)


@pytest.mark.parametrize("changes", [{"estimated_cost": None}, {"currency": "EUR"}])
def test_unknown_cost_fails_closed(world: World, changes: dict[str, Any]) -> None:
    world.grant()

    assert _refused(world, **changes) == "cost_unknown"


def test_unmeasured_consumption_blocks_until_measured(world: World) -> None:
    world.grant()
    _admit(world, 1)
    _settle(world, 1, None)

    assert _refused(world) == "consumption_unmeasured"
    _settle(world, 1, 5)
    _admit(world, 2)


@pytest.mark.parametrize(
    "changes",
    [
        {"goal_digest": "sha256:" + "d" * 64},
        {"blueprint_digest": "sha256:" + "d" * 64},
        {"effect_class": "CW_WRITE"},
        {"asset_refs": ["asset:other"]},
        {"asset_refs": []},
        {"needs_egress": True},
    ],
)
def test_scope_denies(world: World, changes: dict[str, Any]) -> None:
    world.grant()

    assert _refused(world, **changes) == "scope"


def test_other_mission_is_refused(world: World) -> None:
    world.grant()

    assert _refused(world, mission_id="mission-2") == "mission"


@pytest.mark.parametrize(
    ("elapsed", "envelope", "reason"),
    [
        (timedelta(hours=4), {}, "expired"),
        (timedelta(hours=2), {"mission_deadline": START + timedelta(hours=2)}, "deadline_passed"),
    ],
)
def test_time_bounds_deny(world: World, elapsed: timedelta, envelope: dict[str, Any], reason: str) -> None:
    world.grant(world.envelope(**envelope))
    world.clock.now = START + elapsed

    assert _refused(world) == reason


def test_revocation_is_final_and_effective_for_the_next_check(world: World) -> None:
    world.grant()
    _admit(world, 1)
    revoked = world.revoke()

    assert _refused(world) == "revoked"
    assert world.revoke("again") == revoked
    _settle(world, 1, 3)
    assert world.service.status(SCOPE, SCENARIO, MISSION).state == "REVOKED"
    assert _refused(world) == "revoked"


def test_replayed_use_is_not_admitted_twice(world: World) -> None:
    world.grant()
    _admit(world, 1)

    assert _refused(world, number=1) == "use_replayed"


@pytest.mark.parametrize("limit", ["cost", "iterations"])
def test_concurrent_consumption_never_passes_the_limit(world: World, limit: str) -> None:
    world.grant(world.envelope(max_iterations=3 if limit == "iterations" else 50))
    cost = 0 if limit == "iterations" else 40

    def attempt(number: int) -> Callable[[], bool]:
        def run() -> bool:
            try:
                _admit(world, number, estimated_cost=cost)
            except AutonomyRefused:
                return False
            return True

        return run

    with ThreadPoolExecutor(max_workers=8) as pool:
        admitted = sum(pool.map(lambda call: call(), [attempt(number) for number in range(8)]))

    record = world.service.read(SCOPE, SCENARIO, MISSION)
    assert admitted == len(record.uses)
    assert admitted <= (3 if limit == "iterations" else 2)
