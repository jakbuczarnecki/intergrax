# © Artur Czarnecki. All rights reserved.

"""Each STOP rule exactly at its bound and beyond it; unknown facts stop."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from agents.scenario_factory.mission.state import decode_status
from agents.scenario_factory.mission.stops import (
    REQUIRED_EFFECTS,
    StopCode,
    stagnant_rounds,
    stop_consumption,
    stop_cost,
    stop_deadline,
    stop_iterations,
    stop_ok,
    stop_refusal,
    stop_revoke,
    stop_safe,
    stop_scope,
    stop_stagnate,
)

NOW = datetime(2026, 1, 20, tzinfo=UTC)


def test_deadline_stops_at_the_bound() -> None:
    assert stop_deadline(NOW - timedelta(microseconds=1), NOW) is None
    assert stop_deadline(NOW, NOW) is not None


def test_iterations_stop_at_the_bound() -> None:
    assert stop_iterations(2, 3) is None
    assert stop_iterations(3, 3) is not None
    assert stop_iterations(4, 3) is not None


@pytest.mark.parametrize(
    ("charged", "bound", "stops"),
    [(90, 10, False), (90, 11, True), (101, 0, True), (0, None, True), (0, -1, True)],
)
def test_cost_may_equal_but_never_pass_the_budget(charged: int, bound: int | None, stops: bool) -> None:
    assert (stop_cost(charged, bound, 100) is not None) is stops


def test_unmeasured_consumption_stops() -> None:
    assert stop_consumption(True) is None
    assert stop_consumption(False) is not None


@pytest.mark.parametrize(
    ("state", "code"),
    [("REVOKED", StopCode.REVOKE), ("EXPIRED", StopCode.REVOKE), (None, StopCode.SAFE), ("?", StopCode.SAFE)],
)
def test_grant_state(state: str | None, code: StopCode) -> None:
    decision = stop_revoke(state)
    assert decision is not None and decision.code is code


def test_active_grant_does_not_stop() -> None:
    assert stop_revoke("ACTIVE") is None


@pytest.mark.parametrize(
    "change",
    [
        {"goal": "other"},
        {"goal": None},
        {"blueprint": "other"},
        {"assets": ()},
        {"assets": ("a", "b")},
        {"granted_effects": ("CW_WRITE",)},
    ],
)
def test_scope_beyond_the_grant_escalates(change: dict[str, object]) -> None:
    facts: dict[str, object] = {
        "goal": "g",
        "granted_goal": "g",
        "blueprint": "b",
        "granted_blueprint": "b",
        "assets": ("a",),
        "granted_assets": ("a",),
        "granted_effects": tuple(REQUIRED_EFFECTS),
    }
    assert stop_scope(**facts) is None  # type: ignore[arg-type]
    decision = stop_scope(**{**facts, **change})  # type: ignore[arg-type]
    assert decision is not None and decision.state == "ESCALATED"


def test_safety_violation_escalates() -> None:
    assert stop_safe(()) is None
    decision = stop_safe(("security_regression",))
    assert decision is not None and decision.state == "ESCALATED"


@pytest.mark.parametrize(
    ("champion", "overall", "criteria", "met"),
    [
        ("c", "PASS", ("PASS", "PASS"), True),
        (None, "PASS", ("PASS",), False),
        ("c", "PASS", (), False),
        ("c", "PASS", ("PASS", "INSUFFICIENT_EVIDENCE"), False),
        ("c", "FAIL", ("PASS",), False),
    ],
)
def test_acceptance_needs_every_criterion_of_the_champion(
    champion: str | None, overall: str, criteria: tuple[str, ...], met: bool
) -> None:
    assert (stop_ok(champion, overall, criteria) is not None) is met


def test_stagnation_counts_trailing_rounds_and_stops_at_the_bound() -> None:
    assert stagnant_rounds([(True, 50)]) == 0
    assert stagnant_rounds([(False, 50), (False, 50), (False, 40)]) == 2
    assert stagnant_rounds([(False, 50), (False, 50), (False, 60)]) == 0
    assert stagnant_rounds([(False, None), (False, None)]) == 2
    assert stop_stagnate(1, 2) is None
    assert stop_stagnate(2, 2) is not None


@pytest.mark.parametrize(
    ("reason", "state"),
    [("revoked", "PAUSED"), ("cost", "BOUND_REACHED"), ("scope", "ESCALATED"), ("new_reason", "ESCALATED")],
)
def test_grant_refusals(reason: str, state: str) -> None:
    assert stop_refusal(reason).state == state


@pytest.mark.parametrize("text", ["not json", "[]", '{"sfx_mission_state":"RUNNING"}', "PAUSED"])
def test_unreadable_projection(text: str) -> None:
    assert decode_status(text) is None
