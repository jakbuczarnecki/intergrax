# © Artur Czarnecki. All rights reserved.

"""narrow_child_deadline_for_budget: the child deadline is never later than the parent's or the budget's."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from intergrax.contracts.run_budget import RunBudget
from intergrax.runtime.execution.deadline_authority.projection import narrow_child_deadline_for_budget

_NOW = datetime(2030, 1, 1, 12, 0, 0, tzinfo=UTC)


class _Clock:
    def now_utc(self) -> datetime:
        return _NOW


def _narrow(parent: datetime | None, budget: RunBudget | None) -> datetime | None:
    return narrow_child_deadline_for_budget(parent, requested_budget=budget, utc_clock=_Clock())


def test_budget_cap_earlier_than_parent_wins() -> None:
    parent = _NOW + timedelta(seconds=100)
    assert _narrow(parent, RunBudget(max_wall_time_seconds=30.0)) == _NOW + timedelta(seconds=30)


def test_parent_earlier_than_budget_cap_wins() -> None:
    parent = _NOW + timedelta(seconds=10)
    assert _narrow(parent, RunBudget(max_wall_time_seconds=30.0)) == parent


def test_boundary_budget_cap_equal_to_parent_is_that_instant() -> None:
    parent = _NOW + timedelta(seconds=30)
    assert _narrow(parent, RunBudget(max_wall_time_seconds=30.0)) == parent


def test_budget_without_wall_time_keeps_the_parent_deadline() -> None:
    parent = _NOW + timedelta(seconds=10)
    assert _narrow(parent, RunBudget()) == parent
    assert _narrow(parent, None) == parent


def test_no_parent_deadline_uses_the_budget_cap() -> None:
    assert _narrow(None, RunBudget(max_wall_time_seconds=5.0)) == _NOW + timedelta(seconds=5)


def test_no_parent_deadline_and_no_budget_stays_without_deadline() -> None:
    assert _narrow(None, None) is None
    assert _narrow(None, RunBudget()) is None


def test_zero_wall_time_budget_expires_now_and_never_exceeds_parent() -> None:
    parent = _NOW + timedelta(seconds=10)
    assert _narrow(parent, RunBudget(max_wall_time_seconds=0.0)) == _NOW
