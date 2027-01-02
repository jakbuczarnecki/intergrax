# © Artur Czarnecki. All rights reserved.

"""SFP-S8-03: time entry to contract to invoice line."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from agents.scenario_factory.tests.reconciliation.support import (
    CONTRACT,
    TIME,
    charged,
    entry,
    losses,
    run_case,
    undecided,
    work,
)

pytestmark = pytest.mark.unit

LINE, E1, E2 = "invoice_lines.csv:I1:1", "time_entries.csv:E1", "time_entries.csv:E2"


def test_billed_hours_at_the_contract_rate_are_clean(tmp_path: Path) -> None:
    outcome = run_case(tmp_path, TIME, work([entry("E1", "8")], [charged("I1", "8")]))
    assert (outcome.losses, outcome.undecided) == ([], [])


def test_a_rate_below_the_tolerance_loses_the_whole_difference(tmp_path: Path) -> None:
    inside = work([entry("E1", "8")], [charged("I1", "8", "98")])
    assert losses(run_case(tmp_path / "in", TIME, inside)) == {}
    outside = work([entry("E1", "8")], [charged("I1", "8", "97")])
    assert losses(run_case(tmp_path / "out", TIME, outside)) == {("UNDERBILLED_RATE", LINE): "24"}


def test_billed_hours_cover_entries_in_date_order(tmp_path: Path) -> None:
    files = work([entry("E2", "8", "2026-03-09"), entry("E1", "8", "2026-03-02")], [charged("I1", "10")])
    assert losses(run_case(tmp_path, TIME, files)) == {("UNBILLED_WORK", E2): "600"}


def test_unbilled_work_is_grouped_by_month(tmp_path: Path) -> None:
    files = work([entry("E1", "1", "2026-03-02"), entry("E2", "2", "2026-04-02")])
    outcome = run_case(tmp_path, TIME, files, period=("2026-03-01", "2026-04-30"))
    assert losses(outcome) == {("UNBILLED_WORK", E1): "100", ("UNBILLED_WORK", E2): "200"}


def test_hours_above_the_monthly_cap_are_no_loss(tmp_path: Path) -> None:
    contracts = ("C1,P1,dev,100,EUR,2026-01-01,2026-12-31,10",)
    files = work([entry("E1", "8"), entry("E2", "8", "2026-03-03")], [charged("I1", "4")], contracts)
    assert losses(run_case(tmp_path, TIME, files)) == {("UNBILLED_WORK", f"{E1} {E2}"): "600"}


def test_non_billable_time_and_time_outside_a_contract_or_period_is_no_loss(tmp_path: Path) -> None:
    files = work(
        [entry("E1", "8", billable="no"), entry("E2", "8", "2026-04-02")],
        contracts=("C1,P1,dev,100,EUR,2026-01-01,2026-02-28,160",),
    )
    assert losses(run_case(tmp_path, TIME, files)) == {}


def test_a_credit_note_takes_hours_back_and_the_work_is_unbilled_again(tmp_path: Path) -> None:
    files = work([entry("E1", "8")], [charged("I1", "8"), charged("N", "3", kind="CREDIT_NOTE", corrects="I1")])
    assert losses(run_case(tmp_path, TIME, files)) == {("UNBILLED_WORK", E1): "300"}


def test_a_credit_note_on_the_rate_underbills(tmp_path: Path) -> None:
    files = work([entry("E1", "8")], [charged("I1", "8"), charged("N", "8", "20", kind="CREDIT_NOTE", corrects="I1")])
    assert losses(run_case(tmp_path, TIME, files)) == {("UNDERBILLED_RATE", LINE): "160"}


@pytest.mark.parametrize(
    ("files", "code"),
    [
        (
            work([entry("E1", "8")], contracts=(CONTRACT, "C2,P1,dev,90,EUR,2026-03-01,2026-03-31,")),
            "ambiguous_contract",
        ),
        (work([entry("E1", "8")], contracts=("C1,P1,dev,100,USD,2026-01-01,2026-12-31,160",)), "other_currency"),
        (work([entry("E1", "8")], contracts=("C1,P1,dev,,EUR,2026-01-01,2026-12-31,160",)), "missing_value"),
        (work([entry("E1", "8")], contracts=("C1,P1,dev,100,EUR,2026-01-01,,160",)), "missing_value"),
        (work([entry("E1", "8")], contracts=("C1,P1,dev,100,EUR,2026-01-01,2026-12-31,",)), "missing_value"),
        (work([entry("E1", "")]), "missing_value"),
        (work([entry("E1", "8", billable="")]), "missing_value"),
        (work([entry("E1", "8")], [charged("I1", "")]), "missing_value"),
        (work([entry("E1", "8")], [charged("I1", "8", currency="USD")]), "other_currency"),
        (work([], [charged("I1", "8")], contracts=()), "no_contract"),
    ],
)
def test_what_cannot_be_decided_is_neither_a_loss_nor_clean(
    tmp_path: Path, files: dict[str, Sequence[str]], code: str
) -> None:
    outcome = run_case(tmp_path, TIME, files)
    assert code in {item.code for item in outcome.undecided}, undecided(outcome)
    assert losses(outcome) == {}
