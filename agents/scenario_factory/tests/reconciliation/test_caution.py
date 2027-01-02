# © Artur Czarnecki. All rights reserved.

"""Pack 1.0.1: a repeat at another price, and undecided only where a missing value can change a result."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from agents.scenario_factory.tests.reconciliation.support import (
    CONTRACT,
    INVOICE,
    TIME,
    bill,
    charged,
    entry,
    invoices,
    losses,
    run_case,
    undecided,
    work,
)

pytestmark = pytest.mark.unit

A, B = "invoices.csv:A:1", "invoices.csv:B:1"
E1, E2, E3 = "time_entries.csv:E1", "time_entries.csv:E2", "time_entries.csv:E3"
SMALL_CAP = ("C1,P1,dev,100,EUR,2026-01-01,2026-12-31,12",)


@pytest.mark.parametrize("price", ["12.00", "8.00", "10.10"])
def test_a_repeat_at_another_price_is_one_duplicate_of_the_whole_line(tmp_path: Path, price: str) -> None:
    outcome = run_case(tmp_path, INVOICE, invoices(bill("A"), bill("B", price=price, day="2026-03-09")))
    assert losses(outcome) == {("DUPLICATE_BILLING", B): str(int(float(price) * 10))}


def test_a_repeat_without_an_order_line_at_another_price_is_a_duplicate(tmp_path: Path) -> None:
    lines = (bill("A", order=("", ""), item="nut"), bill("B", price="11.00", order=("", ""), item="nut"))
    outcome = run_case(tmp_path, INVOICE, invoices(*lines))
    assert losses(outcome) == {("NO_ORDER", A): "100", ("DUPLICATE_BILLING", B): "110"}


def test_received_quantities_at_another_price_stay_partial_deliveries(tmp_path: Path) -> None:
    received = ("R1,O1,1,5,2026-02-10", "R2,O1,1,5,2026-02-12")
    lines = (bill("A", "5"), bill("B", "5", "12.00", day="2026-03-09"))
    outcome = run_case(tmp_path, INVOICE, invoices(*lines, receipts=received))
    assert losses(outcome) == {("OVERPRICED", B): "10"}


@pytest.mark.parametrize(
    ("entries", "lines", "contracts", "lost", "open_"),
    [
        # No billed hours: the incomplete entry changes nothing for the others.
        (("E1:", "E2:8"), (), (CONTRACT,), {E2: "800"}, {E1}),
        # Billed hours used up before it: later entries stay decided.
        (("E1:8", "E2:", "E3:8"), ("8",), (CONTRACT,), {E3: "800"}, {E2}),
        # Billed hours left: the next entry depends on how many it took.
        (("E1:", "E2:8"), ("8",), (CONTRACT,), {}, {E1, E2}),
        # Enough billed hours for any entry of known hours that may not be billable.
        (("E1:4:", "E2:8"), ("12",), (CONTRACT,), {}, {E1}),
        # Too few for both.
        (("E1:4:", "E2:8"), ("10",), (CONTRACT,), {}, {E1, E2}),
        # An entry after the incomplete one in date order only; the one before is decided.
        (("E1:8", "E2:", "E3:8"), ("12",), (CONTRACT,), {}, {E2, E3}),
        # The cap and too few billed hours: the first entry may have used up the room of the second.
        (("E1:", "E2:8"), ("4",), SMALL_CAP, {}, {E1, E2}),
        # The cap and the billed hours shrink together, so the uncovered hours do not depend on the entry.
        (("E1:2:", "E2:8"), ("6",), ("C1,P1,dev,100,EUR,2026-01-01,2026-12-31,8",), {E2: "200"}, {E1}),
        # A missing number of hours is at most one day, so ample billed hours cover the later entry anyway.
        (("E1:", "E2:8"), ("32",), (CONTRACT,), {}, {E1}),
        # No billed hours, but the cap: the entry may or may not have used up the room.
        (("E1:", "E2:8"), (), SMALL_CAP, {}, {E1, E2}),
    ],
)
def test_an_incomplete_entry_opens_only_what_depends_on_it(
    tmp_path: Path,
    entries: Sequence[str],
    lines: Sequence[str],
    contracts: Sequence[str],
    lost: dict[str, str],
    open_: set[str],
) -> None:
    rows = []
    for number, text in enumerate(entries):
        name, hours, *billable = text.split(":")
        rows.append(entry(name, hours, f"2026-03-{number + 2:02d}", *(billable or ["yes"])))
    billed = [charged("I1", hours) for hours in lines]
    outcome = run_case(tmp_path, TIME, work(rows, billed, contracts))
    assert {records: amount for (_, records), amount in losses(outcome).items()} == lost
    assert {record for _, records in undecided(outcome) for record in records.split()} == open_


def test_an_incomplete_entry_of_another_role_or_a_later_day_changes_nothing(tmp_path: Path) -> None:
    rows = (entry("E2", "8"), "E1,P1,x,ops,2026-03-01,,yes", entry("E3", "", "2026-03-20"))
    outcome = run_case(tmp_path, TIME, work(rows, [charged("I1", "4")]))
    assert losses(outcome) == {("UNBILLED_WORK", E2): "400"}


def _line(role: str, hours: str, period: tuple[str, str] = ("2026-03-01", "2026-03-31")) -> str:
    return f"I2,1,P1,{role},{period[0]},{period[1]},{hours},100,EUR,INVOICE,"


@pytest.mark.parametrize(
    ("known", "unclear", "lost", "open_"),
    [
        # Everything covered by complete lines: the incomplete one cannot change it.
        ("16", _line("dev", ""), {}, set()),
        ("16", _line("", "8"), {}, set()),
        # Its hours are stated, its role is not: only the first uncovered entry depends on it.
        (None, _line("", "8"), {f"{E2}": "800"}, {E1}),
        ("8", _line("", "4"), {}, {E2}),
        # Its hours are not stated: every uncovered entry it may cover depends on it.
        ("8", _line("dev", ""), {}, {E2}),
        (None, _line("dev", ""), {}, {E1, E2}),
        # It cannot cover that day or that role.
        (None, _line("dev", "", ("2026-03-03", "2026-03-31")), {E1: "800"}, {E2}),
        (None, _line("ops", ""), {f"{E1} {E2}": "1600"}, set()),
    ],
)
def test_an_incomplete_billed_line_opens_only_what_it_can_cover(
    tmp_path: Path, known: str | None, unclear: str, lost: dict[str, str], open_: set[str]
) -> None:
    rows = (entry("E1", "8"), entry("E2", "8", "2026-03-03"))
    lines = [unclear] if known is None else [charged("I1", known), unclear]
    outcome = run_case(tmp_path, TIME, work(rows, lines))
    assert {records: amount for (_, records), amount in losses(outcome).items()} == lost
    entries = {r for _, records in undecided(outcome) for r in records.split() if r.startswith("time_")}
    assert entries == open_
