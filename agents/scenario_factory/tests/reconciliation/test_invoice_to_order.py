# © Artur Czarnecki. All rights reserved.

"""SFP-S8-03: invoice to order, every kind of loss and everything that must stay open."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from agents.scenario_factory.tests.reconciliation.support import (
    INVOICE,
    ORDER,
    bill,
    invoices,
    losses,
    run_case,
    undecided,
)

pytestmark = pytest.mark.unit

A, B = "invoices.csv:A:1", "invoices.csv:B:1"


def test_a_line_at_the_ordered_price_and_received_quantity_is_clean(tmp_path: Path) -> None:
    outcome = run_case(tmp_path, INVOICE, invoices(bill("A")))
    assert (outcome.losses, outcome.undecided) == ([], [])


def test_price_within_the_tolerance_is_clean_and_beyond_it_the_whole_difference_is_lost(tmp_path: Path) -> None:
    assert losses(run_case(tmp_path / "a", INVOICE, invoices(bill("A", price="10.20")))) == {}
    outcome = run_case(tmp_path / "b", INVOICE, invoices(bill("A", price="10.21")))
    assert losses(outcome) == {("OVERPRICED", A): "2.1"}


def test_quantity_beyond_receipts_loses_the_whole_excess_at_the_ordered_price(tmp_path: Path) -> None:
    files = invoices(bill("A", "12"))
    assert losses(run_case(tmp_path / "a", INVOICE, files)) == {("OVERBILLED_QUANTITY", A): "20"}
    assert losses(run_case(tmp_path / "b", INVOICE, files, quantity_tolerance="2")) == {}
    assert losses(run_case(tmp_path / "c", INVOICE, files, quantity_tolerance="1")) != {}


def test_one_line_can_be_overpriced_and_overbilled(tmp_path: Path) -> None:
    outcome = run_case(tmp_path, INVOICE, invoices(bill("A", "12", "11.00")))
    assert losses(outcome) == {("OVERPRICED", A): "12", ("OVERBILLED_QUANTITY", A): "20"}
    assert len(outcome.calculations) == 1


def test_a_repeated_delivery_is_only_a_duplicate_and_loses_the_whole_line(tmp_path: Path) -> None:
    outcome = run_case(tmp_path, INVOICE, invoices(bill("A", price="11"), bill("B", price="11", day="2026-03-20")))
    assert losses(outcome) == {("OVERPRICED", A): "10", ("DUPLICATE_BILLING", B): "110"}


def test_a_second_delivery_of_the_same_size_that_was_received_is_no_duplicate(tmp_path: Path) -> None:
    receipts = ("R1,O1,1,10,2026-02-10", "R2,O1,1,10,2026-03-10")
    outcome = run_case(tmp_path, INVOICE, invoices(bill("A"), bill("B", day="2026-03-12"), receipts=receipts))
    assert (outcome.losses, outcome.undecided) == ([], [])


def test_an_earlier_invoice_outside_the_period_still_consumes_the_receipt(tmp_path: Path) -> None:
    outcome = run_case(tmp_path, INVOICE, invoices(bill("A", "7", day="2026-01-05"), bill("B", "5")))
    assert losses(outcome) == {("OVERBILLED_QUANTITY", B): "20"}


def test_only_invoices_of_the_period_are_judged(tmp_path: Path) -> None:
    files = invoices(bill("A", price="20", day="2026-02-28"), bill("B", price="20", day="2026-04-01"))
    assert losses(run_case(tmp_path, INVOICE, files)) == {}


def test_a_credit_note_lowers_quantity_or_price_before_anything_is_compared(tmp_path: Path) -> None:
    quantity = invoices(bill("A", "12"), bill("N", "2", kind="CREDIT_NOTE", corrects="A"))
    assert losses(run_case(tmp_path / "q", INVOICE, quantity)) == {}
    price = invoices(bill("A", price="11"), bill("N", price="1", kind="CREDIT_NOTE", corrects="A"))
    assert losses(run_case(tmp_path / "p", INVOICE, price)) == {}
    part = invoices(bill("A", price="12"), bill("N", price="1", kind="CREDIT_NOTE", corrects="A"))
    assert losses(run_case(tmp_path / "r", INVOICE, part)) == {("OVERPRICED", A): "10"}


def test_an_invoice_naming_a_credit_note_takes_the_credit_back(tmp_path: Path) -> None:
    files = invoices(
        bill("A", "12"),
        bill("N", "2", kind="CREDIT_NOTE", corrects="A"),
        bill("K", "2", corrects="N"),
    )
    assert losses(run_case(tmp_path, INVOICE, files)) == {("OVERBILLED_QUANTITY", A): "20"}


@pytest.mark.parametrize(
    ("note", "code", "record"),
    [
        (bill("N", "2", kind="CREDIT_NOTE", corrects="Z"), "orphan_credit", "invoices.csv:N:1"),
        (bill("N", "2", "30", kind="CREDIT_NOTE", corrects="A"), "credit_price_above", A),
        (bill("N", "20", kind="CREDIT_NOTE", corrects="A"), "credit_exceeds", A),
        (bill("N", "", kind="CREDIT_NOTE", corrects="A"), "missing_value", A),
        (bill("N", "2", currency="USD", kind="CREDIT_NOTE", corrects="A"), "other_currency", A),
    ],
)
def test_a_credit_note_that_cannot_be_applied_leaves_the_matter_open(
    tmp_path: Path, note: str, code: str, record: str
) -> None:
    outcome = run_case(tmp_path, INVOICE, invoices(bill("A"), note))
    assert (code, record) in undecided(outcome)
    assert losses(outcome) == {}


def test_a_line_without_an_order_line_loses_the_line(tmp_path: Path) -> None:
    files = invoices(bill("A", "2", order=("O9", "1")), bill("B", "3", order=("", ""), item="nut", day="2026-03-06"))
    assert losses(run_case(tmp_path, INVOICE, files)) == {("NO_ORDER", A): "20", ("NO_ORDER", B): "30"}


def test_an_empty_order_reference_matches_by_supplier_and_item(tmp_path: Path) -> None:
    one = invoices(bill("A", price="11", order=("", "")))
    assert losses(run_case(tmp_path / "one", INVOICE, one)) == {("OVERPRICED", A): "10"}
    two = invoices(bill("A", order=("", "")), orders=(ORDER, "O2,1,S1,bolt,5,9.00,EUR,2026-02-02"))
    outcome = run_case(tmp_path / "two", INVOICE, two)
    assert (undecided(outcome), losses(outcome)) == ({("ambiguous_match", A)}, {})


@pytest.mark.parametrize(
    ("files", "code"),
    [
        (invoices(bill("A", "99", currency="USD")), "other_currency"),
        (invoices(bill("A", "99", currency="")), "missing_value"),
        (invoices(bill("A", "", "99")), "missing_value"),
        (invoices(bill("A", "99", day="")), "missing_value"),
        (invoices(bill("A", "99"), orders=("O1,1,S1,bolt,10,10,USD,2026-02-01",)), "other_currency"),
        (invoices(bill("A", "99"), orders=("O1,1,S1,bolt,10,,EUR,2026-02-01",)), "missing_value"),
        (invoices(bill("A", "99"), receipts=("R1,O1,1,,2026-02-10",)), "missing_value"),
        (invoices(bill("A", "99"), orders=(ORDER, ORDER)), "ambiguous_match"),
        (invoices(bill("A", "99", item="nut")), "item_mismatch"),
        (invoices(bill("A", "99"), bill("A", "99")), "duplicate_key"),
    ],
)
def test_what_cannot_be_decided_is_neither_a_loss_nor_clean(
    tmp_path: Path, files: dict[str, Sequence[str]], code: str
) -> None:
    outcome = run_case(tmp_path, INVOICE, files)
    assert code in {item.code for item in outcome.undecided}
    assert losses(outcome) == {}


def test_amounts_are_exact_decimals(tmp_path: Path) -> None:
    orders = ("O1,1,S1,bolt,3,0.10,EUR,2026-02-01",)
    outcome = run_case(tmp_path, INVOICE, invoices(bill("A", "3", "0.20"), orders=orders, receipts=("R1,O1,1,3,",)))
    assert losses(outcome) == {("OVERPRICED", A): "0.3"}
