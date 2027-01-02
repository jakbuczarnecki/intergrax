# © Artur Czarnecki. All rights reserved.

"""Mechanisms shared by both cases: unique records, credit notes, tolerance.

A billed line is a quantity and an amount of money. A credit note lowers what it corrects: at the
same unit price it removes quantity (and its money), at a smaller unit price it removes money only,
which lowers the price. An invoice that names a credit note takes that effect back.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal

from .case import Case, Row
from .errors import refused
from .outcome import EXACT, Outcome, Term, UndecidedCode


@dataclass(frozen=True, slots=True)
class BilledShape:
    """Which columns of a billed line hold what, for one case."""

    quantity: str
    unit_price: str
    #: Columns by which a credit note line finds the line it corrects, besides the invoice id.
    same: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Adjustment:
    sign: int
    row: Row
    #: Whether it changes the billed quantity, or only the money.
    on_quantity: bool


@dataclass(slots=True)
class NetLine:
    row: Row
    quantity: Decimal | None
    money: Decimal | None
    adjustments: list[Adjustment] = field(default_factory=list)
    #: Why the line cannot be compared.
    blocked: UndecidedCode | None = None


def unique_rows(rows: Sequence[Row], outcome: Outcome) -> tuple[Row, ...]:
    """Records whose reference names one row; the others are reported as not decidable."""
    seen: dict[str, int] = {}
    for row in rows:
        seen[row.ref.key] = seen.get(row.ref.key, 0) + 1
    for row in rows:
        if seen[row.ref.key] > 1:
            outcome.open([row], "duplicate_key", "two records carry this reference; make the key unique")
    return tuple(row for row in rows if seen[row.ref.key] == 1)


def _document_type(row: Row) -> str:
    found = row.texts["document_type"]
    if found not in ("INVOICE", "CREDIT_NOTE"):
        raise refused("bad_value", f"{row.ref.text()}: document_type is INVOICE or CREDIT_NOTE")
    return found


def _same_line(left: Row, right: Row, shape: BilledShape) -> bool:
    return all(not left.texts[c] or not right.texts[c] or left.texts[c] == right.texts[c] for c in shape.same)


def _targets(note: Row, candidates: Sequence[Row], shape: BilledShape) -> list[Row]:
    named = note.texts["corrects_invoice_id"]
    found = [r for r in candidates if named and r.texts["invoice_id"] == named and _same_line(note, r, shape)]
    if len(found) > 1:
        by_number = [r for r in found if r.texts["line_no"] == note.texts["line_no"]]
        return by_number or found
    return found


def _value_problem(row: Row, shape: BilledShape, currency: str) -> UndecidedCode | None:
    if row.numbers[shape.quantity] is None or row.numbers[shape.unit_price] is None or not row.texts["currency"]:
        return "missing_value"
    return None if row.texts["currency"] == currency else "other_currency"


def net_lines(case: Case, rows: Sequence[Row], shape: BilledShape, outcome: Outcome) -> list[NetLine]:
    """Every billed line after its credit notes; a credit that fits no one line is reported."""
    rows = unique_rows(rows, outcome)
    notes = [r for r in rows if _document_type(r) == "CREDIT_NOTE"]
    note_ids = {r.texts["invoice_id"] for r in notes}
    invoices = [r for r in rows if r.texts["document_type"] == "INVOICE"]
    billed = [r for r in invoices if r.texts["corrects_invoice_id"] not in note_ids]
    result: dict[str, NetLine] = {}
    for row in billed:
        quantity, price = row.numbers[shape.quantity], row.numbers[shape.unit_price]
        money = None if quantity is None or price is None else EXACT.multiply(quantity, price)
        result[row.ref.key] = NetLine(row, quantity, money)
    credited: dict[str, tuple[NetLine, bool]] = {}
    for note in notes:
        targets = _targets(note, billed, shape)
        if len(targets) != 1:
            code: UndecidedCode = "ambiguous_credit" if targets else "orphan_credit"
            outcome.open([note], code, "the credit note does not name one billed line; correct its reference")
            for target in targets:
                result[target.ref.key].blocked = "ambiguous_credit"
            continue
        line = result[targets[0].ref.key]
        problem = _value_problem(note, shape, case.currency)
        price, credit = line.row.numbers[shape.unit_price], note.numbers[shape.unit_price]
        if problem is None and price is not None and credit is not None and credit > price:
            problem = "credit_price_above"
        if problem is not None:
            line.blocked = problem
            continue
        on_quantity = credit == price
        _apply(line, Adjustment(-1, note, on_quantity), shape)
        credited[note.ref.key] = (line, on_quantity)
    for row in invoices:
        if row.texts["corrects_invoice_id"] not in note_ids:
            continue
        targets = _targets(row, notes, shape)
        if len(targets) != 1 or targets[0].ref.key not in credited:
            outcome.open([row], "orphan_credit", "the correction names no one credit note; correct its reference")
            continue
        line, on_quantity = credited[targets[0].ref.key]
        problem = _value_problem(row, shape, case.currency)
        if problem is not None:
            line.blocked = problem
            continue
        _apply(line, Adjustment(1, row, on_quantity), shape)
    for line in result.values():
        below = (line.quantity is not None and line.quantity < 0) or (line.money is not None and line.money < 0)
        if below and line.blocked is None:
            line.blocked = "credit_exceeds"
    return list(result.values())


def _apply(line: NetLine, adjustment: Adjustment, shape: BilledShape) -> None:
    line.adjustments.append(adjustment)
    quantity = adjustment.row.numbers[shape.quantity]
    price = adjustment.row.numbers[shape.unit_price]
    if quantity is None or price is None or line.money is None or line.quantity is None:
        return
    line.money = EXACT.add(line.money, EXACT.multiply(Decimal(adjustment.sign), EXACT.multiply(quantity, price)))
    if adjustment.on_quantity:
        line.quantity = EXACT.add(line.quantity, EXACT.multiply(Decimal(adjustment.sign), quantity))


def money_terms(line: NetLine, shape: BilledShape) -> tuple[Term, ...]:
    """The net money of a line; only the line itself is the record that carries a loss."""
    columns = (shape.quantity, shape.unit_price)
    base = Term("PLUS", line.row, columns, context=False)
    return (base, *(Term("PLUS" if a.sign > 0 else "MINUS", a.row, columns) for a in line.adjustments))


def quantity_terms(line: NetLine, shape: BilledShape, factor: tuple[Row, str]) -> tuple[Term, ...]:
    """The net quantity of a line times a value of another record."""
    base = Term("PLUS", line.row, (shape.quantity,), (factor,), context=False)
    changes = (
        Term("PLUS" if a.sign > 0 else "MINUS", a.row, (shape.quantity,), (factor,))
        for a in line.adjustments
        if a.on_quantity
    )
    return (base, *changes)


def above(billed_money: Decimal, agreed_money: Decimal, percent: Decimal) -> bool:
    return billed_money > EXACT.multiply(agreed_money, EXACT.add(Decimal(1), percent.scaleb(-2, EXACT)))


def below(billed_money: Decimal, agreed_money: Decimal, percent: Decimal) -> bool:
    return billed_money < EXACT.multiply(agreed_money, EXACT.subtract(Decimal(1), percent.scaleb(-2, EXACT)))
