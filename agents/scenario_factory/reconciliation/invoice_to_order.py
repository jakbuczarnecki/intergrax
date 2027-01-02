# © Artur Czarnecki. All rights reserved.

"""Invoice to order: price against the order line, quantity against the receipts, repeats, no order."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Final

from .case import Case, Row
from .netting import BilledShape, NetLine, above, money_terms, net_lines, quantity_terms
from .outcome import (
    EXACT,
    Calculation,
    LossKind,
    Outcome,
    RuleLoss,
    Term,
    UndecidedCode,
    context,
    negated,
    total,
)

SHAPE: Final = BilledShape("quantity", "unit_price", ("order_id", "order_line_no", "item_id"))

OrderKey = tuple[str, str]


@dataclass(slots=True)
class _Consumed:
    """What earlier lines already took from the receipts of one order line."""

    quantity: Decimal = Decimal(0)
    lines: list[NetLine] = field(default_factory=list)
    unknown: bool = False


@dataclass(frozen=True, slots=True)
class _Match:
    #: ``None`` with no problem means that no order line covers the billed line.
    order: Row | None = None
    problem: UndecidedCode | None = None


def _match(line: Row, orders: Sequence[Row]) -> _Match:
    order_id, order_line, item, supplier = (
        line.texts["order_id"], line.texts["order_line_no"], line.texts["item_id"], line.texts["supplier_id"],
    )  # fmt: skip
    if order_id and order_line:
        found = [o for o in orders if (o.texts["order_id"], o.texts["line_no"]) == (order_id, order_line)]
    elif not item or (not order_id and not supplier):
        return _Match(problem="missing_value")
    elif order_id:
        found = [o for o in orders if (o.texts["order_id"], o.texts["item_id"]) == (order_id, item)]
    else:
        found = [o for o in orders if (o.texts["supplier_id"], o.texts["item_id"]) == (supplier, item)]
    if len(found) != 1:
        return _Match(problem="ambiguous_match") if found else _Match()
    order = found[0]
    if supplier and order.texts["supplier_id"] and order.texts["supplier_id"] != supplier:
        return _Match(problem="supplier_mismatch")
    if item and order.texts["item_id"] and order.texts["item_id"] != item:
        return _Match(problem="item_mismatch")
    return _Match(order)


def _repeats(line: NetLine, order: Row | None, earlier: Sequence[tuple[NetLine, Row | None]]) -> bool:
    """The same supplier, delivery and quantity as a line billed before, at whatever price."""
    compared = ("supplier_id", "item_id", "currency")
    for other, other_order in earlier:
        same = all(line.row.texts[c] == other.row.texts[c] for c in compared)
        same = same and line.row.numbers["quantity"] == other.row.numbers["quantity"]
        if order is None:
            # Without an order line only the same day and reference tell a repeat from a recurring charge.
            same = same and line.row.dates["invoiced_on"] == other.row.dates["invoiced_on"]
            same = same and all(line.row.texts[c] == other.row.texts[c] for c in ("order_id", "order_line_no"))
            # With no item named, only the price is left to say that it is the same thing.
            same = same and (
                bool(line.row.texts["item_id"]) or line.row.numbers["unit_price"] == other.row.numbers["unit_price"]
            )
        if same and other_order == order:
            return True
    return False


def _loss(outcome: Outcome, line: NetLine, kinds: list[tuple[LossKind, Decimal]], terms: tuple[Term, ...]) -> None:
    records = (line.row.ref,)
    outcome.losses.extend(RuleLoss(kind, records, amount) for kind, amount in kinds)
    amount = Decimal(0)
    for _, part in kinds:
        amount = EXACT.add(amount, part)
    expressed = terms if total(terms) == amount else ()
    outcome.calculations.append(Calculation(tuple(kind for kind, _ in kinds), records, amount, expressed))


class _Receipts:
    def __init__(self, rows: Sequence[Row]) -> None:
        self._rows = rows

    def of(self, order: Row) -> tuple[list[Row], Decimal | None]:
        """The receipts of one order line and their sum; ``None`` when a quantity is not known."""
        found = [
            r for r in self._rows
            if r.texts["order_id"] == order.texts["order_id"] and r.texts["line_no"] in ("", order.texts["line_no"])
        ]  # fmt: skip
        received = Decimal(0)
        for receipt in found:
            quantity = receipt.numbers["quantity"]
            if quantity is None or not receipt.texts["line_no"]:
                return found, None
            received = EXACT.add(received, quantity)
        return found, received


def evaluate_invoices(case: Case) -> Outcome:
    outcome = Outcome()
    orders = case.rows["orders.csv"]
    receipts = _Receipts(case.rows["receipts.csv"])
    lines = net_lines(case, case.rows["invoices.csv"], SHAPE, outcome)
    # Oldest first: an earlier line takes its delivery before a later one.
    lines.sort(key=lambda item: (item.row.dates["invoiced_on"] or date.max, item.row.ref.key))
    consumed: dict[OrderKey, _Consumed] = {}
    earlier: list[tuple[NetLine, Row | None]] = []
    for line in lines:
        day = line.row.dates["invoiced_on"]
        if day is not None and day > case.period_to:
            continue
        judged = day is not None and day >= case.period_from
        # Earlier lines are context: they consume receipts and can be repeated, but are not judged.
        report = outcome if judged or day is None else Outcome()
        _judge(case, line, _match(line.row, orders), receipts, consumed, earlier, report)
    return outcome


def _judge(
    case: Case,
    line: NetLine,
    match: _Match,
    receipts: _Receipts,
    consumed: dict[OrderKey, _Consumed],
    earlier: list[tuple[NetLine, Row | None]],
    outcome: Outcome,
) -> None:
    row, order = line.row, match.order
    used = None
    if order is not None:
        used = consumed.setdefault((order.texts["order_id"], order.texts["line_no"]), _Consumed())
    problem = line.blocked or match.problem
    if row.dates["invoiced_on"] is None or line.quantity is None or line.money is None or not row.texts["currency"]:
        problem = problem or "missing_value"
    elif row.texts["currency"] != case.currency:
        problem = problem or "other_currency"
    if problem is not None or line.quantity is None or line.money is None:
        outcome.open([row], problem or "missing_value", "the line cannot be compared with an order")
        if used is not None:
            used.unknown = True
        return
    if not line.quantity or not line.money:
        return
    received_rows, received = receipts.of(order) if order is not None else ([], Decimal(0))
    covered = order is not None and used is not None and received is not None and not used.unknown
    remaining = Decimal(0)
    if used is not None and received is not None and covered:
        remaining = max(EXACT.subtract(received, used.quantity), Decimal(0))
    excess = EXACT.subtract(line.quantity, remaining)
    if _repeats(line, order, earlier) and (order is None or (covered and excess > case.quantity_tolerance)):
        _loss(outcome, line, [("DUPLICATE_BILLING", line.money)], money_terms(line, SHAPE))
        return
    earlier.append((line, order))
    if order is None:
        _loss(outcome, line, [("NO_ORDER", line.money)], money_terms(line, SHAPE))
        return
    assert used is not None  # an order line always has its consumption
    _compare(case, line, order, used, received_rows, received, remaining, outcome)
    used.quantity = EXACT.add(used.quantity, line.quantity)
    used.lines.append(line)


def _compare(
    case: Case,
    line: NetLine,
    order: Row,
    used: _Consumed,
    received_rows: Sequence[Row],
    received: Decimal | None,
    remaining: Decimal,
    outcome: Outcome,
) -> None:
    price = order.numbers["unit_price"]
    if price is None or not order.texts["currency"]:
        outcome.open([line.row], "missing_value", f"{order.ref.text()} states no price or currency")
        return
    if order.texts["currency"] != case.currency:
        outcome.open([line.row], "other_currency", f"{order.ref.text()} is in another currency")
        return
    assert line.quantity is not None and line.money is not None  # checked by the caller
    factor = (order, "unit_price")
    agreed = EXACT.multiply(line.quantity, price)
    kinds: list[tuple[LossKind, Decimal]] = []
    if above(line.money, agreed, case.price_tolerance_percent):
        kinds.append(("OVERPRICED", EXACT.subtract(line.money, agreed)))
    priced = bool(kinds)
    excess = EXACT.subtract(line.quantity, remaining)
    if received is None or used.unknown:
        outcome.open([line.row], "missing_value", f"the received quantity of {order.ref.text()} is not known")
    elif excess > case.quantity_tolerance and price:
        kinds.append(("OVERBILLED_QUANTITY", EXACT.multiply(excess, price)))
    if not kinds:
        return
    over = any(kind == "OVERBILLED_QUANTITY" for kind, _ in kinds)
    taken: list[Term] = []
    if over and remaining > 0:
        # Taken from the excess: what was received, less what earlier lines used of it.
        taken = [Term("MINUS", r, ("quantity",), (factor,)) for r in received_rows]
        taken += [t for other in used.lines for t in context(quantity_terms(other, SHAPE, factor))]
    own = quantity_terms(line, SHAPE, factor)
    if priced and over:
        terms = (*money_terms(line, SHAPE), *taken)
    elif priced:
        terms = (*money_terms(line, SHAPE), *context(negated(own)))
    else:
        terms = (*own, *taken)
    _loss(outcome, line, kinds, terms)
