# © Artur Czarnecki. All rights reserved.

"""Time entry to contract to invoice line: the billed rate, and billable work that no line covers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Final

from .case import Case, Row
from .errors import refused
from .netting import BilledShape, NetLine, below, money_terms, net_lines, quantity_terms, unique_rows
from .outcome import (
    EXACT,
    Calculation,
    Outcome,
    RuleLoss,
    Term,
    UndecidedCode,
    context,
    negated,
    total,
)

SHAPE: Final = BilledShape("hours", "hourly_rate", ("project_id", "role", "period_from", "period_to"))


@dataclass(frozen=True, slots=True)
class _Found:
    contract: Row | None = None
    #: Why no contract can be named; ``None`` with no contract means the day is outside every contract.
    problem: UndecidedCode | None = None


def _fits(contract: Row, project: str, role: str) -> bool:
    return contract.texts["project_id"] in ("", project) and contract.texts["role"] in ("", role)


def _overlapping(contracts: Sequence[Row], project: str, role: str, first: date, last: date) -> _Found:
    """The one contract that holds for the project and role in the days from ``first`` to ``last``."""
    found: list[Row] = []
    for item in contracts:
        start, end = item.dates["valid_from"], item.dates["valid_to"]
        if not _fits(item, project, role) or (start and start > last) or (end and end < first):
            continue
        if not (start and end and item.texts["project_id"] and item.texts["role"]):
            return _Found(problem="missing_value")
        found.append(item)
    if not found:
        return _Found()
    ordered = sorted(found, key=lambda item: item.dates["valid_from"] or date.min)
    for left, right in zip(ordered, ordered[1:]):
        if (right.dates["valid_from"] or date.min) <= (left.dates["valid_to"] or date.max):
            return _Found(problem="ambiguous_contract")
    if len({(item.numbers["hourly_rate"], item.texts["currency"]) for item in ordered}) > 1:
        return _Found(problem="rate_change")
    return _Found(ordered[0])


def _rate_problem(contract: Row, currency: str) -> UndecidedCode | None:
    if contract.numbers["hourly_rate"] is None or not contract.texts["currency"]:
        return "missing_value"
    return None if contract.texts["currency"] == currency else "other_currency"


@dataclass(slots=True)
class _Billed:
    """One invoice line and the hours of it that no time entry has used yet."""

    line: NetLine
    left: Decimal

    def covers(self, project: str, role: str, day: date) -> bool:
        row = self.line.row
        start, end = row.dates["period_from"], row.dates["period_to"]
        return (
            row.texts["project_id"] in ("", project)
            and row.texts["role"] in ("", role)
            and (start is None or start <= day)
            and (end is None or end >= day)
        )

    @property
    def known(self) -> bool:
        row = self.line.row
        stated = all((row.texts["project_id"], row.texts["role"], row.dates["period_from"], row.dates["period_to"]))
        return stated and self.line.blocked is None and self.line.quantity is not None


@dataclass(slots=True)
class _Allowed:
    """One billable entry within its contract and cap."""

    row: Row
    allowed: Decimal
    uncovered: Decimal
    sources: list[_Billed] = field(default_factory=list)


def evaluate_time(case: Case) -> Outcome:
    outcome = Outcome()
    contracts = case.rows["contracts.csv"]
    lines = net_lines(case, case.rows["invoice_lines.csv"], SHAPE, outcome)
    for line in lines:
        _judge_rate(case, line, contracts, outcome)
    _unbilled(case, lines, contracts, outcome)
    return outcome


def _judge_rate(case: Case, line: NetLine, contracts: Sequence[Row], outcome: Outcome) -> None:
    row = line.row
    start, end = row.dates["period_from"], row.dates["period_to"]
    if (start and start > case.period_to) or (end and end < case.period_from):
        return
    problem = line.blocked
    project, role = row.texts["project_id"], row.texts["role"]
    if not (start and end and project and role and row.texts["currency"]) or line.money is None:
        problem = problem or "missing_value"
    elif row.texts["currency"] != case.currency:
        problem = problem or "other_currency"
    if problem is None and line.quantity and start and end:
        found = _overlapping(contracts, project, role, start, end)
        if found.contract is None:
            problem = found.problem or "no_contract"
        else:
            problem = _rate_problem(found.contract, case.currency)
            if problem is None:
                _underbilled(case, line, found.contract, outcome)
    if problem is not None:
        outcome.open([row], problem, "the billed rate cannot be compared with a contract rate")


def _underbilled(case: Case, line: NetLine, contract: Row, outcome: Outcome) -> None:
    rate = contract.numbers["hourly_rate"]
    assert rate is not None and line.quantity is not None and line.money is not None  # checked by the caller
    agreed = EXACT.multiply(line.quantity, rate)
    if not below(line.money, agreed, case.price_tolerance_percent):
        return
    amount = EXACT.subtract(agreed, line.money)
    terms = (*quantity_terms(line, SHAPE, (contract, "hourly_rate")), *context(negated(money_terms(line, SHAPE))))
    records = (line.row.ref,)
    outcome.losses.append(RuleLoss("UNDERBILLED_RATE", records, amount))
    expressed = terms if total(terms) == amount else ()
    outcome.calculations.append(Calculation(("UNDERBILLED_RATE",), records, amount, expressed))


def _billable(case: Case, outcome: Outcome) -> tuple[list[Row], set[tuple[str, str]]]:
    """The billable entries, and the (project, role) pairs with an entry that may or may not count."""
    entries: list[Row] = []
    doubtful: set[tuple[str, str]] = set()
    for row in unique_rows(case.rows["time_entries.csv"], outcome):
        billable = row.texts["billable"]
        if billable not in ("yes", "no", ""):
            raise refused("bad_value", f"{row.ref.text()}: billable is yes or no")
        if billable == "no":
            continue
        day = row.dates["worked_on"]
        stated = billable and day and row.numbers["hours"] is not None
        if stated and row.texts["project_id"] and row.texts["role"]:
            entries.append(row)
            continue
        doubtful.add((row.texts["project_id"], row.texts["role"]))
        if day is None or case.period_from <= day <= case.period_to:
            outcome.open([row], "missing_value", "the entry lacks a value that says whether it is billable work")
    entries.sort(key=lambda item: (item.dates["worked_on"] or date.max, item.ref.key))
    return entries, doubtful


def _unbilled(case: Case, lines: Sequence[NetLine], contracts: Sequence[Row], outcome: Outcome) -> None:
    entries, doubtful = _billable(case, outcome)
    billed = [_Billed(line, line.quantity if line.quantity is not None else Decimal(0)) for line in lines]
    billed.sort(
        key=lambda item: (
            item.line.row.dates["period_to"] or date.max,
            item.line.row.dates["period_from"] or date.max,
            item.line.row.ref.key,
        )
    )
    #: Entries by contract row and calendar month; the cap holds for one such group.
    months: dict[tuple[str, int, int], list[_Allowed]] = {}
    used: dict[tuple[str, int, int], Decimal] = {}
    held: dict[tuple[str, int, int], Row] = {}
    for row in entries:
        day, hours = row.dates["worked_on"], row.numbers["hours"]
        assert day is not None and hours is not None  # only complete entries are kept
        project, role = row.texts["project_id"], row.texts["role"]
        judged = case.period_from <= day <= case.period_to
        found = _overlapping(contracts, project, role, day, day)
        problem = found.problem if found.contract is None else _rate_problem(found.contract, case.currency)
        if problem is not None:
            if judged:
                outcome.open([row], problem, "no one contract rate applies to the entry")
            continue
        if found.contract is None:
            continue
        group = (found.contract.record_key, day.year, day.month)
        held[group] = found.contract
        cap = found.contract.numbers["monthly_hours_cap"]
        spent = used.get(group, Decimal(0))
        allowed = hours if cap is None else max(min(hours, EXACT.subtract(cap, spent)), Decimal(0))
        used[group] = EXACT.add(spent, hours)
        item = _Allowed(row, allowed, allowed)
        for source in billed:
            if item.uncovered and source.left > 0 and source.covers(project, role, day):
                taken = min(source.left, item.uncovered)
                source.left = EXACT.subtract(source.left, taken)
                item.uncovered = EXACT.subtract(item.uncovered, taken)
                item.sources.append(source)
        months.setdefault(group, []).append(item)
    for group, items in months.items():
        _month(case, held[group], items, billed, doubtful, outcome)


def _month(
    case: Case,
    contract: Row,
    items: Sequence[_Allowed],
    billed: Sequence[_Billed],
    doubtful: set[tuple[str, str]],
    outcome: Outcome,
) -> None:
    lost = [
        item for item in items
        if item.uncovered > 0 and case.period_from <= (item.row.dates["worked_on"] or date.min) <= case.period_to
    ]  # fmt: skip
    if not lost:
        return
    project, role = contract.texts["project_id"], contract.texts["role"]
    cap = contract.numbers["monthly_hours_cap"]
    rows = [item.row for item in lost]
    if cap is None:
        outcome.open(rows, "missing_value", f"{contract.ref.text()} states no monthly cap")
        return
    unclear = [
        source for source in billed
        if not source.known
        and any(source.covers(project, role, item.row.dates["worked_on"] or date.min) for item in lost)
    ]  # fmt: skip
    if unclear or (project, role) in doubtful:
        outcome.open(rows, "missing_value", "a billed line or an entry of this project and role is incomplete")
        return
    rate = contract.numbers["hourly_rate"]
    assert rate is not None  # checked before the entry was kept
    amount = Decimal(0)
    for item in lost:
        amount = EXACT.add(amount, EXACT.multiply(item.uncovered, rate))
    records = tuple(sorted(item.row.ref for item in lost))
    outcome.losses.append(RuleLoss("UNBILLED_WORK", records, amount))
    terms, ceiling = _terms(case, contract, items, lost)
    expressed = terms if total(terms, ceiling) == amount else ()
    outcome.calculations.append(
        Calculation(("UNBILLED_WORK",), records, amount, expressed, ceiling if expressed else None)
    )


def _terms(
    case: Case, contract: Row, items: Sequence[_Allowed], lost: Sequence[_Allowed]
) -> tuple[tuple[Term, ...], Term]:
    """All work of the contract month, not above the cap, less the invoice lines that cover it."""
    factor = (contract, "hourly_rate")
    counted = {item.row.ref for item in lost}
    terms = [Term("PLUS", i.row, ("hours",), (factor,), context=i.row.ref not in counted) for i in items]
    sources: dict[str, _Billed] = {s.line.row.ref.key: s for i in items for s in i.sources}
    for source in sources.values():
        # A line in another currency still bills the hours, but cannot stand in a sum of this one.
        if source.line.row.texts["currency"] == case.currency:
            terms.extend(context(negated(quantity_terms(source.line, SHAPE, factor))))
    return tuple(terms), Term("PLUS", contract, ("monthly_hours_cap",), (factor,))
