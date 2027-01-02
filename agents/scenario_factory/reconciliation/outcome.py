# © Artur Czarnecki. All rights reserved.

"""What the rule pack says about one case: losses, what cannot be decided, and how each amount follows."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from decimal import Context, Decimal, Inexact
from typing import Final, Literal

from .case import Ref, Row

LossKind = Literal[
    "OVERPRICED", "OVERBILLED_QUANTITY", "DUPLICATE_BILLING", "NO_ORDER", "UNBILLED_WORK", "UNDERBILLED_RATE"
]
UndecidedCode = Literal[
    "other_currency", "missing_value", "ambiguous_match", "ambiguous_contract", "ambiguous_credit", "orphan_credit",
    "credit_price_above", "credit_exceeds", "duplicate_key", "supplier_mismatch", "item_mismatch", "no_contract",
    "rate_change",
]  # fmt: skip
Sign = Literal["PLUS", "MINUS"]

#: Enough digits for products of the accepted numbers; a result that needs rounding is refused.
EXACT: Final = Context(prec=200, traps=[Inexact])


@dataclass(frozen=True, slots=True)
class Term:
    """``sign`` times columns of one record, times columns of other records; ``context`` is not lost."""

    sign: Sign
    row: Row
    columns: tuple[str, ...]
    others: tuple[tuple[Row, str], ...] = ()
    context: bool = True

    def product(self) -> Decimal:
        result = Decimal(1)
        for row, column in (*((self.row, name) for name in self.columns), *self.others):
            value = row.numbers[column]
            if value is None:
                raise ValueError(f"{row.ref.text()}: {column} is not known")
            result = EXACT.multiply(result, value)
        return result


def negated(terms: Sequence[Term]) -> tuple[Term, ...]:
    return tuple(replace(item, sign="MINUS" if item.sign == "PLUS" else "PLUS") for item in terms)


def context(terms: Sequence[Term]) -> tuple[Term, ...]:
    """The same terms, none of them naming a record that is lost."""
    return tuple(replace(item, context=True) for item in terms)


def total(terms: Sequence[Term], ceiling: Term | None = None) -> Decimal:
    """Added terms, not above the ceiling, minus the subtracted terms."""
    added = Decimal(0)
    taken = Decimal(0)
    for item in terms:
        if item.sign == "PLUS":
            added = EXACT.add(added, item.product())
        else:
            taken = EXACT.add(taken, item.product())
    if ceiling is not None:
        added = min(added, ceiling.product())
    return EXACT.subtract(added, taken)


@dataclass(frozen=True, slots=True)
class RuleLoss:
    kind: LossKind
    records: tuple[Ref, ...]
    amount: Decimal


@dataclass(frozen=True, slots=True)
class Undecided:
    records: tuple[Ref, ...]
    code: UndecidedCode
    why: str


@dataclass(frozen=True, slots=True)
class Calculation:
    """One finding: the losses of the same records together and the terms their sum follows from."""

    kinds: tuple[LossKind, ...]
    records: tuple[Ref, ...]
    amount: Decimal
    #: Empty when the amount cannot be written as a calculation over records.
    terms: tuple[Term, ...]
    ceiling: Term | None = None


@dataclass(slots=True)
class Outcome:
    losses: list[RuleLoss] = field(default_factory=list)
    undecided: list[Undecided] = field(default_factory=list)
    calculations: list[Calculation] = field(default_factory=list)

    def open(self, rows: Sequence[Row], code: UndecidedCode, why: str) -> None:
        entry = Undecided(tuple(row.ref for row in rows), code, why)
        if entry not in self.undecided:
            self.undecided.append(entry)
