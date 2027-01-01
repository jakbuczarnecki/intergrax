# © Artur Czarnecki. All rights reserved.

"""Reconciliation of a statement with a provider bill; every difference is named."""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal, Self

from pydantic import model_validator

from ..contracts.base import ArrayOf, Identifier, NonEmptyArrayOf, SfxContractModel, SfxRecord, bounded
from .contracts import MeteredPeriod, Money, UsageCostStatement, UseLine
from .errors import MeteringRefused

DifferenceCode = Literal[
    "BILLED_NOT_METERED",
    "METERED_NOT_BILLED",
    "AMOUNT_DIFFERS",
    "CURRENCY_DIFFERS",
    "METERED_COST_UNKNOWN",
    "VENDOR_NOT_RECORDED",
]


class BillLine(SfxContractModel):
    #: The model id or provider capability key the vendor charges for.
    subject: Annotated[str, bounded(512)]
    amount: Money


class ProviderBill(SfxContractModel):
    bill_id: Identifier
    vendor: Annotated[str, bounded(256)]
    kind: Literal["MODEL", "PROVIDER"]
    period: MeteredPeriod
    lines: NonEmptyArrayOf[BillLine]

    @model_validator(mode="after")
    def _one_line_per_subject_and_currency(self) -> Self:
        keys = [(line.subject, line.amount.currency) for line in self.lines]
        if len(set(keys)) != len(keys):
            raise ValueError("the bill names one subject twice in one currency; add the lines up first")
        return self


class Difference(SfxContractModel):
    code: DifferenceCode
    subject: Annotated[str, bounded(512)]
    billed: Money | None
    metered: Money | None
    use_ids: ArrayOf[Identifier]


class UsageReconciliation(SfxRecord):
    SCHEMA_ID: ClassVar[str] = "sfx.usage_reconciliation.v1"

    schema_version: Literal["sfx.usage_reconciliation.v1"]
    tenant_id: Identifier
    statement_digest: str
    bill_id: Identifier
    differences: ArrayOf[Difference]
    agrees: bool


def _metered(uses: list[UseLine]) -> dict[str, int]:
    amounts: dict[str, int] = {}
    for use in uses:
        if use.cost is not None:
            amounts[use.cost.currency] = amounts.get(use.cost.currency, 0) + use.cost.amount_micros
    return amounts


def _money(amount: int, currency: str) -> Money:
    return Money(amount_micros=amount, currency=currency)


def _of_subject(subject: str, billed: dict[str, int], uses: list[UseLine]) -> list[Difference]:
    ids = tuple(sorted(use.use_id for use in uses))
    found: list[Difference] = []
    unknown = tuple(sorted(use.use_id for use in uses if use.cost is None))
    if unknown:
        found.append(
            Difference(code="METERED_COST_UNKNOWN", subject=subject, billed=None, metered=None, use_ids=unknown)
        )
    metered = _metered(uses)
    if billed and metered and not set(billed) & set(metered):
        # No conversion: each side is stated in its own currency.
        for currency, amount in sorted(billed.items()):
            found.append(
                Difference(
                    code="CURRENCY_DIFFERS",
                    subject=subject,
                    billed=_money(amount, currency),
                    metered=None,
                    use_ids=ids,
                )
            )
        for currency, amount in sorted(metered.items()):
            found.append(
                Difference(
                    code="CURRENCY_DIFFERS",
                    subject=subject,
                    billed=None,
                    metered=_money(amount, currency),
                    use_ids=ids,
                )
            )
        return found
    for currency in sorted(set(billed) | set(metered)):
        bill, own = billed.get(currency), metered.get(currency)
        if bill == own:
            continue
        code: DifferenceCode = "AMOUNT_DIFFERS"
        if own is None:
            code = "BILLED_NOT_METERED" if not uses else "AMOUNT_DIFFERS"
        elif bill is None:
            code = "METERED_NOT_BILLED"
        found.append(
            Difference(
                code=code,
                subject=subject,
                billed=None if bill is None else _money(bill, currency),
                metered=None if own is None else _money(own, currency),
                use_ids=ids,
            )
        )
    return found


def reconcile(statement: UsageCostStatement, bill: ProviderBill) -> UsageReconciliation:
    """Compare per subject and currency; the bill covers exactly the period of the statement."""
    statement.verify_digest()
    if bill.period != statement.period:
        raise MeteringRefused(
            "sfx.metering.bill_period", "the bill covers another period; take a statement of the period of the bill"
        )
    of_kind = [use for use in statement.uses if use.kind == bill.kind]
    billed: dict[str, dict[str, int]] = {}
    for line in bill.lines:
        billed.setdefault(line.subject, {})[line.amount.currency] = line.amount.amount_micros
    metered: dict[str, list[UseLine]] = {}
    for use in of_kind:
        if use.vendor == bill.vendor:
            metered.setdefault(use.subject, []).append(use)
    differences: list[Difference] = []
    for subject in sorted(set(billed) | set(metered)):
        differences.extend(_of_subject(subject, billed.get(subject, {}), metered.get(subject, [])))
    # Use whose vendor is not recorded may or may not be on this bill; it is never dropped.
    nameless: dict[str, list[UseLine]] = {}
    for use in of_kind:
        if not use.vendor:
            nameless.setdefault(use.subject, []).append(use)
    for subject, uses in sorted(nameless.items()):
        differences.append(
            Difference(
                code="VENDOR_NOT_RECORDED",
                subject=subject,
                billed=None,
                metered=None,
                use_ids=tuple(sorted(use.use_id for use in uses)),
            )
        )
    return UsageReconciliation.sealed(
        tenant_id=statement.tenant_id,
        statement_digest=statement.canonical_digest,
        bill_id=bill.bill_id,
        differences=tuple(differences),
        agrees=not differences,
    )
