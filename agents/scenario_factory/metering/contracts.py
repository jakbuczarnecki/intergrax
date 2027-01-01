# © Artur Czarnecki. All rights reserved.

"""Usage and cost records of SFP-S11-07.

Money is a whole number of millionths of a currency unit, never a float, and currencies are never
added to each other. A use without a cost says why; its total is then incomplete and names it.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Annotated, ClassVar, Literal, Self

from pydantic import model_validator

from ..contracts.base import (
    ArrayOf,
    CurrencyCode,
    Identifier,
    NonNegativeInt,
    PositiveInt,
    PrincipalRef,
    SfxContractModel,
    SfxRecord,
    Timestamp,
    bounded,
    sorted_set,
)

MICROS_PER_UNIT = 1_000_000
CostKind = Literal["MODEL", "PROVIDER", "HUMAN"]
UseUnit = Literal["TOKENS", "CALLS", "MINUTES"]


class Money(SfxContractModel):
    amount_micros: NonNegativeInt
    currency: CurrencyCode


class MeteredPeriod(SfxContractModel):
    """Start included, end excluded, UTC."""

    start: Timestamp
    end: Timestamp

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.end <= self.start:
            raise ValueError("the period ends after it starts")
        return self

    def holds(self, instant: str) -> bool:
        """``instant`` is a normalized ``Timestamp``; its fixed form sorts in time order."""
        return self.start <= instant < self.end


class ProviderPrice(SfxContractModel):
    """Price of one call of one provider capability."""

    capability_key: Annotated[str, bounded(512)]
    price_ref: Identifier
    unit_price: Money


class HumanRate(SfxContractModel):
    """Hourly rate of a role, stated by a person."""

    role: Identifier
    rate_ref: Identifier
    hourly: Money
    stated_by: PrincipalRef
    stated_at: Timestamp

    @model_validator(mode="after")
    def _person(self) -> Self:
        if self.stated_by.actor_kind != "HUMAN":
            raise ValueError("a rate is stated by a person")
        return self


class HumanTimeEntry(SfxContractModel):
    """Time a person states was spent; with who stated it and when."""

    entry_id: Identifier
    tenant_id: Identifier
    scenario_id: Identifier | None
    run_id: Identifier | None
    role: Identifier
    minutes: PositiveInt
    occurred_at: Timestamp
    stated_by: PrincipalRef
    stated_at: Timestamp

    @model_validator(mode="after")
    def _person(self) -> Self:
        if self.stated_by.actor_kind != "HUMAN":
            raise ValueError("human time is stated by a person")
        return self


class UseLine(SfxContractModel):
    """One metered use: its cost, or why the cost is not known."""

    use_id: Identifier
    kind: CostKind
    run_id: Identifier | None
    #: ``None``: the use belongs to no scenario that is known.
    scenario_id: Identifier | None
    #: Model id, provider capability key or human role.
    subject: Annotated[str, bounded(512)]
    vendor: Annotated[str, bounded(256, min_length=0)]
    occurred_at: Timestamp
    quantity: NonNegativeInt | None
    unit: UseUnit
    cost: Money | None
    unknown_reason: Annotated[str, bounded(500)] | None
    price_ref: Identifier | None
    stated_by: Identifier | None = None
    stated_at: Timestamp | None = None

    @model_validator(mode="after")
    def _known_or_said_unknown(self) -> Self:
        if (self.cost is None) == (self.unknown_reason is None):
            raise ValueError("a use has a cost, or a reason why the cost is unknown")
        return self


class CostTotal(SfxContractModel):
    """Known cost per currency. Unknown uses are named; with any of them the total is incomplete."""

    known: Annotated[ArrayOf[Money], sorted_set("currency")]
    unknown_use_ids: Annotated[ArrayOf[Identifier], sorted_set()]
    complete: bool


def total_of(uses: Iterable[UseLine]) -> CostTotal:
    amounts: dict[str, int] = {}
    unknown: list[str] = []
    for use in uses:
        if use.cost is None:
            unknown.append(use.use_id)
        else:
            amounts[use.cost.currency] = amounts.get(use.cost.currency, 0) + use.cost.amount_micros
    return CostTotal(
        known=tuple(Money(amount_micros=value, currency=key) for key, value in sorted(amounts.items())),
        unknown_use_ids=tuple(sorted(unknown)),
        complete=not unknown,
    )


class ScenarioCost(SfxContractModel):
    #: ``None`` is the line of use that belongs to no scenario.
    scenario_id: Identifier | None
    total: CostTotal


class RunCost(SfxContractModel):
    run_id: Identifier
    scenario_id: Identifier | None
    total: CostTotal


def scenario_costs(uses: Sequence[UseLine]) -> tuple[ScenarioCost, ...]:
    keys = sorted({use.scenario_id for use in uses}, key=lambda item: (item is None, item or ""))
    return tuple(ScenarioCost(scenario_id=key, total=total_of(u for u in uses if u.scenario_id == key)) for key in keys)


def run_costs(uses: Sequence[UseLine]) -> tuple[RunCost, ...]:
    grouped: dict[str, list[UseLine]] = {}
    for use in uses:
        if use.run_id is not None:
            grouped.setdefault(use.run_id, []).append(use)
    return tuple(
        RunCost(run_id=key, scenario_id=items[0].scenario_id, total=total_of(items))
        for key, items in sorted(grouped.items())
    )


class UsageCostStatement(SfxRecord):
    """Cost of one tenant in one period: per use, per run, per scenario and in total."""

    SCHEMA_ID: ClassVar[str] = "sfx.usage_cost_statement.v1"

    schema_version: Literal["sfx.usage_cost_statement.v1"]
    tenant_id: Identifier
    period: MeteredPeriod
    uses: Annotated[ArrayOf[UseLine], sorted_set("use_id")]
    runs: ArrayOf[RunCost]
    scenarios: ArrayOf[ScenarioCost]
    tenant_total: CostTotal

    @model_validator(mode="after")
    def _sums_agree(self) -> Self:
        if self.tenant_total != total_of(self.uses):
            raise ValueError("the tenant total is not the metered total of the uses")
        if self.scenarios != scenario_costs(self.uses) or self.runs != run_costs(self.uses):
            raise ValueError("the scenario and run lines do not add up to the metered uses")
        return self
