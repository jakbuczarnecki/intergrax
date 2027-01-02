# © Artur Czarnecki. All rights reserved.

"""AHS-W5-01: the declared envelope of one search and its consumption report.

This module holds no budget and grants nothing. The envelope is the authorized objective limits
written down in one place; admission and the hard aggregate limit stay with the aggregate
accounting authority, and the report is derived from that authority's durable records.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from intergrax.runtime.adaptive.agent_design_search.contracts import W2AggregateResourceLimits
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import (
    AdasAggregateUsage,
    AdasExperimentLimits,
    AdasReservationRecord,
    is_known_amount,
)
from intergrax.runtime.execution.budget.aggregate_accounting import PriceSource


class AdasArmCostBound(Protocol):
    """The highest cost one token of an arm can incur; ``None`` is unknown and blocks admission."""

    def max_cost_per_token(self) -> float | None: ...

    def priced_routes(self) -> tuple[tuple[str, str], ...] | None:
        """The only (provider slug, model id) routes an arm may use; None when none are priced."""
        ...


@dataclass(frozen=True, slots=True)
class AdasPriceCostBound:
    """Worst-case cost per token over the model routes an arm may use, from the versioned price table.

    Every route must have a known price: one unpriced route makes the bound unknown. The caller
    passes the price source of the Execution owner (XP-02); this class holds no prices.

    ``prices`` MUST be the Execution owner's price source (the XP-02 versioned price table), the same one
    the owner accounting prices settled usage with; a different table would let the grant clamp and the
    owner's cost disagree. This class cannot check that identity (the owner table exposes no version to
    compare), so the composition root is responsible; an arm may only use the declared routes, which the
    call bound enforces before every model call.
    """

    prices: PriceSource
    routes: tuple[tuple[str, str], ...]

    def max_cost_per_token(self) -> float | None:
        if not self.routes:
            return None
        worst_per_1k = 0.0
        for provider, model_id in self.routes:
            price = self.prices.price_for(model_id, provider)
            if price is None:
                return None
            worst_per_1k = max(worst_per_1k, price.input_per_1k, price.output_per_1k)
        return worst_per_1k / 1000.0

    def priced_routes(self) -> tuple[tuple[str, str], ...] | None:
        return self.routes if self.max_cost_per_token() is not None else None


@dataclass(frozen=True, slots=True)
class AdasSearchEnvelope:
    """Tokens, cost, time, parallelism, executions and candidates one search may use in total.

    ``candidates`` is ``None`` when the search declares no candidate limit; it is then reported as
    undeclared, never as another limit.
    """

    tokens: float
    cost: float
    deadline_at: datetime
    parallelism: int
    executions: int
    candidates: int | None

    def __post_init__(self) -> None:
        if not is_known_amount(self.tokens) or not is_known_amount(self.cost):
            raise ValueError("token and cost allowances must be finite and non-negative")
        if self.deadline_at.tzinfo is None:
            raise ValueError("deadline_at must be timezone-aware")
        for name, value, floor in (
            ("parallelism", self.parallelism, 1),
            ("executions", self.executions, 1),
        ):
            if type(value) is not int or value < floor:
                raise ValueError(f"{name} must be an integer of at least {floor}")
        if self.candidates is not None and (type(self.candidates) is not int or self.candidates < 0):
            raise ValueError("candidates must be None or a non-negative integer")

    @classmethod
    def from_w2_limits(cls, limits: W2AggregateResourceLimits) -> AdasSearchEnvelope:
        return cls(
            tokens=limits.aggregate_token_allowance,
            cost=limits.aggregate_monetary_allowance,
            deadline_at=limits.deadline_at,
            parallelism=limits.max_parallel_trials,
            executions=limits.max_root_executions,
            candidates=limits.max_candidates,
        )

    @property
    def accounting_limits(self) -> AdasExperimentLimits:
        """The limits the aggregate accounting authority is opened with."""
        return AdasExperimentLimits(
            max_executions=self.executions,
            token_allowance=self.tokens,
            monetary_allowance=self.cost,
            deadline_at=self.deadline_at,
        )


@dataclass(frozen=True, slots=True)
class AdasStopRecord:
    """Why dispatch stopped and which arms were refused; kept as evidence."""

    reason: str
    detail: str
    # Arms the stop kept from dispatch; arms of the same batch that were dispatched are kept apart.
    refused_labels: tuple[str, ...]
    dispatched_labels: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class AdasBudgetTotals:
    """Totals re-derived from the reservation records; ``None`` is unknown, never zero."""

    executions: int
    in_flight: int
    unknown_arms: int
    reserved_tokens: float
    reserved_monetary: float | None
    consumed_tokens: float | None
    consumed_monetary: float | None


def rederive_totals(records: Sequence[AdasReservationRecord]) -> AdasBudgetTotals:
    """Reserved is what unsettled reservations hold; consumed is what settled arms reported."""
    open_records = [item for item in records if not item.settled]
    settled = [item for item in records if item.settled]
    tokens = [item.actual_tokens for item in settled]
    money = [item.actual_monetary for item in settled]
    return AdasBudgetTotals(
        executions=sum(1 for item in records if item.arm),
        in_flight=len(open_records),
        unknown_arms=sum(1 for item in settled if item.actual_tokens is None or item.actual_monetary is None),
        reserved_tokens=math.fsum(item.reserved_tokens for item in open_records),
        reserved_monetary=None
        if any(item.reserved_monetary is None for item in open_records)
        else math.fsum(item.reserved_monetary for item in open_records if item.reserved_monetary is not None),
        consumed_tokens=None
        if any(value is None for value in tokens)
        else math.fsum(v for v in tokens if v is not None),
        consumed_monetary=None
        if any(value is None for value in money)
        else math.fsum(v for v in money if v is not None),
    )


def _sum(first: float | None, second: float | None) -> float | None:
    return None if first is None or second is None else math.fsum((first, second))


@dataclass(frozen=True, slots=True)
class AdasSearchBudgetReport:
    """Consumption against the declared envelope.

    ``charged_*`` is reserved plus consumed, the quantity the hard aggregate limit bounds.
    ``consistent`` holds only when the totals re-derived from the records equal the accounting
    authority's own reading, the bound limits equal the declared envelope and the records match
    the number of arms this search dispatched.
    """

    envelope: AdasSearchEnvelope
    totals: AdasBudgetTotals | None
    # None: unknown (a report rebuilt after a restart has no measured parallelism).
    candidates_admitted: int | None
    peak_parallelism: int | None
    charged_tokens: float | None
    charged_monetary: float | None
    exhausted: tuple[str, ...]
    exceeded: tuple[str, ...]
    seconds_to_deadline: float
    stops: tuple[AdasStopRecord, ...]
    consistent: bool
    # Reservations settled at a cost upper bound (failed arms), not at a measured cost.
    cost_bounded: tuple[str, ...] = ()

    @property
    def records_available(self) -> bool:
        return self.totals is not None


def build_search_budget_report(
    envelope: AdasSearchEnvelope,
    *,
    records: Sequence[AdasReservationRecord] | None,
    bound_limits: AdasExperimentLimits | None,
    usage: AdasAggregateUsage | None,
    now: datetime,
    candidates_admitted: int | None,
    peak_parallelism: int | None,
    dispatched: int,
    stops: Sequence[AdasStopRecord],
    search_run_id: str,
    cost_bounded: Sequence[str] = (),
) -> AdasSearchBudgetReport:
    """Report the envelope against the records; missing records leave the amounts unknown."""
    totals = None if records is None else rederive_totals(records)
    charged_tokens = charged_monetary = None
    exhausted: list[str] = []
    exceeded: list[str] = []
    consistent = False
    if totals is not None:
        charged_tokens = _sum(totals.consumed_tokens, totals.reserved_tokens)
        charged_monetary = _sum(totals.consumed_monetary, totals.reserved_monetary)
        for name, charged, limit in (
            ("tokens", charged_tokens, envelope.tokens),
            ("cost", charged_monetary, envelope.cost),
            ("executions", totals.executions, envelope.executions),
        ):
            if charged is not None and charged >= limit:
                exhausted.append(name)
            if charged is not None and charged > limit:
                exceeded.append(name)
        if peak_parallelism is not None and peak_parallelism > envelope.parallelism:
            exceeded.append("parallelism")
        if envelope.candidates is not None and candidates_admitted is not None:
            if candidates_admitted >= envelope.candidates:
                exhausted.append("candidates")
            if candidates_admitted > envelope.candidates:
                exceeded.append("candidates")
        # Other records of the scope (proposal or diagnosis calls, other searches) legitimately count
        # toward the aggregate; only the arms of this search are compared with what it dispatched.
        prefix = f"{search_run_id}:"
        own = sum(1 for item in (records or ()) if item.arm and item.execution_id.startswith(prefix))
        consistent = (
            charged_tokens is not None
            and charged_monetary is not None
            and bound_limits == envelope.accounting_limits
            and usage is not None
            and usage.executions == totals.executions
            and own == dispatched
            and _same(usage.tokens, charged_tokens)
            and _same(usage.monetary, charged_monetary)
        )
    return AdasSearchBudgetReport(
        envelope=envelope,
        totals=totals,
        candidates_admitted=candidates_admitted,
        peak_parallelism=peak_parallelism,
        charged_tokens=charged_tokens,
        charged_monetary=charged_monetary,
        exhausted=tuple(exhausted),
        exceeded=tuple(exceeded),
        seconds_to_deadline=(envelope.deadline_at - now).total_seconds(),
        stops=tuple(stops),
        consistent=consistent,
        cost_bounded=tuple(cost_bounded),
    )


def _same(first: float | None, second: float | None) -> bool:
    if first is None or second is None:
        return first is None and second is None
    return math.isclose(first, second, rel_tol=1e-9, abs_tol=1e-9)
