# © Artur Czarnecki. All rights reserved.

"""Priced cost dimension of the canonical execution budget ledger (IIS-W5-07).

Not a second ledger: a ``CostAccount`` is owned by one ``InMemoryExecutionBudgetLedger``, is mutated
only under that ledger's lock and is persisted in that ledger's snapshot.

Amounts are integer millionths of the price table currency, rounded up, so conservation is exact. A
price that is not known is ``None`` and is counted as an unknown charge, never as zero: with a cost
limit, an unknown charge makes the remaining cost unknown and every further admission is refused.

A child may hold a cost reservation. A charge goes to the nearest reservation on the way to the root
(its own or an ancestor's), else to the root. A reservation commits the larger of its allowance and
what was actually spent under it, so an overrun is visible to every sibling at once and is never lost.
Release moves the actual spend to the backing scope and drops the reservation, so the unused part is
returned exactly once.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Iterable
from dataclasses import dataclass, field

from intergrax.contracts.execution_identity import ExecutionId
from intergrax.runtime.execution.budget.aggregate_accounting import ModelUsage, PriceSource, price_usages
from intergrax.runtime.execution.budget.models import ExecutionBudgetReservationError
from intergrax.runtime.execution.budget.price_table import FilePriceSource

MICROS_PER_UNIT = 1_000_000
# Float noise of the rate multiplication must not round an exact amount up by one millionth.
_ROUNDING_TOLERANCE = 1e-6


def price_call_micros(
    prices: PriceSource | None,
    *,
    provider: str,
    model_id: str,
    input_tokens: int,
    output_tokens: int,
) -> int | None:
    """Cost of one call in millionths; ``None`` when the price is not known."""
    if prices is None or not model_id:
        return None
    usage = ModelUsage(model_id=model_id, input_tokens=input_tokens, output_tokens=output_tokens, provider=provider)
    total, unpriced = price_usages((usage,), prices)
    if total is None or unpriced:
        return None
    return max(math.ceil(total * MICROS_PER_UNIT - _ROUNDING_TOLERANCE), 0)


@dataclass(frozen=True, slots=True)
class CostHoldState:
    """One cost reservation; ``backing`` is None when the root backs it."""

    execution_id: ExecutionId
    backing: ExecutionId | None
    allowance_micros: int
    consumed_micros: int


@dataclass(frozen=True, slots=True)
class CostState:
    """Persisted cost dimension. The default is the state of a snapshot written before it existed."""

    limit_micros: int | None = None
    consumed_micros: int = 0
    unknown_charges: int = 0
    holds: tuple[CostHoldState, ...] = ()
    # ``price_ref@digest`` of the source that prices the charges; None without a versioned source.
    price_basis: str | None = None


def price_basis(prices: PriceSource | None) -> str | None:
    """``price_ref@digest`` of a verified price table, the same text in ledger and routing records."""
    if isinstance(prices, FilePriceSource):
        return f"{prices.price_ref}@{prices.digest}"
    return None


@dataclass(slots=True, eq=False)
class CallCostBook:
    """Worst-case cost of the calls of one ledger that are admitted and not yet settled."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    reserved_micros: int = 0


@dataclass(slots=True)
class _Hold:
    backing: ExecutionId | None
    allowance: int
    consumed: int = 0


class CostAccount:
    """Cost limit, spend and reservations of one Run; every call is made under the ledger lock.

    ``lineage`` arguments are the execution followed by its ancestors, nearest first.
    """

    def __init__(self, limit_micros: int | None = None) -> None:
        if limit_micros is not None and limit_micros < 0:
            raise ValueError("cost limit must not be negative")
        self._limit = limit_micros
        self._consumed = 0
        self._unknown = 0
        self._holds: dict[ExecutionId, _Hold] = {}

    @property
    def limit_micros(self) -> int | None:
        return self._limit

    def limited(self, lineage: Iterable[ExecutionId]) -> bool:
        return self._limit is not None or self._scope(lineage) is not None

    def available(self, lineage: Iterable[ExecutionId]) -> int | None:
        """Cost still free for the lineage; None when nothing limits it. Negative after an overrun.

        A backing scope already counts the hold the walk comes from, so the unspent part of that
        hold is added back there: a reservation is usable by its holder, and a backing scope narrows
        it only when the money is no longer there (overrun by it or by a sibling).
        """
        scopes: list[int] = []
        unspent = 0  # of the hold the walk comes from, already counted by the next scope
        scope = self._scope(lineage)
        while scope is not None:
            hold = self._holds[scope]
            under = self._committed_under(scope)
            scopes.append(hold.allowance - hold.consumed - under + unspent)
            unspent = max(max(hold.allowance, hold.consumed + under) - self._spent_under(scope), 0)
            scope = hold.backing
        if self._limit is not None:
            scopes.append(self._limit - self._consumed - self._committed_under(None) + unspent)
        return min(scopes) if scopes else None

    def admission_error(self, lineage: tuple[ExecutionId, ...]) -> str | None:
        """Why no new priced work may start; None when it may."""
        available = self.available(lineage)
        if available is None:
            return None
        if self._unknown:
            return "cost of an earlier call is unknown, the remaining cost budget is unknown"
        if available <= 0:
            return "cost budget exhausted"
        return None

    def reserve(self, execution_id: ExecutionId, parent_lineage: tuple[ExecutionId, ...], micros: int) -> None:
        if micros < 0:
            raise ExecutionBudgetReservationError("cost reservation must not be negative")
        if self._unknown:
            raise ExecutionBudgetReservationError("cost reservation refused: the spent cost is unknown")
        available = self.available(parent_lineage)
        if available is not None and micros > available:
            raise ExecutionBudgetReservationError(
                f"cost reservation of {micros} exceeds the available {max(available, 0)}",
            )
        self._holds[execution_id] = _Hold(backing=self._scope(parent_lineage), allowance=micros)

    def assert_releasable(self, execution_id: ExecutionId) -> None:
        if any(hold.backing == execution_id for hold in self._holds.values()):
            raise ExecutionBudgetReservationError(
                f"execution {execution_id!r} still has unreleased child cost reservations",
            )

    def release(self, execution_id: ExecutionId) -> None:
        """Commit the spend of a reservation to its backing scope; a no-op without a reservation."""
        hold = self._holds.pop(execution_id, None)
        if hold is None:
            return
        self._add(hold.backing, hold.consumed)

    def settle_all(self) -> None:
        while self._holds:
            backing = {hold.backing for hold in self._holds.values()}
            leaves = [execution_id for execution_id in self._holds if execution_id not in backing]
            if not leaves:
                raise ExecutionBudgetReservationError("cost reservations form a cycle")
            for execution_id in leaves:
                self.release(execution_id)

    def record(self, lineage: tuple[ExecutionId, ...], micros: int | None) -> str | None:
        """Record money already spent; returns why the limit no longer holds, else None.

        The spend is recorded even when it overruns: refusing to record it would undercount.
        """
        limited = self.limited(lineage)
        if micros is None:
            self._unknown += 1
            return "model price is unknown and a cost limit is set" if limited else None
        if micros < 0:
            raise ExecutionBudgetReservationError("cost charge must not be negative")
        self._add(self._scope(lineage), micros)
        available = self.available(lineage)
        return "cost budget exceeded" if available is not None and available < 0 else None

    def known_consumed_micros(self) -> int | None:
        """Total spend of the Run; None when any charge of it had an unknown price."""
        if self._unknown:
            return None
        return self._consumed + sum(hold.consumed for hold in self._holds.values())

    def export_state(self) -> CostState:
        return CostState(
            limit_micros=self._limit,
            consumed_micros=self._consumed,
            unknown_charges=self._unknown,
            holds=tuple(
                CostHoldState(execution_id, hold.backing, hold.allowance, hold.consumed)
                for execution_id, hold in self._holds.items()
            ),
        )

    def restore_state(self, state: CostState) -> None:
        self._limit = state.limit_micros
        self._consumed = state.consumed_micros
        self._unknown = state.unknown_charges
        self._holds = {
            hold.execution_id: _Hold(hold.backing, hold.allowance_micros, hold.consumed_micros) for hold in state.holds
        }

    def _scope(self, lineage: Iterable[ExecutionId]) -> ExecutionId | None:
        return next((execution_id for execution_id in lineage if execution_id in self._holds), None)

    def _add(self, scope: ExecutionId | None, micros: int) -> None:
        if scope is None:
            self._consumed += micros
        else:
            self._holds[scope].consumed += micros

    def _spent_under(self, scope: ExecutionId) -> int:
        """Money actually charged to the hold and to every hold it backs."""
        return self._holds[scope].consumed + sum(
            self._spent_under(execution_id) for execution_id, hold in self._holds.items() if hold.backing == scope
        )

    def _committed_under(self, scope: ExecutionId | None) -> int:
        return sum(
            max(hold.allowance, hold.consumed + self._committed_under(execution_id))
            for execution_id, hold in self._holds.items()
            if hold.backing == scope
        )


__all__ = [
    "MICROS_PER_UNIT",
    "CostAccount",
    "CostHoldState",
    "CostState",
    "price_call_micros",
]
