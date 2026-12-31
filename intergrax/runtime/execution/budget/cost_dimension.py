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

The worst case of an admitted, unsettled call is a ``CostBooking`` on the scope that will be charged.
Admissions and new reservations count it as spent there; recorded spend, the snapshot and the
remaining projection do not. Bookings are process state.

Lock order: call bound in-flight book, then durable ledger, then ledger. The bookings have no lock of
their own (they are guarded by the ledger lock) and the ledger never calls back into the call bound.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass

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
    total, _ = price_usages((usage,), prices)
    if total is None:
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
class CostBooking:
    """What is still booked of the worst case of one admitted call."""

    execution_id: ExecutionId
    # The reservation a charge of the call goes to; None for the root.
    scope: ExecutionId | None
    micros: int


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
        self._bookings: set[CostBooking] = set()

    @property
    def limit_micros(self) -> int | None:
        return self._limit

    def limited(self, lineage: Iterable[ExecutionId]) -> bool:
        return self._limit is not None or self._scope(lineage) is not None

    def in_flight_micros(self) -> int:
        return sum(booking.micros for booking in self._bookings)

    def available(self, lineage: Iterable[ExecutionId], *, booked: bool = False) -> int | None:
        """Cost still free for the lineage; None when nothing limits it. Negative after an overrun.

        A backing scope already counts the hold the walk comes from, so the unspent part of that
        hold is added back there: a reservation is usable by its holder, and a backing scope narrows
        it only when the money is no longer there (overrun by it or by a sibling). With ``booked``, the
        calls in flight count as spent in the scope that will be charged.
        """
        scopes: list[int] = []
        unspent = 0  # of the hold the walk comes from, already counted by the next scope
        scope = self._scope(lineage)
        while scope is not None:
            hold = self._holds[scope]
            spent = hold.consumed + self._booked(scope, booked)
            under = self._committed_under(scope, booked)
            scopes.append(hold.allowance - spent - under + unspent)
            unspent = max(max(hold.allowance, spent + under) - self._spent_under(scope, booked), 0)
            scope = hold.backing
        if self._limit is not None:
            root_spent = self._consumed + self._booked(None, booked)
            scopes.append(self._limit - root_spent - self._committed_under(None, booked) + unspent)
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
        available = self.available(parent_lineage, booked=True)
        if available is not None and micros > available:
            raise ExecutionBudgetReservationError(
                f"cost reservation of {micros} exceeds the available {max(available, 0)}",
            )
        self._holds[execution_id] = _Hold(backing=self._scope(parent_lineage), allowance=micros)

    def book(
        self,
        lineage: tuple[ExecutionId, ...],
        quote: Callable[[int], int],
    ) -> CostBooking | None:
        """Admit one call: ``quote`` turns the free cost into the worst case, which is booked if it fits.

        None, without asking for a quote, when nothing limits the lineage.
        """
        free = self.available(lineage, booked=True)
        if free is None:
            return None
        if self._unknown:
            raise ExecutionBudgetReservationError("cost of an earlier call is unknown, no new call is admitted")
        worst = quote(free)
        if worst < 0 or worst > free:
            raise ExecutionBudgetReservationError("the worst case of the call does not fit the remaining cost budget")
        booking = CostBooking(execution_id=lineage[0], scope=self._scope(lineage), micros=worst)
        self._bookings.add(booking)
        return booking

    def draw(self, booking: CostBooking, micros: int) -> None:
        """``micros`` of the booked call are now recorded spend: book that much less."""
        booking.micros = max(booking.micros - max(micros, 0), 0)

    def settle(self, booking: CostBooking, top_up_micros: int) -> None:
        """Drop the booking and record ``top_up_micros`` in its scope; only the first call has an effect.

        The scope is the one booked, or the one that backs it if that reservation was released since.
        """
        if booking not in self._bookings:
            return
        if top_up_micros < 0:
            raise ExecutionBudgetReservationError("cost charge must not be negative")
        self._bookings.remove(booking)
        self._add(booking.scope, top_up_micros)

    def holds_booking(self, booking: CostBooking) -> bool:
        return booking in self._bookings

    def rebook(self, booking: CostBooking) -> None:
        """Put a booking back whose settlement was not persisted."""
        if booking.scope not in self._holds:
            booking.scope = None
        self._bookings.add(booking)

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
        for booking in self._bookings:
            if booking.scope == execution_id:
                booking.scope = hold.backing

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
        # Calls of this process stay in flight across a reload; the state has no room for them.
        for booking in self._bookings:
            if booking.scope not in self._holds:
                booking.scope = None

    def _scope(self, lineage: Iterable[ExecutionId]) -> ExecutionId | None:
        return next((execution_id for execution_id in lineage if execution_id in self._holds), None)

    def _add(self, scope: ExecutionId | None, micros: int) -> None:
        if scope is None:
            self._consumed += micros
        else:
            self._holds[scope].consumed += micros

    def _booked(self, scope: ExecutionId | None, booked: bool) -> int:
        if not booked:
            return 0
        return sum(booking.micros for booking in self._bookings if booking.scope == scope)

    def _spent_under(self, scope: ExecutionId, booked: bool) -> int:
        """Money actually charged (and, with ``booked``, booked) under the hold and every hold it backs."""
        return (
            self._holds[scope].consumed
            + self._booked(scope, booked)
            + sum(
                self._spent_under(execution_id, booked)
                for execution_id, hold in self._holds.items()
                if hold.backing == scope
            )
        )

    def _committed_under(self, scope: ExecutionId | None, booked: bool) -> int:
        return sum(
            max(
                hold.allowance,
                hold.consumed + self._booked(execution_id, booked) + self._committed_under(execution_id, booked),
            )
            for execution_id, hold in self._holds.items()
            if hold.backing == scope
        )


__all__ = [
    "MICROS_PER_UNIT",
    "CostAccount",
    "CostBooking",
    "CostHoldState",
    "CostState",
    "price_call_micros",
]
