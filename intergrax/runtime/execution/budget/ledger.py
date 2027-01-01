# © Artur Czarnecki. All rights reserved.

"""Canonical execution budget ledger (UE-8B1)."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Protocol, runtime_checkable

from intergrax.contracts.execution_identity import (
    AttemptId,
    ExecutionId,
    RunId,
    validate_execution_id,
)
from intergrax.runtime.execution.budget.aggregate_accounting import PriceSource
from intergrax.runtime.execution.budget.cost_dimension import (
    CostAccount,
    CostBooking,
    price_basis,
    price_call_micros,
)
from intergrax.runtime.execution.budget.models import (
    BudgetReservationScope,
    BudgetUsageTotals,
    ChildBudgetAllocationDecision,
    ExecutionBudgetAllocationMode,
    ExecutionBudgetError,
    ExecutionBudgetExhaustedError,
    ExecutionBudgetReservationError,
    ExecutionBudgetReservationGrant,
    parse_reservation_request,
    reservation_remaining_to_run_budget,
    run_budget_to_usage_totals,
)
from intergrax.runtime.execution.budget.owner_accounting_factory import load_configured_price_source
from intergrax.runtime.execution.budget.snapshot import (
    PersistedBudgetRecord,
    RunBudgetLedgerSnapshot,
)
from intergrax.runtime.nexus.budget.budget_models import RunBudget

# Oldest first out; bounds the accounts of paused runs that are never resumed.
_MAX_PAUSED_ACCOUNTS = 4096

ROOT_BUDGET_POOL_PARENT: ExecutionId = validate_execution_id("exec_00000000000000000000000000000001")


# Counters that are charged when new work starts. Tokens, wall time and cost are settlement of work
# already dispatched and are recorded even on a closed execution, so that actuals are never lost.
def _starts_work(amounts: BudgetUsageTotals) -> bool:
    """Whether ``amounts`` books new work, as opposed to settling usage of work already started."""
    return bool(
        amounts.llm_calls
        or amounts.tool_calls
        or amounts.rag_invocations
        or amounts.websearch_invocations
        or amounts.planner_iterations
        or amounts.replans
    )


@dataclass
class _ReservationRecord:
    execution_id: ExecutionId
    parent_execution_id: ExecutionId
    mode: ExecutionBudgetAllocationMode
    allowance: BudgetUsageTotals
    reserved_scope: BudgetReservationScope
    consumed: BudgetUsageTotals
    child_reserved: BudgetUsageTotals
    released: bool = False


class ExecutionBudgetLedger(Protocol):
    """Canonical hierarchical budget accounting and enforcement."""

    def grant_child_budget(
        self,
        *,
        execution_id: ExecutionId,
        parent_execution_id: ExecutionId,
        decision: ChildBudgetAllocationDecision,
    ) -> ExecutionBudgetReservationGrant:
        """Validate and record child budget participation."""

    def release_child_budget(self, execution_id: ExecutionId) -> None:
        """Release unused exclusive reservation for ``execution_id``."""

    def ensure_shared_participant(
        self,
        execution_id: ExecutionId,
        *,
        parent_execution_id: ExecutionId,
    ) -> None:
        """Register a shared participant when absent (idempotent)."""

    def consume_budget(
        self,
        execution_id: ExecutionId,
        amounts: BudgetUsageTotals,
    ) -> None:
        """Consume budget against the effective grant for ``execution_id``."""

    def snapshot_root_available(self) -> RunBudget:
        """Return remaining capacity at the Run root pool."""

    def snapshot_reservation_remaining(self, execution_id: ExecutionId) -> RunBudget:
        """Return remaining capacity of the reservation held by ``execution_id``."""
        ...

    def close_execution(self, execution_id: ExecutionId) -> None:
        """Refuse new grants and new work of an execution and its descendants (cancel, deadline)."""

    def cost_tracked(self) -> bool:
        """True when a cost limit, a cost reservation or a price source exists."""
        ...

    def cost_admission_error(self, execution_id: ExecutionId) -> str | None:
        """Why no new priced work may start for this execution; None when it may."""

    def cost_available_micros(self, execution_id: ExecutionId) -> int | None:
        """Cost still free for this execution; None when nothing limits it."""

    def book_call_cost(self, execution_id: ExecutionId, quote: Callable[[int], int]) -> CostBooking | None:
        """Atomically admit and book the worst case of one call; None when nothing limits its cost.

        ``quote`` gets the cost still free of recorded spend, reservations and calls in flight.
        """

    def draw_call_cost(self, booking: CostBooking, micros: int) -> None:
        """Reduce a booking by the part of it that is now recorded spend."""

    def settle_call_cost(self, booking: CostBooking, top_up_micros: int) -> None:
        """Drop the booking, recording ``top_up_micros`` of it as spent; only once."""

    def price_call(self, *, provider: str, model_id: str, input_tokens: int, output_tokens: int) -> int | None:
        """Price of a call in millionths; None when unknown."""

    def charge_cost(self, execution_id: ExecutionId, micros: int | None) -> str | None:
        """Record money already spent (None: unknown price); returns why the limit no longer holds."""


@runtime_checkable
class _CostTracking(Protocol):
    def cost_tracked(self) -> bool: ...


def ledger_tracks_cost(ledger: ExecutionBudgetLedger) -> bool:
    """A ledger without the cost capability holds no cost limit or price: its cost stays unknown."""
    return isinstance(ledger, _CostTracking) and ledger.cost_tracked()


def create_execution_budget_ledger(
    run_budget: RunBudget | None,
    *,
    cost_limit_micros: int | None = None,
    prices: PriceSource | None = None,
) -> InMemoryExecutionBudgetLedger:
    """Create one canonical in-memory ledger for a Run from its root limits."""
    limits = run_budget if run_budget is not None else RunBudget()
    return InMemoryExecutionBudgetLedger(root_limits=limits, cost_limit_micros=cost_limit_micros, prices=prices)


class ExecutionBudgetLedgerFactory(Protocol):
    """Create one mutable ledger instance per Run lifecycle."""

    def create_ledger(
        self,
        run_budget: RunBudget | None = None,
        *,
        tenant_id: str | None = None,
        run_id: RunId | None = None,
        attempt_id: AttemptId | None = None,
    ) -> ExecutionBudgetLedger:
        """Return a fresh ledger for the active Run."""
        ...


@dataclass(frozen=True, slots=True)
class RunBudgetExecutionBudgetLedgerFactory:
    """Default factory that instantiates in-memory ledgers from ``RunBudget``.

    The account of a paused run attempt is kept in this process, so its resume does not start from
    zero; it is dropped when the attempt ends. A process restart loses it: use the durable ledger
    where consumption has to survive one.
    """

    default_run_budget: RunBudget | None = None
    cost_limit_micros: int | None = None
    prices: PriceSource | None = None
    _paused: dict[tuple[str, RunId, AttemptId], ExecutionBudgetLedger] = field(
        default_factory=dict, init=False, compare=False, repr=False
    )
    _paused_lock: threading.Lock = field(default_factory=threading.Lock, init=False, compare=False, repr=False)

    def keep_paused_run(
        self,
        ledger: ExecutionBudgetLedger,
        *,
        tenant_id: str,
        run_id: RunId,
        attempt_id: AttemptId,
    ) -> None:
        with self._paused_lock:
            self._paused[(tenant_id, run_id, attempt_id)] = ledger
            while len(self._paused) > _MAX_PAUSED_ACCOUNTS:
                del self._paused[next(iter(self._paused))]

    def forget_run(self, *, tenant_id: str, run_id: RunId, attempt_id: AttemptId) -> None:
        with self._paused_lock:
            self._paused.pop((tenant_id, run_id, attempt_id), None)

    def create_ledger(
        self,
        run_budget: RunBudget | None = None,
        *,
        tenant_id: str | None = None,
        run_id: RunId | None = None,
        attempt_id: AttemptId | None = None,
    ) -> ExecutionBudgetLedger:
        if tenant_id is not None and run_id is not None and attempt_id is not None:
            with self._paused_lock:
                kept = self._paused.get((tenant_id, run_id, attempt_id))
            if kept is not None:
                return kept
        resolved = run_budget if run_budget is not None else self.default_run_budget
        prices = composition_price_source(
            self.prices,
            limited=self.cost_limit_micros is not None
            or (resolved is not None and resolved.max_cost_micros is not None),
        )
        return create_execution_budget_ledger(resolved, cost_limit_micros=self.cost_limit_micros, prices=prices)


def composition_price_source(prices: PriceSource | None, *, limited: bool) -> PriceSource | None:
    """The given source, else the configured price table when a cost limit is set, else none."""
    if prices is not None or not limited:
        return prices
    return load_configured_price_source()


def create_execution_budget_ledger_factory(
    run_budget: RunBudget | None = None,
    *,
    cost_limit_micros: int | None = None,
    prices: PriceSource | None = None,
) -> RunBudgetExecutionBudgetLedgerFactory:
    """Build the default per-Run ledger factory for composition."""
    return RunBudgetExecutionBudgetLedgerFactory(
        default_run_budget=run_budget, cost_limit_micros=cost_limit_micros, prices=prices
    )


@dataclass(frozen=True, slots=True)
class FixedExecutionBudgetLedgerFactory:
    """Explicit test/provider factory that always returns the same ledger instance."""

    ledger: ExecutionBudgetLedger

    def create_ledger(
        self,
        run_budget: RunBudget | None = None,
        *,
        tenant_id: str | None = None,
        run_id: RunId | None = None,
        attempt_id: AttemptId | None = None,
    ) -> ExecutionBudgetLedger:
        del run_budget, tenant_id, run_id, attempt_id
        return self.ledger


def fixed_execution_budget_ledger_factory(
    ledger: ExecutionBudgetLedger,
) -> FixedExecutionBudgetLedgerFactory:
    """Wrap a pre-built ledger for narrowly scoped test injection."""
    return FixedExecutionBudgetLedgerFactory(ledger=ledger)


class InMemoryExecutionBudgetLedger:
    """Thread-safe in-process canonical execution budget ledger.

    Limits hold within one process and survive a restart only through the durable wrapper
    (``persistence``); they are not safe across several processes sharing one run budget.
    A reservation can be released only after all of its child reservations were released.
    Cost is one more dimension of this ledger (``cost_dimension``), in millionths of the price table
    currency; an unknown price is never charged as zero.
    """

    __slots__ = (
        "_closed",
        "_cost",
        "_lock",
        "_prices",
        "_records",
        "_root_limits",
        "_root_permanent_consumed",
        "_root_shared_consumed",
    )

    def __init__(
        self,
        *,
        root_limits: RunBudget,
        cost_limit_micros: int | None = None,
        prices: PriceSource | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._root_limits = root_limits
        self._records: dict[ExecutionId, _ReservationRecord] = {}
        self._root_shared_consumed = BudgetUsageTotals()
        self._root_permanent_consumed = BudgetUsageTotals()
        self._cost = CostAccount(cost_limit_micros if cost_limit_micros is not None else root_limits.max_cost_micros)
        self._prices = prices
        self._closed: set[ExecutionId] = set()

    def grant_child_budget(
        self,
        *,
        execution_id: ExecutionId,
        parent_execution_id: ExecutionId,
        decision: ChildBudgetAllocationDecision,
    ) -> ExecutionBudgetReservationGrant:
        with self._lock:
            if execution_id in self._records:
                raise ExecutionBudgetReservationError(f"budget already granted for execution {execution_id!r}")
            parent_lineage = self._lineage_unlocked(parent_execution_id)
            if self._is_closed_unlocked(parent_lineage):
                raise ExecutionBudgetReservationError(
                    f"budget grant refused: execution {parent_execution_id!r} is closed (cancelled or expired)"
                )
            cost = decision.cost_reservation_micros
            if (
                cost is None
                and decision.mode is ExecutionBudgetAllocationMode.RESERVED
                and decision.reservation_request is not None
            ):
                cost = decision.reservation_request.max_cost_micros
            if decision.mode is ExecutionBudgetAllocationMode.SHARED:
                if cost is not None:
                    raise ExecutionBudgetReservationError("a shared allocation reserves no cost")
                record = _ReservationRecord(
                    execution_id=execution_id,
                    parent_execution_id=parent_execution_id,
                    mode=ExecutionBudgetAllocationMode.SHARED,
                    allowance=BudgetUsageTotals(),
                    reserved_scope=BudgetReservationScope(),
                    consumed=BudgetUsageTotals(),
                    child_reserved=BudgetUsageTotals(),
                )
                self._records[execution_id] = record
                return ExecutionBudgetReservationGrant(
                    execution_id=execution_id,
                    parent_execution_id=parent_execution_id,
                    mode=ExecutionBudgetAllocationMode.SHARED,
                    reservation_allowance=None,
                )

            if decision.reservation_request is None and cost is None:
                raise ExecutionBudgetReservationError("reserved allocation requires reservation_request")
            parsed = parse_reservation_request(decision.reservation_request or RunBudget())
            if parsed.scope.is_empty and cost is None:
                raise ExecutionBudgetReservationError("reserved allocation requires at least one explicit dimension")
            requested = parsed.allowance
            reserved_scope = parsed.scope
            self._validate_positive_request(requested)
            self._validate_reservation_fits_backing_unlocked(
                requested,
                reserved_scope,
                parent_execution_id,
            )
            if cost is not None:
                self._cost.reserve(execution_id, parent_lineage, cost)
            self._apply_child_reservation_to_parent(
                parent_execution_id,
                requested,
                reserved_scope,
            )
            record = _ReservationRecord(
                execution_id=execution_id,
                parent_execution_id=parent_execution_id,
                mode=ExecutionBudgetAllocationMode.RESERVED,
                allowance=requested,
                reserved_scope=reserved_scope,
                consumed=BudgetUsageTotals(),
                child_reserved=BudgetUsageTotals(),
            )
            self._records[execution_id] = record
            return ExecutionBudgetReservationGrant(
                execution_id=execution_id,
                parent_execution_id=parent_execution_id,
                mode=ExecutionBudgetAllocationMode.RESERVED,
                reservation_allowance=reservation_remaining_to_run_budget(
                    requested,
                    reserved_scope,
                    # The new hold was validated against the parent's remainder under this lock.
                    cost_remaining_micros=(
                        cost
                        if cost is not None
                        else self._cost_reservation_remaining_unlocked((execution_id, *parent_lineage))
                    ),
                ),
            )

    def ensure_shared_participant(
        self,
        execution_id: ExecutionId,
        *,
        parent_execution_id: ExecutionId,
    ) -> None:
        with self._lock:
            if execution_id in self._records:
                return
            record = _ReservationRecord(
                execution_id=execution_id,
                parent_execution_id=parent_execution_id,
                mode=ExecutionBudgetAllocationMode.SHARED,
                allowance=BudgetUsageTotals(),
                reserved_scope=BudgetReservationScope(),
                consumed=BudgetUsageTotals(),
                child_reserved=BudgetUsageTotals(),
            )
            self._records[execution_id] = record

    def release_child_budget(self, execution_id: ExecutionId) -> None:
        with self._lock:
            record = self._records.get(execution_id)
            if record is None:
                raise ExecutionBudgetReservationError(f"unknown execution budget reservation {execution_id!r}")
            if record.released:
                raise ExecutionBudgetReservationError(
                    f"budget reservation already released for execution {execution_id!r}"
                )
            if any(
                other.parent_execution_id == execution_id and not other.released and other_id != execution_id
                for other_id, other in self._records.items()
            ):
                raise ExecutionBudgetReservationError(
                    f"execution {execution_id!r} still has unreleased child budget reservations"
                )
            self._cost.assert_releasable(execution_id)
            self._cost.release(execution_id)
            if record.mode is ExecutionBudgetAllocationMode.RESERVED:
                self._release_child_reservation_from_parent(
                    record.parent_execution_id,
                    record.allowance,
                    record.reserved_scope,
                )
                self._commit_consumed_to_backing_unlocked(record)
            record.released = True

    def consume_budget(
        self,
        execution_id: ExecutionId,
        amounts: BudgetUsageTotals,
    ) -> None:
        with self._lock:
            record = self._require_active_record_unlocked(execution_id)
            self._validate_positive_request(amounts)
            if _starts_work(amounts) and self._is_closed_unlocked(self._lineage_unlocked(execution_id)):
                raise ExecutionBudgetError(f"execution {execution_id!r} is closed: no new work is admitted")
            own_reserved, ancestor_debits, root_shared = self._partition_consumption_unlocked(
                record,
                amounts,
            )
            if not self._partitioned_consumption_fits_unlocked(
                record,
                own_reserved,
                ancestor_debits,
                root_shared,
            ):
                raise ExecutionBudgetExhaustedError(
                    f"consumption exceeds effective grant for execution {execution_id!r}"
                )
            if record.mode is ExecutionBudgetAllocationMode.RESERVED:
                record.consumed = record.consumed.add(own_reserved)
            else:
                record.consumed = record.consumed.add(amounts)
            for ancestor_id, ancestor_amounts in ancestor_debits.items():
                ancestor_record = self._require_active_record_unlocked(ancestor_id)
                ancestor_record.consumed = ancestor_record.consumed.add(ancestor_amounts)
            if not self._is_zero_usage(root_shared):
                self._root_shared_consumed = self._root_shared_consumed.add(root_shared)

    def snapshot_root_available(self) -> RunBudget:
        with self._lock:
            return self._available_at_root_pool_unlocked()

    def close_execution(self, execution_id: ExecutionId) -> None:
        """Refuse new grants and new work here and below; settlement and release stay possible.

        ``ROOT_BUDGET_POOL_PARENT`` closes the whole Run.
        """
        with self._lock:
            self._closed.add(execution_id)

    def cost_tracked(self) -> bool:
        with self._lock:
            state = self._cost.export_state()
            return self._prices is not None or state.limit_micros is not None or bool(state.holds)

    def cost_admission_error(self, execution_id: ExecutionId) -> str | None:
        with self._lock:
            return self._cost.admission_error(self._lineage_unlocked(execution_id))

    def cost_available_micros(self, execution_id: ExecutionId) -> int | None:
        with self._lock:
            return self._cost.available(self._lineage_unlocked(execution_id))

    def cost_consumed_micros(self) -> int | None:
        """Total spend of the Run; None when any charge of it had an unknown price."""
        with self._lock:
            return self._cost.known_consumed_micros()

    def book_call_cost(self, execution_id: ExecutionId, quote: Callable[[int], int]) -> CostBooking | None:
        with self._lock:
            return self._cost.book(self._lineage_unlocked(execution_id), quote)

    def draw_call_cost(self, booking: CostBooking, micros: int) -> None:
        with self._lock:
            self._cost.draw(booking, micros)

    def settle_call_cost(self, booking: CostBooking, top_up_micros: int) -> None:
        with self._lock:
            self._cost.settle(booking, top_up_micros)

    def holds_call_cost(self, booking: CostBooking) -> bool:
        with self._lock:
            return self._cost.holds_booking(booking)

    def rebook_call_cost(self, booking: CostBooking) -> None:
        with self._lock:
            self._cost.rebook(booking)

    def cost_in_flight_micros(self) -> int:
        """Worst case still booked for the calls admitted and not settled."""
        with self._lock:
            return self._cost.in_flight_micros()

    def price_call(self, *, provider: str, model_id: str, input_tokens: int, output_tokens: int) -> int | None:
        return price_call_micros(
            self._prices,
            provider=provider,
            model_id=model_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    def charge_cost(self, execution_id: ExecutionId, micros: int | None) -> str | None:
        with self._lock:
            self._require_active_record_unlocked(execution_id)
            return self._cost.record(self._lineage_unlocked(execution_id), micros)

    def _lineage_unlocked(self, execution_id: ExecutionId) -> tuple[ExecutionId, ...]:
        """``execution_id`` and its recorded ancestors, nearest first."""
        lineage: list[ExecutionId] = []
        current = execution_id
        while current not in lineage:
            lineage.append(current)
            record = self._records.get(current)
            if record is None:
                break
            current = record.parent_execution_id
        return tuple(lineage)

    def _is_closed_unlocked(self, lineage: tuple[ExecutionId, ...]) -> bool:
        return ROOT_BUDGET_POOL_PARENT in self._closed or any(item in self._closed for item in lineage)

    def read_execution_consumed(self, execution_id: ExecutionId) -> BudgetUsageTotals | None:
        """Read-only: totals charged under ``execution_id`` (None when not attributable).

        A shared participant stores its full consumption on its own record. A reserved record
        keeps only its reserved dimensions (the rest is debited to ancestors or the root pool),
        so it is not attributable. An unregistered execution has consumed nothing.
        """
        with self._lock:
            record = self._records.get(execution_id)
            if record is None:
                return BudgetUsageTotals()
            if record.mode is ExecutionBudgetAllocationMode.RESERVED:
                return None
            return record.consumed

    def snapshot_reservation_remaining(self, execution_id: ExecutionId) -> RunBudget:
        with self._lock:
            record = self._require_active_record_unlocked(execution_id)
            return reservation_remaining_to_run_budget(
                self._effective_remaining_for_record_unlocked(record),
                record.reserved_scope,
                cost_remaining_micros=self._cost_reservation_remaining_unlocked(
                    self._lineage_unlocked(execution_id),
                ),
            )

    def _cost_reservation_remaining_unlocked(self, lineage: tuple[ExecutionId, ...]) -> int | None:
        """What is left of the execution's own cost reservation; None when nothing limits its cost.

        0 without an own reservation, when exhausted or overrun, or with an unknown charge.
        """
        if not self._cost.limited(lineage):
            return None
        state = self._cost.export_state()
        available = self._cost.available(lineage)
        if available is None or state.unknown_charges or all(hold.execution_id != lineage[0] for hold in state.holds):
            return 0
        return max(available, 0)

    def export_snapshot(self, attempt_id: AttemptId) -> RunBudgetLedgerSnapshot:
        with self._lock:
            records = tuple(
                PersistedBudgetRecord(
                    execution_id=record.execution_id,
                    parent_execution_id=record.parent_execution_id,
                    mode=record.mode,
                    allowance=record.allowance,
                    reserved_scope=record.reserved_scope,
                    consumed=record.consumed,
                    child_reserved=record.child_reserved,
                    released=record.released,
                )
                for record in self._records.values()
            )
            return RunBudgetLedgerSnapshot(
                schema_version=1,
                attempt_id=attempt_id,
                root_limits=self._root_limits,
                root_shared_consumed=self._root_shared_consumed,
                root_permanent_consumed=self._root_permanent_consumed,
                records=records,
                cost=replace(self._cost.export_state(), price_basis=price_basis(self._prices)),
                closed=tuple(sorted(self._closed)),
            )

    def restore_snapshot(self, snapshot: RunBudgetLedgerSnapshot) -> None:
        with self._lock:
            self._root_limits = snapshot.root_limits
            self._root_shared_consumed = snapshot.root_shared_consumed
            self._root_permanent_consumed = snapshot.root_permanent_consumed
            self._records = {
                record.execution_id: _ReservationRecord(
                    execution_id=record.execution_id,
                    parent_execution_id=record.parent_execution_id,
                    mode=record.mode,
                    allowance=record.allowance,
                    reserved_scope=record.reserved_scope,
                    consumed=record.consumed,
                    child_reserved=record.child_reserved,
                    released=record.released,
                )
                for record in snapshot.records
            }
            self._rebuild_child_holds_unlocked()
            self._cost.restore_state(snapshot.cost)
            self._closed = set(snapshot.closed)

    def settle_unreleased_reservations(self) -> None:
        """Commit consumed amounts and release unreleased reservation holds."""
        with self._lock:
            self._settle_unreleased_reservations_unlocked()

    def prepare_for_attempt_redelivery(self) -> None:
        """Finalize prior-attempt reservation state before a new Attempt starts."""
        with self._lock:
            self._settle_unreleased_reservations_unlocked()
            self._closed.clear()

    def _settle_unreleased_reservations_unlocked(self) -> None:
        self._cost.settle_all()
        # Children are created after their parents: settle them first so that their hold and
        # consumption are returned to ancestors that are still active.
        for execution_id in reversed(list(self._records.keys())):
            record = self._records[execution_id]
            if record.released:
                continue
            if record.mode is ExecutionBudgetAllocationMode.RESERVED:
                self._release_child_reservation_from_parent(
                    record.parent_execution_id,
                    record.allowance,
                    record.reserved_scope,
                )
                self._commit_consumed_to_backing_unlocked(record)
            record.released = True
        self._records.clear()

    def _require_active_record_unlocked(self, execution_id: ExecutionId) -> _ReservationRecord:
        record = self._records.get(execution_id)
        if record is None or record.released:
            raise ExecutionBudgetReservationError(f"unknown execution budget reservation {execution_id!r}")
        return record

    def _root_consumed_unlocked(self) -> BudgetUsageTotals:
        return self._root_shared_consumed.add(self._root_permanent_consumed)

    def _available_at_root_pool_unlocked(self) -> RunBudget:
        root_consumed = self._root_consumed_unlocked()
        reserved = self._top_level_reserved_totals_unlocked()
        return RunBudget(
            max_input_tokens=self._available_dimension(
                self._root_limits.max_input_tokens,
                root_consumed.input_tokens,
                reserved.input_tokens,
            ),
            max_output_tokens=self._available_dimension(
                self._root_limits.max_output_tokens,
                root_consumed.output_tokens,
                reserved.output_tokens,
            ),
            max_total_tokens=self._available_dimension(
                self._root_limits.max_total_tokens,
                root_consumed.total_tokens,
                reserved.total_tokens,
            ),
            max_llm_calls=self._available_dimension(
                self._root_limits.max_llm_calls,
                root_consumed.llm_calls,
                reserved.llm_calls,
            ),
            max_tool_calls=self._available_dimension(
                self._root_limits.max_tool_calls,
                root_consumed.tool_calls,
                reserved.tool_calls,
            ),
            max_rag_invocations=self._available_dimension(
                self._root_limits.max_rag_invocations,
                root_consumed.rag_invocations,
                reserved.rag_invocations,
            ),
            max_websearch_invocations=self._available_dimension(
                self._root_limits.max_websearch_invocations,
                root_consumed.websearch_invocations,
                reserved.websearch_invocations,
            ),
            max_wall_time_seconds=self._available_dimension_float(
                self._root_limits.max_wall_time_seconds,
                root_consumed.wall_time_seconds,
                reserved.wall_time_seconds,
            ),
            max_planner_iterations=self._available_dimension(
                self._root_limits.max_planner_iterations,
                root_consumed.planner_iterations,
                reserved.planner_iterations,
            ),
            max_replans=self._available_dimension(
                self._root_limits.max_replans,
                root_consumed.replans,
                reserved.replans,
            ),
        )

    def _top_level_reserved_totals_unlocked(self) -> BudgetUsageTotals:
        totals = BudgetUsageTotals()
        for record in self._records.values():
            if record.released:
                continue
            if record.mode is not ExecutionBudgetAllocationMode.RESERVED:
                continue
            # The full allowance stays held until release: what the reservation (or its children)
            # has already spent is still part of the hold, never a free unit at the root.
            _, root_part = self._split_by_holder_unlocked(
                record.parent_execution_id,
                record.reserved_scope.select(record.allowance),
            )
            totals = totals.add(root_part)
        return totals

    def _effective_remaining_for_record_unlocked(
        self,
        record: _ReservationRecord,
    ) -> BudgetUsageTotals:
        if record.mode is ExecutionBudgetAllocationMode.RESERVED:
            return record.allowance.subtract(record.consumed).subtract(record.child_reserved)
        return self._shared_pool_available_unlocked(record)

    def _shared_pool_available_unlocked(
        self,
        record: _ReservationRecord,
    ) -> BudgetUsageTotals:
        return self._available_through_ancestors_unlocked(record.parent_execution_id)

    def _available_for_new_reservation_unlocked(
        self,
        parent_execution_id: ExecutionId,
        scope: BudgetReservationScope,
    ) -> BudgetUsageTotals:
        return scope.select(self._available_through_ancestors_unlocked(parent_execution_id))

    def _available_through_ancestors_unlocked(
        self,
        parent_execution_id: ExecutionId,
    ) -> BudgetUsageTotals:
        """Root availability with each reserved ancestor's remaining over its own dimensions.

        The nearest ancestor reserving a dimension decides it; the farther ones are applied first.
        """
        available = run_budget_to_usage_totals(self._available_at_root_pool_unlocked())
        for ancestor in reversed(self._reserved_ancestors_unlocked(parent_execution_id)):
            available = self._overlay_scoped_dimensions(
                available,
                ancestor.allowance.subtract(ancestor.consumed).subtract(ancestor.child_reserved),
                ancestor.reserved_scope,
            )
        return available

    def _reserved_ancestors_unlocked(
        self,
        parent_execution_id: ExecutionId,
    ) -> list[_ReservationRecord]:
        """Active RESERVED records from ``parent_execution_id`` upward, nearest first."""
        ancestors: list[_ReservationRecord] = []
        seen: set[ExecutionId] = set()
        current = parent_execution_id
        while current not in seen:
            seen.add(current)
            record = self._records.get(current)
            if record is None:
                break
            if not record.released and record.mode is ExecutionBudgetAllocationMode.RESERVED:
                ancestors.append(record)
            current = record.parent_execution_id
        return ancestors

    def _split_by_holder_unlocked(
        self,
        parent_execution_id: ExecutionId,
        amounts: BudgetUsageTotals,
    ) -> tuple[list[tuple[_ReservationRecord, BudgetUsageTotals]], BudgetUsageTotals]:
        """Split ``amounts`` by the record that holds each dimension; the rest belongs to the root."""
        parts: list[tuple[_ReservationRecord, BudgetUsageTotals]] = []
        pending = amounts
        for ancestor in self._reserved_ancestors_unlocked(parent_execution_id):
            scoped = ancestor.reserved_scope.select(pending)
            if not self._is_zero_usage(scoped):
                parts.append((ancestor, scoped))
            pending = ancestor.reserved_scope.complement_select(pending)
        return parts, pending

    def _rebuild_child_holds_unlocked(self) -> None:
        """Derive every ``child_reserved`` from the unreleased reservations (never trust a stored one)."""
        for record in self._records.values():
            record.child_reserved = BudgetUsageTotals()
        for record in self._records.values():
            if record.released or record.mode is not ExecutionBudgetAllocationMode.RESERVED:
                continue
            self._apply_child_reservation_to_parent(
                record.parent_execution_id,
                record.allowance,
                record.reserved_scope,
            )

    def _validate_reservation_fits_backing_unlocked(
        self,
        requested: BudgetUsageTotals,
        scope: BudgetReservationScope,
        parent_execution_id: ExecutionId,
    ) -> None:
        available = self._available_for_new_reservation_unlocked(parent_execution_id, scope)
        scoped_requested = scope.select(requested)
        if not self._usage_fits(scoped_requested, available):
            raise ExecutionBudgetReservationError("reservation exceeds available budget at backing level")

    def _apply_child_reservation_to_parent(
        self,
        parent_execution_id: ExecutionId,
        requested: BudgetUsageTotals,
        scope: BudgetReservationScope,
    ) -> None:
        """Book the hold on the record that reserves each dimension (never on a shared parent)."""
        parts, _ = self._split_by_holder_unlocked(parent_execution_id, scope.select(requested))
        for holder, part in parts:
            holder.child_reserved = holder.child_reserved.add(part)

    def _commit_consumed_to_backing_unlocked(self, record: _ReservationRecord) -> None:
        parts, root_part = self._split_by_holder_unlocked(record.parent_execution_id, record.consumed)
        for holder, part in parts:
            holder.consumed = holder.consumed.add(part)
        if not self._is_zero_usage(root_part):
            self._root_permanent_consumed = self._root_permanent_consumed.add(root_part)

    def _release_child_reservation_from_parent(
        self,
        parent_execution_id: ExecutionId,
        released_allowance: BudgetUsageTotals,
        scope: BudgetReservationScope,
    ) -> None:
        parts, _ = self._split_by_holder_unlocked(parent_execution_id, scope.select(released_allowance))
        for holder, part in parts:
            holder.child_reserved = self._floor_at_zero(holder.child_reserved.subtract(part))

    @staticmethod
    def _floor_at_zero(amounts: BudgetUsageTotals) -> BudgetUsageTotals:
        return BudgetUsageTotals(
            input_tokens=max(0, amounts.input_tokens),
            output_tokens=max(0, amounts.output_tokens),
            total_tokens=max(0, amounts.total_tokens),
            llm_calls=max(0, amounts.llm_calls),
            tool_calls=max(0, amounts.tool_calls),
            rag_invocations=max(0, amounts.rag_invocations),
            websearch_invocations=max(0, amounts.websearch_invocations),
            wall_time_seconds=max(0.0, amounts.wall_time_seconds),
            planner_iterations=max(0, amounts.planner_iterations),
            replans=max(0, amounts.replans),
        )

    def _partition_consumption_unlocked(
        self,
        record: _ReservationRecord,
        amounts: BudgetUsageTotals,
    ) -> tuple[BudgetUsageTotals, dict[ExecutionId, BudgetUsageTotals], BudgetUsageTotals]:
        own_reserved = BudgetUsageTotals()
        if record.mode is ExecutionBudgetAllocationMode.RESERVED:
            own_reserved = record.reserved_scope.select(amounts)
            pending = record.reserved_scope.complement_select(amounts)
        else:
            pending = amounts

        ancestor_debits: dict[ExecutionId, BudgetUsageTotals] = {}
        root_shared = BudgetUsageTotals()
        current_parent = record.parent_execution_id

        while not self._is_zero_usage(pending):
            ancestor_id = self._find_reserved_ancestor_unlocked(current_parent)
            if ancestor_id is None:
                root_shared = root_shared.add(pending)
                break
            ancestor_record = self._records[ancestor_id]
            scoped = ancestor_record.reserved_scope.select(pending)
            pending = ancestor_record.reserved_scope.complement_select(pending)
            if not self._is_zero_usage(scoped):
                existing = ancestor_debits.get(ancestor_id)
                ancestor_debits[ancestor_id] = scoped if existing is None else existing.add(scoped)
            current_parent = ancestor_record.parent_execution_id

        return own_reserved, ancestor_debits, root_shared

    def _partitioned_consumption_fits_unlocked(
        self,
        record: _ReservationRecord,
        own_reserved: BudgetUsageTotals,
        ancestor_debits: dict[ExecutionId, BudgetUsageTotals],
        root_shared: BudgetUsageTotals,
    ) -> bool:
        if record.mode is ExecutionBudgetAllocationMode.RESERVED:
            remaining = self._effective_remaining_for_record_unlocked(record)
            if not self._usage_fits(own_reserved, remaining):
                return False
        for ancestor_id, ancestor_amounts in ancestor_debits.items():
            ancestor_record = self._require_active_record_unlocked(ancestor_id)
            remaining = self._effective_remaining_for_record_unlocked(ancestor_record)
            scoped_amounts = ancestor_record.reserved_scope.select(ancestor_amounts)
            if not self._usage_fits(scoped_amounts, remaining):
                return False
        if not self._is_zero_usage(root_shared):
            root_available = run_budget_to_usage_totals(self._available_at_root_pool_unlocked())
            if not self._usage_fits(root_shared, root_available):
                return False
        return True

    def _find_reserved_ancestor_unlocked(
        self,
        parent_execution_id: ExecutionId,
    ) -> ExecutionId | None:
        current_parent = parent_execution_id
        while True:
            parent_record = self._records.get(current_parent)
            if parent_record is None or parent_record.released:
                return None
            if parent_record.mode is ExecutionBudgetAllocationMode.RESERVED:
                return current_parent
            current_parent = parent_record.parent_execution_id

    @staticmethod
    def _overlay_scoped_dimensions(
        base: BudgetUsageTotals,
        overlay: BudgetUsageTotals,
        scope: BudgetReservationScope,
    ) -> BudgetUsageTotals:
        return BudgetUsageTotals(
            input_tokens=overlay.input_tokens if scope.input_tokens else base.input_tokens,
            output_tokens=overlay.output_tokens if scope.output_tokens else base.output_tokens,
            total_tokens=overlay.total_tokens if scope.total_tokens else base.total_tokens,
            llm_calls=overlay.llm_calls if scope.llm_calls else base.llm_calls,
            tool_calls=overlay.tool_calls if scope.tool_calls else base.tool_calls,
            rag_invocations=overlay.rag_invocations if scope.rag_invocations else base.rag_invocations,
            websearch_invocations=overlay.websearch_invocations
            if scope.websearch_invocations
            else base.websearch_invocations,
            wall_time_seconds=overlay.wall_time_seconds if scope.wall_time_seconds else base.wall_time_seconds,
            planner_iterations=overlay.planner_iterations if scope.planner_iterations else base.planner_iterations,
            replans=overlay.replans if scope.replans else base.replans,
        )

    @staticmethod
    def _is_zero_usage(amounts: BudgetUsageTotals) -> bool:
        return (
            amounts.input_tokens == 0
            and amounts.output_tokens == 0
            and amounts.total_tokens == 0
            and amounts.llm_calls == 0
            and amounts.tool_calls == 0
            and amounts.rag_invocations == 0
            and amounts.websearch_invocations == 0
            and amounts.wall_time_seconds == 0.0
            and amounts.planner_iterations == 0
            and amounts.replans == 0
        )

    @staticmethod
    def _validate_positive_request(amounts: BudgetUsageTotals) -> None:
        if (
            amounts.input_tokens < 0
            or amounts.output_tokens < 0
            or amounts.total_tokens < 0
            or amounts.llm_calls < 0
            or amounts.tool_calls < 0
            or amounts.rag_invocations < 0
            or amounts.websearch_invocations < 0
            or amounts.wall_time_seconds < 0
            or amounts.planner_iterations < 0
            or amounts.replans < 0
        ):
            raise ExecutionBudgetError("budget amounts must be non-negative")

    @staticmethod
    def _usage_fits(requested: BudgetUsageTotals, available: BudgetUsageTotals) -> bool:
        return (
            requested.input_tokens <= available.input_tokens
            and requested.output_tokens <= available.output_tokens
            and requested.total_tokens <= available.total_tokens
            and requested.llm_calls <= available.llm_calls
            and requested.tool_calls <= available.tool_calls
            and requested.rag_invocations <= available.rag_invocations
            and requested.websearch_invocations <= available.websearch_invocations
            and requested.wall_time_seconds <= available.wall_time_seconds
            and requested.planner_iterations <= available.planner_iterations
            and requested.replans <= available.replans
        )

    @staticmethod
    def _available_dimension(
        limit: int | None,
        consumed: int,
        reserved: int,
    ) -> int | None:
        if limit is None:
            return None
        return max(0, limit - consumed - reserved)

    @staticmethod
    def _available_dimension_float(
        limit: float | None,
        consumed: float,
        reserved: float,
    ) -> float | None:
        if limit is None:
            return None
        return max(0.0, limit - consumed - reserved)
