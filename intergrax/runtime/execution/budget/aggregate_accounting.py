# © Artur Czarnecki. All rights reserved.

"""Execution-owned aggregate accounting port and price source (AHS-XP-02).

Search-wide consumption (arm executions plus proposal, diagnosis and assessment model calls) is
accounted here, by the execution and cost owner, as append-only canonical records. Totals are
always re-derivable from those records and the price source. A consumer reads and reserves
through this port; it holds no budget of its own (no second budget authority) and widens no
existing budget authority: limits come from the caller's authorized objective and this port only
enforces them.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Protocol


def _known(value: float | None) -> bool:
    return value is not None and math.isfinite(value) and value >= 0


REPORTED_PRICE_REF = "execution-reported"


class AccountingRefusal(str, Enum):  # noqa: UP042
    UNAVAILABLE = "aggregate_accounting_unavailable"
    UNKNOWN = "aggregate_accounting_unknown"
    DEADLINE_EXCEEDED = "aggregate_deadline_exceeded"
    EXECUTIONS_EXHAUSTED = "aggregate_executions_exhausted"
    TOKENS_EXHAUSTED = "aggregate_tokens_exhausted"
    COST_EXHAUSTED = "aggregate_cost_exhausted"


class AggregateAccountingError(ValueError):
    """The requested write contradicts what is already recorded."""


class AggregateAccountingRefused(AggregateAccountingError):
    """The reservation does not fit the authorized limits; nothing was written."""

    def __init__(self, refusal: AccountingRefusal) -> None:
        super().__init__(refusal.value)
        self.refusal = refusal


@dataclass(frozen=True, slots=True)
class AccountingScope:
    tenant_id: str
    workspace_id: str
    scope_ref: str

    def __post_init__(self) -> None:
        if not all(part.strip() for part in (self.tenant_id, self.workspace_id, self.scope_ref)):
            raise AggregateAccountingError("tenant, workspace and scope are required")


@dataclass(frozen=True, slots=True)
class AccountingLimits:
    max_executions: int
    token_allowance: float
    monetary_allowance: float
    deadline_at: datetime

    def __post_init__(self) -> None:
        if type(self.max_executions) is not int or self.max_executions < 0:
            raise ValueError("max_executions must be a non-negative integer")
        if not _known(self.token_allowance) or not _known(self.monetary_allowance):
            raise ValueError("allowances must be finite and non-negative")
        if self.deadline_at.tzinfo is None:
            raise ValueError("deadline_at must be timezone-aware")


@dataclass(frozen=True, slots=True)
class ModelPrice:
    """Price of one model per 1000 tokens, versioned by ``price_ref``."""

    price_ref: str
    input_per_1k: float
    output_per_1k: float

    def __post_init__(self) -> None:
        if not self.price_ref.strip() or not _known(self.input_per_1k) or not _known(self.output_per_1k):
            raise ValueError("price_ref and finite non-negative rates are required")


class PriceSource(Protocol):
    """Owner-provided price lookup; ``None`` means the model has no known price."""

    def price_for(self, model_id: str) -> ModelPrice | None: ...


@dataclass(frozen=True, slots=True)
class StaticPriceSource:
    prices: Mapping[str, ModelPrice] = field(default_factory=dict)

    def price_for(self, model_id: str) -> ModelPrice | None:
        return self.prices.get(model_id)


@dataclass(frozen=True, slots=True)
class ModelUsage:
    model_id: str
    input_tokens: int
    output_tokens: int

    def __post_init__(self) -> None:
        if not self.model_id.strip() or self.input_tokens < 0 or self.output_tokens < 0:
            raise ValueError("model_id and non-negative token counts are required")

    @property
    def tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class ConsumptionKind(str, Enum):  # noqa: UP042
    ARM_EXECUTION = "arm_execution"
    PROPOSAL_CALL = "proposal_call"
    DIAGNOSIS_CALL = "diagnosis_call"
    ASSESSMENT_CALL = "assessment_call"


@dataclass(frozen=True, slots=True)
class ConsumptionRecord:
    """One canonical reconciled consumption; ``monetary`` is None when a model has no price."""

    scope: AccountingScope
    record_id: str
    kind: ConsumptionKind
    usages: tuple[ModelUsage, ...]
    wall_seconds: float
    parallel_work: int
    tokens: float
    monetary: float | None
    price_refs: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AggregateUsage:
    """None is unknown; an unknown total blocks admission."""

    executions: int | None
    tokens: float | None
    monetary: float | None


@dataclass(frozen=True, slots=True)
class AggregateConsumption:
    usage: AggregateUsage
    wall_seconds: float
    peak_parallel_work: int
    model_calls_by_kind: Mapping[ConsumptionKind, int]


def price_usages(usages: tuple[ModelUsage, ...], prices: PriceSource) -> tuple[float | None, tuple[str, ...]]:
    """Cost of the usages, or None when any model has no known price."""
    refs: list[str] = []
    parts: list[float] = []
    for usage in usages:
        price = prices.price_for(usage.model_id)
        if price is None:
            return None, ()
        refs.append(price.price_ref)
        parts.append(usage.input_tokens / 1000.0 * price.input_per_1k)
        parts.append(usage.output_tokens / 1000.0 * price.output_per_1k)
    return math.fsum(parts), tuple(refs)


class AggregateAccountingPort(Protocol):
    def open_scope(self, scope: AccountingScope, limits: AccountingLimits) -> None: ...

    def reserve(
        self, scope: AccountingScope, execution_id: str, *, tokens: float, monetary: float, now: datetime
    ) -> None: ...

    def reconcile(
        self,
        scope: AccountingScope,
        execution_id: str,
        usages: tuple[ModelUsage, ...] | None,
        *,
        wall_seconds: float = 0.0,
        parallel_work: int = 1,
    ) -> ConsumptionRecord | None: ...

    def reconcile_reported(
        self,
        scope: AccountingScope,
        execution_id: str,
        tokens: float | None,
        monetary: float | None,
        *,
        wall_seconds: float = 0.0,
        parallel_work: int = 1,
    ) -> ConsumptionRecord | None: ...

    def record_model_call(
        self,
        scope: AccountingScope,
        call_id: str,
        kind: ConsumptionKind,
        usages: tuple[ModelUsage, ...],
        *,
        wall_seconds: float = 0.0,
    ) -> ConsumptionRecord: ...

    def read_usage(self, scope: AccountingScope) -> AggregateUsage: ...


@dataclass(slots=True)
class _Reservation:
    tokens: float
    monetary: float
    reconciled: bool = False
    unknown: bool = False


class _ScopeBook:
    def __init__(self, limits: AccountingLimits) -> None:
        self.limits = limits
        self.reservations: dict[str, _Reservation] = {}
        self.records: list[ConsumptionRecord] = []


class ExecutionAggregateAccounting:
    """Owner implementation: reservations plus an append-only record log per scope."""

    def __init__(self, prices: PriceSource) -> None:
        self._prices = prices
        self._books: dict[AccountingScope, _ScopeBook] = {}
        self._lock = threading.Lock()

    def open_scope(self, scope: AccountingScope, limits: AccountingLimits) -> None:
        with self._lock:
            book = self._books.get(scope)
            if book is None:
                self._books[scope] = _ScopeBook(limits)
            elif book.limits != limits:
                raise AggregateAccountingError("scope is already bound to different limits")

    def reserve(
        self, scope: AccountingScope, execution_id: str, *, tokens: float, monetary: float, now: datetime
    ) -> None:
        if not execution_id.strip():
            raise AggregateAccountingError("execution_id is required")
        if not _known(tokens) or not _known(monetary):
            raise AggregateAccountingRefused(AccountingRefusal.UNKNOWN)
        with self._lock:
            book = self._books.get(scope)
            if book is None:
                raise AggregateAccountingRefused(AccountingRefusal.UNAVAILABLE)
            if execution_id in book.reservations:
                raise AggregateAccountingError("execution is already accounted")
            used = self._usage(book)
            # An arm whose consumption is not reconciled to a known amount blocks admission.
            if used.tokens is None or used.monetary is None:
                raise AggregateAccountingRefused(AccountingRefusal.UNKNOWN)
            limits = book.limits
            if now >= limits.deadline_at:
                raise AggregateAccountingRefused(AccountingRefusal.DEADLINE_EXCEEDED)
            if (used.executions or 0) >= limits.max_executions:
                raise AggregateAccountingRefused(AccountingRefusal.EXECUTIONS_EXHAUSTED)
            if used.tokens >= limits.token_allowance or used.tokens + tokens > limits.token_allowance:
                raise AggregateAccountingRefused(AccountingRefusal.TOKENS_EXHAUSTED)
            if used.monetary >= limits.monetary_allowance or used.monetary + monetary > limits.monetary_allowance:
                raise AggregateAccountingRefused(AccountingRefusal.COST_EXHAUSTED)
            book.reservations[execution_id] = _Reservation(float(tokens), float(monetary))

    def reconcile(
        self,
        scope: AccountingScope,
        execution_id: str,
        usages: tuple[ModelUsage, ...] | None,
        *,
        wall_seconds: float = 0.0,
        parallel_work: int = 1,
    ) -> ConsumptionRecord | None:
        """Turn the reservation into a canonical record; ``None`` usages stay unknown and block."""
        if not _known(wall_seconds) or parallel_work < 0:
            raise AggregateAccountingError("wall time and parallel work must be non-negative")
        with self._lock:
            book = self._books.get(scope)
            reservation = None if book is None else book.reservations.get(execution_id)
            if book is None or reservation is None:
                raise AggregateAccountingError("execution was not reserved in this scope")
            if reservation.reconciled:
                raise AggregateAccountingError("execution is already reconciled")
            if usages is None:
                reservation.unknown = True
                return None
            monetary, refs = price_usages(usages, self._prices)
            if monetary is None:
                reservation.unknown = True
                return None
            record = ConsumptionRecord(
                scope=scope,
                record_id=execution_id,
                kind=ConsumptionKind.ARM_EXECUTION,
                usages=usages,
                wall_seconds=wall_seconds,
                parallel_work=parallel_work,
                tokens=sum(u.tokens for u in usages),
                monetary=monetary,
                price_refs=refs,
            )
            reservation.reconciled = True
            reservation.unknown = False
            book.records.append(record)
            return record

    def reconcile_reported(
        self,
        scope: AccountingScope,
        execution_id: str,
        tokens: float | None,
        monetary: float | None,
        *,
        wall_seconds: float = 0.0,
        parallel_work: int = 1,
    ) -> ConsumptionRecord | None:
        """Reconcile an arm from the totals the canonical execution reported (no per-model usages).

        An unknown total leaves the arm unreconciled, which blocks further admission.
        """
        if not _known(wall_seconds) or parallel_work < 0:
            raise AggregateAccountingError("wall time and parallel work must be non-negative")
        with self._lock:
            book = self._books.get(scope)
            reservation = None if book is None else book.reservations.get(execution_id)
            if book is None or reservation is None:
                raise AggregateAccountingError("execution was not reserved in this scope")
            if reservation.reconciled:
                raise AggregateAccountingError("execution is already reconciled")
            if not _known(tokens) or not _known(monetary):
                reservation.unknown = True
                return None
            record = ConsumptionRecord(
                scope=scope,
                record_id=execution_id,
                kind=ConsumptionKind.ARM_EXECUTION,
                usages=(),
                wall_seconds=wall_seconds,
                parallel_work=parallel_work,
                tokens=tokens,
                monetary=monetary,
                price_refs=(REPORTED_PRICE_REF,),
            )
            reservation.reconciled = True
            reservation.unknown = False
            book.records.append(record)
            return record

    def record_model_call(
        self,
        scope: AccountingScope,
        call_id: str,
        kind: ConsumptionKind,
        usages: tuple[ModelUsage, ...],
        *,
        wall_seconds: float = 0.0,
    ) -> ConsumptionRecord:
        """A proposal, diagnosis or assessment call enters the aggregate as recorded."""
        if kind is ConsumptionKind.ARM_EXECUTION or not call_id.strip() or not _known(wall_seconds):
            raise AggregateAccountingError("a model call needs an id and a non-arm kind")
        with self._lock:
            book = self._books.get(scope)
            if book is None:
                raise AggregateAccountingRefused(AccountingRefusal.UNAVAILABLE)
            if any(r.record_id == call_id for r in book.records) or call_id in book.reservations:
                raise AggregateAccountingError("call is already accounted")
            monetary, refs = price_usages(usages, self._prices)
            record = ConsumptionRecord(
                scope=scope,
                record_id=call_id,
                kind=kind,
                usages=usages,
                wall_seconds=wall_seconds,
                parallel_work=1,
                tokens=sum(u.tokens for u in usages),
                monetary=monetary,
                price_refs=refs,
            )
            book.records.append(record)
            return record

    def read_usage(self, scope: AccountingScope) -> AggregateUsage:
        """A scope that was never opened is unknown, not empty."""
        with self._lock:
            book = self._books.get(scope)
            return AggregateUsage(None, None, None) if book is None else self._usage(book)

    def records(self, scope: AccountingScope) -> tuple[ConsumptionRecord, ...]:
        with self._lock:
            book = self._books.get(scope)
            return () if book is None else tuple(book.records)

    def aggregate(self, scope: AccountingScope) -> AggregateConsumption:
        with self._lock:
            book = self._books.get(scope)
            if book is None:
                return AggregateConsumption(AggregateUsage(None, None, None), 0.0, 0, {})
            kinds: dict[ConsumptionKind, int] = {}
            for record in book.records:
                kinds[record.kind] = kinds.get(record.kind, 0) + 1
            return AggregateConsumption(
                usage=self._usage(book),
                wall_seconds=math.fsum(r.wall_seconds for r in book.records),
                peak_parallel_work=max((r.parallel_work for r in book.records), default=0),
                model_calls_by_kind=kinds,
            )

    def rederive(self, scope: AccountingScope) -> AggregateUsage:
        """Totals recomputed from the canonical records and the price source alone."""
        return rederive_usage(self.records(scope), self._prices)

    @staticmethod
    def _usage(book: _ScopeBook) -> AggregateUsage:
        tokens: list[float] = []
        money: list[float] = []
        unknown = False
        for record in book.records:
            tokens.append(float(record.tokens))
            if record.monetary is None:
                unknown = True
            else:
                money.append(record.monetary)
        for reservation in book.reservations.values():
            if reservation.reconciled:
                continue
            if reservation.unknown:
                unknown = True
            else:
                tokens.append(reservation.tokens)
                money.append(reservation.monetary)
        return AggregateUsage(
            executions=len(book.reservations),
            tokens=None if unknown else math.fsum(tokens),
            monetary=None if unknown else math.fsum(money),
        )


def rederive_usage(records: tuple[ConsumptionRecord, ...], prices: PriceSource) -> AggregateUsage:
    """Recompute tokens and cost from records; any model without a price makes cost unknown."""
    tokens = 0.0
    parts: list[float] = []
    unknown = False
    for record in records:
        if not record.usages and record.price_refs == (REPORTED_PRICE_REF,):
            # An execution-reported record carries the owner's own reported totals.
            tokens += record.tokens
            if record.monetary is None:
                unknown = True
            else:
                parts.append(record.monetary)
            continue
        tokens += sum(u.tokens for u in record.usages)
        monetary, _ = price_usages(record.usages, prices)
        if monetary is None:
            unknown = True
        else:
            parts.append(monetary)
    executions = sum(1 for r in records if r.kind is ConsumptionKind.ARM_EXECUTION)
    return AggregateUsage(executions, tokens, None if unknown else math.fsum(parts))
