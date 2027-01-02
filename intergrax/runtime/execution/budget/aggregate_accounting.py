# © Artur Czarnecki. All rights reserved.

"""Execution-owned aggregate accounting port and price source (AHS-XP-02).

Search-wide consumption (arm executions plus proposal, diagnosis and assessment model calls) is
accounted here, by the execution and cost owner, as append-only canonical records. Totals are
always re-derivable from the canonical execution records (the per-model usage the executions
produced) and the price source; ``verify`` compares that re-derivation with the aggregate and a
mismatch is a failure. A consumer reads and reserves
through this port; it holds no budget of its own (no second budget authority) and widens no
existing budget authority: limits come from the caller's authorized objective and this port only
enforces them.

Arms and model calls are reserved before dispatch in the same locked admission step and settled into
their consumption record. A model call takes no execution or candidate slot. A model reservation
found unsettled when the log is replayed reads as unknown and blocks admission.

Guarantee: admission is atomic within one owner instance. An instance replays the event log once,
when it is built, so it does not see what another instance or process appends afterwards: there is
no cross-process admission guarantee. A durable store keeps every appended reservation, and the
next instance charges it.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import Enum
from typing import Protocol


def _known(value: float | None) -> bool:
    return value is not None and math.isfinite(value) and value >= 0


def _token_count(value: object) -> int | None:
    """The token count as an int, or None when it is not a finite, non-negative whole number."""
    if isinstance(value, bool):
        return None
    if isinstance(value, float):
        if not math.isfinite(value) or value != int(value):
            return None
        value = int(value)
    if isinstance(value, int) and value >= 0:
        return value
    return None


REPORTED_PRICE_REF = "execution-reported"


class AccountingRefusal(str, Enum):  # noqa: UP042
    UNAVAILABLE = "aggregate_accounting_unavailable"
    UNKNOWN = "aggregate_accounting_unknown"
    DEADLINE_EXCEEDED = "aggregate_deadline_exceeded"
    EXECUTIONS_EXHAUSTED = "aggregate_executions_exhausted"
    TOKENS_EXHAUSTED = "aggregate_tokens_exhausted"
    COST_EXHAUSTED = "aggregate_cost_exhausted"
    CANDIDATES_EXHAUSTED = "aggregate_candidates_exhausted"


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

    def price_for(self, model_id: str, provider: str = "") -> ModelPrice | None: ...


@dataclass(frozen=True, slots=True)
class StaticPriceSource:
    prices: Mapping[str, ModelPrice] = field(default_factory=dict)

    def price_for(self, model_id: str, provider: str = "") -> ModelPrice | None:
        return self.prices.get(model_id)


@dataclass(frozen=True, slots=True)
class ModelUsage:
    model_id: str
    input_tokens: int
    output_tokens: int
    # The provider route the tokens were consumed on; "" when the usage log did not attribute one.
    provider: str = ""

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Refuse an unusable usage; integral finite floats are normalised to int, nothing is truncated."""
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise AggregateAccountingError("model_id and non-negative integral token counts are required")
        input_tokens = _token_count(self.input_tokens)
        output_tokens = _token_count(self.output_tokens)
        if input_tokens is None or output_tokens is None:
            raise AggregateAccountingError("model_id and non-negative integral token counts are required")
        if input_tokens is not self.input_tokens:
            object.__setattr__(self, "input_tokens", input_tokens)
        if output_tokens is not self.output_tokens:
            object.__setattr__(self, "output_tokens", output_tokens)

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
    # None: the measurement was not taken (unknown, never zero).
    wall_seconds: float | None
    parallel_work: int | None
    tokens: float
    monetary: float | None
    price_refs: tuple[str, ...]
    # The canonical execution this arm record settles; empty for model calls and caller-supplied usages.
    execution_id: str = ""


@dataclass(frozen=True, slots=True)
class AggregateUsage:
    """None is unknown; an unknown total blocks admission."""

    executions: int | None
    tokens: float | None
    monetary: float | None


@dataclass(frozen=True, slots=True)
class AggregateConsumption:
    usage: AggregateUsage
    # None when any arm or call is unmeasured or unreconciled, or the scope was never opened.
    wall_seconds: float | None
    peak_parallel_work: int | None
    model_calls_by_kind: Mapping[ConsumptionKind, int]


def price_usages(usages: tuple[ModelUsage, ...], prices: PriceSource) -> tuple[float | None, tuple[str, ...]]:
    """Cost of the usages, or None when any model has no known price."""
    refs: list[str] = []
    parts: list[float] = []
    for usage in usages:
        price = prices.price_for(usage.model_id, usage.provider)
        if price is None:
            return None, ()
        refs.append(price.price_ref)
        parts.append(usage.input_tokens / 1000.0 * price.input_per_1k)
        parts.append(usage.output_tokens / 1000.0 * price.output_per_1k)
    return math.fsum(parts), tuple(refs)


class ExecutionUsageRecords(Protocol):
    """The canonical per-model usage an execution produced (owner's execution usage log).

    Returns ``()`` when the execution made no recorded model call and ``None`` when usage exists
    but cannot be attributed to a model (it is then not priceable).
    """

    def usages_for_execution(self, execution_id: str) -> tuple[ModelUsage, ...] | None: ...


class NoExecutionUsageRecords:
    """No canonical usage source: every execution reads as having produced no recorded usage."""

    def usages_for_execution(self, execution_id: str) -> tuple[ModelUsage, ...] | None:
        return ()


@dataclass(frozen=True, slots=True)
class AccountingEvent:
    """One append-only fact of the owner's log; state is the replay of these events."""

    scope: AccountingScope
    kind: str
    key: str
    payload: Mapping[str, object]


class AccountingEventLog(Protocol):
    @property
    def is_durable(self) -> bool:
        """True when appended events survive a restart of the process."""
        ...

    def append(self, event: AccountingEvent) -> None: ...

    def load(self) -> tuple[AccountingEvent, ...]: ...


class InMemoryAccountingEventLog:
    is_durable = False

    def __init__(self) -> None:
        self._events: list[AccountingEvent] = []

    def append(self, event: AccountingEvent) -> None:
        self._events.append(event)

    def load(self) -> tuple[AccountingEvent, ...]:
        return tuple(self._events)


@dataclass(frozen=True, slots=True)
class AggregateVerification:
    """Aggregate versus the totals re-derived from canonical execution records."""

    ok: bool
    aggregate: AggregateUsage
    derived: AggregateUsage
    reason: str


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
        wall_seconds: float | None,
        parallel_work: int | None,
    ) -> ConsumptionRecord | None: ...

    def reconcile_reported(
        self,
        scope: AccountingScope,
        execution_id: str,
        tokens: float | None,
        monetary: float | None,
        *,
        wall_seconds: float | None,
        parallel_work: int | None,
    ) -> ConsumptionRecord | None: ...

    def record_model_call(
        self,
        scope: AccountingScope,
        call_id: str,
        kind: ConsumptionKind,
        usages: tuple[ModelUsage, ...],
        *,
        wall_seconds: float | None,
    ) -> ConsumptionRecord: ...

    def reserve_model_call(
        self,
        scope: AccountingScope,
        call_id: str,
        kind: ConsumptionKind,
        *,
        tokens: float,
        monetary: float,
        now: datetime,
    ) -> None: ...

    def reconcile_from_execution(
        self,
        scope: AccountingScope,
        reservation_id: str,
        execution_id: str,
        reported_tokens: float | None,
        *,
        wall_seconds: float | None,
        parallel_work: int | None,
    ) -> ConsumptionRecord | None: ...

    def read_usage(self, scope: AccountingScope) -> AggregateUsage: ...

    def verify(self, scope: AccountingScope) -> AggregateVerification: ...


@dataclass(frozen=True, slots=True)
class ReservationView:
    """One arm reservation as recorded, including arms still in flight or left unknown."""

    reservation_id: str
    tokens: float
    monetary: float
    reconciled: bool
    unknown: bool
    candidate: bool


@dataclass(frozen=True, slots=True)
class ModelReservationView:
    """One model call reserved and not settled; ``unknown`` when an earlier instance left it open."""

    call_id: str
    kind: ConsumptionKind
    tokens: float
    monetary: float
    unknown: bool


@dataclass(slots=True)
class _ModelReservation:
    kind: ConsumptionKind
    tokens: float
    monetary: float
    unknown: bool = False


@dataclass(slots=True)
class _Reservation:
    tokens: float
    monetary: float
    reconciled: bool = False
    unknown: bool = False


class _ScopeBook:
    def __init__(self, limits: AccountingLimits) -> None:
        self.limits = limits
        # Candidate limit of the scope (AHS-W5-01): bound once, None until bound; the slots taken are
        # the reservations made as candidates. Both are replayed from the event log.
        self.max_candidates: int | None = None
        self.candidate_reservations: set[str] = set()
        self.reservations: dict[str, _Reservation] = {}
        # Open model calls only: the settling record removes the entry.
        self.model_reservations: dict[str, _ModelReservation] = {}
        self.records: list[ConsumptionRecord] = []


def _validate_usages(usages: tuple[ModelUsage, ...] | None) -> None:
    """Refuse the whole batch before anything is appended or changed."""
    for usage in usages or ():
        if not isinstance(usage, ModelUsage):
            raise AggregateAccountingError("usages must be model usages")
        usage.validate()


def _check_measurement(wall_seconds: float | None, parallel_work: int | None) -> bool:
    """True when both measurements were taken; ``None`` is not measured. An invalid value is an error."""
    if wall_seconds is not None and not _known(wall_seconds):
        raise AggregateAccountingError("wall time and parallel work must be non-negative")
    if parallel_work is not None and (isinstance(parallel_work, bool) or parallel_work < 1):
        raise AggregateAccountingError("measured parallel work counts at least the arm itself")
    return wall_seconds is not None and parallel_work is not None


def _limits_payload(limits: AccountingLimits) -> dict[str, object]:
    return {
        "max_executions": limits.max_executions,
        "token_allowance": limits.token_allowance,
        "monetary_allowance": limits.monetary_allowance,
        "deadline_at": limits.deadline_at.isoformat(),
    }


def _payload_number(payload: Mapping[str, object], key: str) -> float:
    """A persisted numeric field as a float; anything else is a corrupt payload (fails closed)."""
    value = payload[key]
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise AggregateAccountingError(f"corrupt accounting payload: {key!r} is not a number")
    return float(value)


def _payload_int(payload: Mapping[str, object], key: str) -> int:
    """A persisted integral field as an int; anything else is a corrupt payload (fails closed)."""
    value = payload[key]
    if isinstance(value, bool) or not isinstance(value, int | float) or value != int(value):
        raise AggregateAccountingError(f"corrupt accounting payload: {key!r} is not an integer")
    return int(value)


def _payload_list(payload: Mapping[str, object], key: str) -> list[object]:
    """A persisted sequence field; anything else is a corrupt payload (fails closed)."""
    value = payload[key]
    if not isinstance(value, list | tuple):
        raise AggregateAccountingError(f"corrupt accounting payload: {key!r} is not a list")
    return list(value)


def _usage_from_payload(entry: object) -> ModelUsage:
    if not isinstance(entry, list | tuple) or len(entry) < 3:
        raise AggregateAccountingError("model_id and non-negative integral token counts are required")
    input_tokens, output_tokens = _token_count(entry[1]), _token_count(entry[2])
    if input_tokens is None or output_tokens is None:
        raise AggregateAccountingError("model_id and non-negative integral token counts are required")
    return ModelUsage(str(entry[0]), input_tokens, output_tokens, str(entry[3]) if len(entry) > 3 else "")


def _limits_from_payload(payload: Mapping[str, object]) -> AccountingLimits:
    return AccountingLimits(
        max_executions=_payload_int(payload, "max_executions"),
        token_allowance=_payload_number(payload, "token_allowance"),
        monetary_allowance=_payload_number(payload, "monetary_allowance"),
        deadline_at=datetime.fromisoformat(str(payload["deadline_at"])),
    )


def _record_payload(record: ConsumptionRecord) -> dict[str, object]:
    return {
        "kind": record.kind.value,
        "usages": [[u.model_id, u.input_tokens, u.output_tokens, u.provider] for u in record.usages],
        "wall_seconds": record.wall_seconds,
        "parallel_work": record.parallel_work,
        "tokens": record.tokens,
        "monetary": record.monetary,
        "price_refs": list(record.price_refs),
        "execution_id": record.execution_id,
    }


def _record_from_payload(scope: AccountingScope, record_id: str, payload: Mapping[str, object]) -> ConsumptionRecord:
    monetary = payload["monetary"]
    # Token counts go to ModelUsage unchanged: it accepts integral values (3 or 3.0) and refuses a
    # fractional, negative, boolean or non-numeric count, so a corrupt record is never truncated.
    try:
        usages = tuple(_usage_from_payload(u) for u in _payload_list(payload, "usages"))
    except AggregateAccountingError as exc:
        raise AggregateAccountingError(f"corrupt accounting record {record_id!r}: {exc}") from exc
    return ConsumptionRecord(
        scope=scope,
        record_id=record_id,
        kind=ConsumptionKind(str(payload["kind"])),
        usages=usages,
        wall_seconds=None if payload["wall_seconds"] is None else _payload_number(payload, "wall_seconds"),
        parallel_work=None if payload["parallel_work"] is None else _payload_int(payload, "parallel_work"),
        tokens=_payload_number(payload, "tokens"),
        monetary=None if monetary is None else _payload_number(payload, "monetary"),
        price_refs=tuple(str(r) for r in _payload_list(payload, "price_refs")),
        execution_id=str(payload["execution_id"]),
    )


class ExecutionAggregateAccounting:
    """Owner implementation: reservations plus an append-only record log per scope.

    Every mutation is first appended to the event store and then applied; construction replays the
    store, so a durable store makes the accounting survive a restart.
    """

    def __init__(
        self,
        prices: PriceSource,
        *,
        store: AccountingEventLog | None = None,
        execution_records: ExecutionUsageRecords | None = None,
    ) -> None:
        self._prices = prices
        self._store: AccountingEventLog = store if store is not None else InMemoryAccountingEventLog()
        self._execution_records: ExecutionUsageRecords = execution_records or NoExecutionUsageRecords()
        self._books: dict[AccountingScope, _ScopeBook] = {}
        self._lock = threading.Lock()
        for event in self._store.load():
            self._apply(event)
        # Whoever reserved these calls may have dispatched them and never reported what they used.
        for book in self._books.values():
            for item in book.model_reservations.values():
                item.unknown = True

    @property
    def is_durable(self) -> bool:
        """Durability as declared by the event store this owner appends to."""
        return self._store.is_durable

    # -- event application (shared by live writes and replay) -------------------------------------

    def _emit(self, event: AccountingEvent) -> None:
        self._store.append(event)
        self._apply(event)

    def _apply(self, event: AccountingEvent) -> None:
        scope, payload = event.scope, event.payload
        if event.kind == "scope_opened":
            self._books[scope] = _ScopeBook(_limits_from_payload(payload))
            return
        book = self._books[scope]
        if event.kind == "reserved":
            book.reservations[event.key] = _Reservation(
                _payload_number(payload, "tokens"), _payload_number(payload, "monetary")
            )
            if payload.get("candidate") is True:
                book.candidate_reservations.add(event.key)
        elif event.kind == "model_call_reserved":
            book.model_reservations[event.key] = _ModelReservation(
                ConsumptionKind(str(payload["kind"])),
                _payload_number(payload, "tokens"),
                _payload_number(payload, "monetary"),
            )
        elif event.kind == "candidate_limit_bound":
            book.max_candidates = _payload_int(payload, "max_candidates")
        elif event.kind == "arm_unknown":
            book.reservations[event.key].unknown = True
        elif event.kind == "record":
            record = _record_from_payload(scope, event.key, payload)
            if record.kind is ConsumptionKind.ARM_EXECUTION:
                reservation = book.reservations[event.key]
                reservation.reconciled = True
                reservation.unknown = False
            else:
                book.model_reservations.pop(event.key, None)
            book.records.append(record)
        else:
            raise AggregateAccountingError(f"unknown accounting event: {event.kind}")

    # -- port -------------------------------------------------------------------------------------

    def open_scope(self, scope: AccountingScope, limits: AccountingLimits) -> None:
        with self._lock:
            book = self._books.get(scope)
            if book is None:
                self._emit(AccountingEvent(scope, "scope_opened", "", _limits_payload(limits)))
            elif book.limits != limits:
                raise AggregateAccountingError("scope is already bound to different limits")

    def bind_candidate_limit(self, scope: AccountingScope, max_candidates: int) -> None:
        """Bind the candidate limit of an opened scope once, durably; another value is refused."""
        if type(max_candidates) is not int or max_candidates < 0:
            raise AggregateAccountingError("max_candidates must be a non-negative integer")
        with self._lock:
            book = self._books.get(scope)
            if book is None:
                raise AggregateAccountingRefused(AccountingRefusal.UNAVAILABLE)
            if book.max_candidates is None:
                self._emit(AccountingEvent(scope, "candidate_limit_bound", "", {"max_candidates": max_candidates}))
            elif book.max_candidates != max_candidates:
                raise AggregateAccountingError("scope is already bound to a different candidate limit")

    def read_candidates(self, scope: AccountingScope) -> int | None:
        """Candidate slots taken in the scope; None when the scope is unknown or has no bound limit."""
        with self._lock:
            book = self._books.get(scope)
            if book is None or book.max_candidates is None:
                return None
            return len(book.candidate_reservations)

    def reserve_candidate(
        self, scope: AccountingScope, execution_id: str, *, tokens: float, monetary: float, now: datetime
    ) -> None:
        """``reserve`` that also takes one candidate slot, decided in the same locked step."""
        self._reserve(scope, execution_id, tokens=tokens, monetary=monetary, now=now, candidate=True)

    def reserve(
        self, scope: AccountingScope, execution_id: str, *, tokens: float, monetary: float, now: datetime
    ) -> None:
        self._reserve(scope, execution_id, tokens=tokens, monetary=monetary, now=now, candidate=False)

    def _reserve(
        self,
        scope: AccountingScope,
        execution_id: str,
        *,
        tokens: float,
        monetary: float,
        now: datetime,
        candidate: bool,
    ) -> None:
        if not execution_id.strip():
            raise AggregateAccountingError("execution_id is required")
        if not _known(tokens) or not _known(monetary):
            raise AggregateAccountingRefused(AccountingRefusal.UNKNOWN)
        with self._lock:
            book = self._books.get(scope)
            if book is None:
                raise AggregateAccountingRefused(AccountingRefusal.UNAVAILABLE)
            if self._accounted(book, execution_id):
                raise AggregateAccountingError("execution is already accounted")
            used = self._known_usage(book, now)
            if (used.executions or 0) >= book.limits.max_executions:
                raise AggregateAccountingRefused(AccountingRefusal.EXECUTIONS_EXHAUSTED)
            if candidate:
                if book.max_candidates is None:
                    raise AggregateAccountingRefused(AccountingRefusal.UNKNOWN)
                if len(book.candidate_reservations) >= book.max_candidates:
                    raise AggregateAccountingRefused(AccountingRefusal.CANDIDATES_EXHAUSTED)
            self._check_fits(book.limits, used, tokens=tokens, monetary=monetary)
            payload: dict[str, object] = {"tokens": float(tokens), "monetary": float(monetary)}
            if candidate:
                payload["candidate"] = True
            self._emit(AccountingEvent(scope, "reserved", execution_id, payload))

    def _open_reservation(self, scope: AccountingScope, reservation_id: str) -> _Reservation:
        book = self._books.get(scope)
        reservation = None if book is None else book.reservations.get(reservation_id)
        if reservation is None:
            raise AggregateAccountingError("execution was not reserved in this scope")
        if reservation.reconciled:
            raise AggregateAccountingError("execution is already reconciled")
        return reservation

    @staticmethod
    def _accounted(book: _ScopeBook, item_id: str) -> bool:
        return (
            item_id in book.reservations
            or item_id in book.model_reservations
            or any(r.record_id == item_id for r in book.records)
        )

    def _known_usage(self, book: _ScopeBook, now: datetime) -> AggregateUsage:
        """The usage an admission is decided on; unknown consumption or a passed deadline refuses."""
        used = self._usage(book)
        # Consumption not reconciled to a known amount blocks admission.
        if used.tokens is None or used.monetary is None:
            raise AggregateAccountingRefused(AccountingRefusal.UNKNOWN)
        if now >= book.limits.deadline_at:
            raise AggregateAccountingRefused(AccountingRefusal.DEADLINE_EXCEEDED)
        return used

    @staticmethod
    def _check_fits(limits: AccountingLimits, used: AggregateUsage, *, tokens: float, monetary: float) -> None:
        assert used.tokens is not None and used.monetary is not None
        if used.tokens >= limits.token_allowance or used.tokens + tokens > limits.token_allowance:
            raise AggregateAccountingRefused(AccountingRefusal.TOKENS_EXHAUSTED)
        if used.monetary >= limits.monetary_allowance or used.monetary + monetary > limits.monetary_allowance:
            raise AggregateAccountingRefused(AccountingRefusal.COST_EXHAUSTED)

    def reserve_model_call(
        self,
        scope: AccountingScope,
        call_id: str,
        kind: ConsumptionKind,
        *,
        tokens: float,
        monetary: float,
        now: datetime,
    ) -> None:
        """Charge the most one model call can use before it is dispatched; no execution slot is taken.

        ``record_model_call`` with the same id and kind settles it.
        """
        if kind is ConsumptionKind.ARM_EXECUTION or not call_id.strip():
            raise AggregateAccountingError("a model call needs an id and a non-arm kind")
        if not _known(tokens) or not _known(monetary):
            raise AggregateAccountingRefused(AccountingRefusal.UNKNOWN)
        with self._lock:
            book = self._books.get(scope)
            if book is None:
                raise AggregateAccountingRefused(AccountingRefusal.UNAVAILABLE)
            if self._accounted(book, call_id):
                raise AggregateAccountingError("call is already accounted")
            self._check_fits(book.limits, self._known_usage(book, now), tokens=tokens, monetary=monetary)
            payload: dict[str, object] = {"kind": kind.value, "tokens": float(tokens), "monetary": float(monetary)}
            self._emit(AccountingEvent(scope, "model_call_reserved", call_id, payload))

    def _leave_unknown(self, scope: AccountingScope, reservation_id: str) -> None:
        self._emit(AccountingEvent(scope, "arm_unknown", reservation_id, {}))

    def _arm_record(
        self,
        scope: AccountingScope,
        reservation_id: str,
        usages: tuple[ModelUsage, ...],
        monetary: float,
        refs: tuple[str, ...],
        *,
        tokens: float,
        wall_seconds: float,
        parallel_work: int,
        execution_id: str,
    ) -> ConsumptionRecord:
        record = ConsumptionRecord(
            scope=scope,
            record_id=reservation_id,
            kind=ConsumptionKind.ARM_EXECUTION,
            usages=usages,
            wall_seconds=wall_seconds,
            parallel_work=parallel_work,
            tokens=tokens,
            monetary=monetary,
            price_refs=refs,
            execution_id=execution_id,
        )
        self._emit(AccountingEvent(scope, "record", reservation_id, _record_payload(record)))
        return record

    def reconcile(
        self,
        scope: AccountingScope,
        execution_id: str,
        usages: tuple[ModelUsage, ...] | None,
        *,
        wall_seconds: float | None,
        parallel_work: int | None,
    ) -> ConsumptionRecord | None:
        """Reconcile an arm from caller-supplied usages; ``None`` usages stay unknown and block.

        A measurement that is ``None`` was not taken: the arm stays unknown (never zero).

        The usages are the caller's own statement, not a canonical execution record: the aggregate
        cannot re-derive such an arm from execution records. Production uses
        ``reconcile_from_execution``.
        """
        measured = _check_measurement(wall_seconds, parallel_work)
        _validate_usages(usages)
        with self._lock:
            self._open_reservation(scope, execution_id)
            if usages is None or not measured:
                self._leave_unknown(scope, execution_id)
                return None
            monetary, refs = price_usages(usages, self._prices)
            if monetary is None:
                self._leave_unknown(scope, execution_id)
                return None
            return self._arm_record(
                scope,
                execution_id,
                usages,
                monetary,
                refs,
                tokens=sum(u.tokens for u in usages),
                wall_seconds=wall_seconds,
                parallel_work=parallel_work,
                execution_id="",
            )

    def reconcile_from_execution(
        self,
        scope: AccountingScope,
        reservation_id: str,
        execution_id: str,
        reported_tokens: float | None,
        *,
        wall_seconds: float | None,
        parallel_work: int | None,
    ) -> ConsumptionRecord | None:
        """Reconcile an arm from the canonical execution records of ``execution_id``.

        Tokens and cost come from the execution's per-model usage and the price source, never from
        the totals the execution reported. The reported token total is only a cross-check: when it
        differs from the canonical usage, or the usage is unattributable or unpriced, the arm stays
        unknown and blocks further admission. The measured wall time and parallel work are required
        arguments: ``None`` is a measurement that was not taken, never zero, and leaves the arm
        unknown (fail closed). A negative or non-finite value is an error.
        """
        measured = _check_measurement(wall_seconds, parallel_work)
        if not execution_id.strip():
            raise AggregateAccountingError("execution_id is required")
        usages = self._execution_records.usages_for_execution(execution_id)
        try:
            _validate_usages(usages)
        except AggregateAccountingError:
            usages = None  # invalid canonical usage cannot be priced: the arm stays unknown, never zero
        with self._lock:
            self._open_reservation(scope, reservation_id)
            if (
                not measured
                or usages is None
                or not _known(reported_tokens)
                or sum(u.tokens for u in usages) != reported_tokens
            ):
                self._leave_unknown(scope, reservation_id)
                return None
            monetary, refs = price_usages(usages, self._prices)
            if monetary is None:
                self._leave_unknown(scope, reservation_id)
                return None
            return self._arm_record(
                scope,
                reservation_id,
                usages,
                monetary,
                refs,
                tokens=sum(u.tokens for u in usages),
                wall_seconds=wall_seconds,
                parallel_work=parallel_work,
                execution_id=execution_id,
            )

    def reconcile_reported(
        self,
        scope: AccountingScope,
        execution_id: str,
        tokens: float | None,
        monetary: float | None,
        *,
        wall_seconds: float | None,
        parallel_work: int | None,
    ) -> ConsumptionRecord | None:
        """Reconcile an arm from reported totals (no per-model usages); not re-derivable.

        An unknown total leaves the arm unreconciled, which blocks further admission. The record is
        marked as reported: ``verify`` fails for it because the totals are not a canonical record.
        """
        measured = _check_measurement(wall_seconds, parallel_work)
        with self._lock:
            self._open_reservation(scope, execution_id)
            if not measured or not _known(tokens) or not _known(monetary):
                self._leave_unknown(scope, execution_id)
                return None
            assert tokens is not None and monetary is not None
            return self._arm_record(
                scope,
                execution_id,
                (),
                monetary,
                (REPORTED_PRICE_REF,),
                tokens=tokens,
                wall_seconds=wall_seconds,
                parallel_work=parallel_work,
                execution_id="",
            )

    def record_model_call(
        self,
        scope: AccountingScope,
        call_id: str,
        kind: ConsumptionKind,
        usages: tuple[ModelUsage, ...],
        *,
        wall_seconds: float | None,
    ) -> ConsumptionRecord:
        """A proposal, diagnosis or assessment call enters the aggregate as recorded.

        ``wall_seconds`` is the measured duration of the call; ``None`` is not measured and is
        recorded as unknown (never zero). A recorded call counts as one unit of parallel work.
        """
        if (
            kind is ConsumptionKind.ARM_EXECUTION
            or not call_id.strip()
            or (wall_seconds is not None and not _known(wall_seconds))
        ):
            raise AggregateAccountingError("a model call needs an id and a non-arm kind")
        _validate_usages(usages)
        with self._lock:
            book = self._books.get(scope)
            if book is None:
                raise AggregateAccountingRefused(AccountingRefusal.UNAVAILABLE)
            if any(r.record_id == call_id for r in book.records) or call_id in book.reservations:
                raise AggregateAccountingError("call is already accounted")
            reserved = book.model_reservations.get(call_id)
            if reserved is not None and reserved.kind is not kind:
                raise AggregateAccountingError("the call was reserved as another kind")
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
            self._emit(AccountingEvent(scope, "record", call_id, _record_payload(record)))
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

    def reservations(self, scope: AccountingScope) -> tuple[ReservationView, ...]:
        """Every reservation of the scope in admission order; empty for an unknown scope."""
        with self._lock:
            book = self._books.get(scope)
            if book is None:
                return ()
            return tuple(
                ReservationView(
                    key,
                    item.tokens,
                    item.monetary,
                    item.reconciled,
                    item.unknown,
                    key in book.candidate_reservations,
                )
                for key, item in book.reservations.items()
            )

    def model_reservations(self, scope: AccountingScope) -> tuple[ModelReservationView, ...]:
        """Model calls reserved and not settled, in admission order; empty for an unknown scope."""
        with self._lock:
            book = self._books.get(scope)
            if book is None:
                return ()
            return tuple(
                ModelReservationView(key, item.kind, item.tokens, item.monetary, item.unknown)
                for key, item in book.model_reservations.items()
            )

    def limits(self, scope: AccountingScope) -> AccountingLimits | None:
        """The limits bound to the scope, replayed from the event log; None when never opened."""
        with self._lock:
            book = self._books.get(scope)
            return None if book is None else book.limits

    def aggregate(self, scope: AccountingScope) -> AggregateConsumption:
        with self._lock:
            book = self._books.get(scope)
            if book is None:
                return AggregateConsumption(AggregateUsage(None, None, None), None, None, {})
            kinds: dict[ConsumptionKind, int] = {}
            for record in book.records:
                kinds[record.kind] = kinds.get(record.kind, 0) + 1
            # An arm that is reserved but not reconciled to a record, or any unmeasured record,
            # makes the dimension unknown: the total is None, never a partial sum.
            complete = not book.model_reservations and all(r.reconciled for r in book.reservations.values())
            walls = [r.wall_seconds for r in book.records]
            peaks = [r.parallel_work for r in book.records]
            wall_total = math.fsum(w for w in walls if w is not None) if complete and None not in walls else None
            peak_total = max((p for p in peaks if p is not None), default=0) if complete and None not in peaks else None
            return AggregateConsumption(
                usage=self._usage(book),
                wall_seconds=wall_total,
                peak_parallel_work=peak_total,
                model_calls_by_kind=kinds,
            )

    def rederive(self, scope: AccountingScope) -> AggregateUsage:
        """Totals recomputed from the canonical execution records and the price source.

        An arm is re-read from the execution usage records by its execution id, not from the totals
        stored with the aggregate; a model call is its own canonical record. Anything that cannot
        be re-derived (reported-only or unattributable arm, unpriced model) makes the total unknown.
        """
        records: list[ConsumptionRecord] = []
        for record in self.records(scope):
            if record.kind is ConsumptionKind.ARM_EXECUTION and record.execution_id:
                canonical = self._execution_records.usages_for_execution(record.execution_id)
                if canonical is None:
                    record = replace(record, usages=(), price_refs=(REPORTED_PRICE_REF,))
                else:
                    record = replace(record, usages=canonical, price_refs=())
            records.append(record)
        return rederive_usage(tuple(records), self._prices)

    def verify(self, scope: AccountingScope) -> AggregateVerification:
        """Compare the aggregate with the re-derivation; unknown or different totals fail."""
        with self._lock:
            book = self._books.get(scope)
            aggregate = AggregateUsage(None, None, None) if book is None else self._usage(book)
        derived = self.rederive(scope)
        if None in (aggregate.executions, aggregate.tokens, aggregate.monetary):
            return AggregateVerification(False, aggregate, derived, "aggregate_unknown")
        if None in (derived.executions, derived.tokens, derived.monetary):
            return AggregateVerification(False, aggregate, derived, "rederivation_unknown")
        assert aggregate.tokens is not None and derived.tokens is not None
        assert aggregate.monetary is not None and derived.monetary is not None
        if aggregate.executions != derived.executions:
            return AggregateVerification(False, aggregate, derived, "executions_mismatch")
        if not math.isclose(aggregate.tokens, derived.tokens, rel_tol=1e-9, abs_tol=1e-9):
            return AggregateVerification(False, aggregate, derived, "tokens_mismatch")
        if not math.isclose(aggregate.monetary, derived.monetary, rel_tol=1e-9, abs_tol=1e-12):
            return AggregateVerification(False, aggregate, derived, "monetary_mismatch")
        return AggregateVerification(True, aggregate, derived, "")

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
        for call in book.model_reservations.values():
            if call.unknown:
                unknown = True
            else:
                tokens.append(call.tokens)
                money.append(call.monetary)
        return AggregateUsage(
            executions=len(book.reservations),
            tokens=None if unknown else math.fsum(tokens),
            monetary=None if unknown else math.fsum(money),
        )


def rederive_usage(records: tuple[ConsumptionRecord, ...], prices: PriceSource) -> AggregateUsage:
    """Recompute tokens and cost from the usages the records carry; an unpriced model makes cost unknown.

    A reported-only record carries no usage: its totals are not canonical, so the result is unknown.
    """
    tokens = 0.0
    parts: list[float] = []
    unknown = False
    underivable = False
    for record in records:
        if record.price_refs == (REPORTED_PRICE_REF,):
            underivable = True
            continue
        tokens += sum(u.tokens for u in record.usages)
        monetary, _ = price_usages(record.usages, prices)
        if monetary is None:
            unknown = True
        else:
            parts.append(monetary)
    executions = sum(1 for r in records if r.kind is ConsumptionKind.ARM_EXECUTION)
    if underivable:
        return AggregateUsage(executions, None, None)
    return AggregateUsage(executions, tokens, None if unknown else math.fsum(parts))
