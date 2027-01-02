# © Artur Czarnecki. All rights reserved.

"""W2 comparable isolated trials, sequential or parallel, inside the W5 aggregate budget.

Every root execution gets the same envelope, its own reservation before dispatch and its own
settlement; an arm over N scenario inputs is N root executions.
This module holds no budget: reservations go to the aggregate accounting port and consumption
to the canonical execution budget ledger.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Protocol, runtime_checkable

from intergrax.contracts.budget_usage_totals import BudgetUsageTotals
from intergrax.contracts.execution_budget_ledger_port import ExecutionBudgetLedgerPort
from intergrax.contracts.execution_identity import validate_execution_id
from intergrax.contracts.run_budget import RunBudget
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import (
    AdasExperimentBridge,
    AdasRootExecutionOutcome,
    AdasRootExecutionRequest,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import (
    AdasAccountingRecordsPort,
    AdasAggregateAccountingPort,
    AdasBudgetRefusal,
    AdasCandidateAccountingPort,
    AdasExperimentBudgetGuard,
    AdasExperimentLimits,
    AdasExperimentScope,
    is_known_amount,
)
from intergrax.runtime.adaptive.agent_design_search.owner_accounting_adapter import OwnerAggregateAccountingAdapter
from intergrax.runtime.adaptive.agent_design_search.search_envelope import (
    AdasArmCostBound,
    AdasSearchBudgetReport,
    AdasSearchEnvelope,
    AdasStopRecord,
    build_search_budget_report,
)
from intergrax.runtime.adaptive.agent_design_search.sqlite_aggregate_accounting import (
    AdasAccountingRefused,
)
from intergrax.runtime.execution.budget.ledger import ROOT_BUDGET_POOL_PARENT


class AdasReservingAccountingPort(AdasAggregateAccountingPort, Protocol):
    """Durable reserve and settle accounting; a reservation is charged until it is settled."""

    def open_scope(self, scope: AdasExperimentScope, limits: AdasExperimentLimits) -> None: ...

    def reserve(
        self,
        scope: AdasExperimentScope,
        execution_id: str,
        *,
        tokens: float,
        monetary: float,
        now: datetime,
    ) -> None: ...

    def settle(
        self,
        scope: AdasExperimentScope,
        execution_id: str,
        *,
        tokens: float | None,
        monetary: float | None,
    ) -> None: ...


@runtime_checkable
class AdasExecutionSettledAccounting(Protocol):
    """An accounting port whose authority can price an execution from its canonical usage records.

    Declaring it makes a controller settle each root execution from those records even without
    ``production_mode``; the port's own totals are then only a cross-check.
    """

    @property
    def settles_from_execution(self) -> bool: ...


class AdasTrialStopped(RuntimeError):
    """No further trial may be dispatched; ``reason`` is the structured stop code."""

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail
        # Set once the stop is kept as evidence, so it is recorded exactly once.
        self.recorded = False


@dataclass(frozen=True, slots=True)
class AdasArmEnvelope:
    """The identical resource envelope of every arm of one search."""

    tokens: float
    monetary: float


class AdasArmMeasurementResult(Protocol):
    @property
    def wall_seconds(self) -> float | None: ...

    @property
    def parallel_work(self) -> int | None: ...


class AdasArmMeterPort(Protocol):
    """Measures wall time and peak parallel work around one arm dispatch."""

    def start(self) -> tuple[int, float | None]: ...

    def finish(self, token: int, started: float | None) -> AdasArmMeasurementResult: ...


@dataclass(frozen=True, slots=True)
class _UnitMeasurement:
    """Measurement of one scenario execution inside a measured arm."""

    wall_seconds: float | None
    parallel_work: int | None


def _executions(request: AdasRootExecutionRequest) -> int:
    """Root executions of one arm request: one per scenario input, one for a single-input arm."""
    return max(1, len(request.scenario_inputs))


def _reservations(request: AdasRootExecutionRequest) -> tuple[str, ...]:
    """One reservation per root execution; a single-execution arm keeps the arm's own reservation id."""
    arm = f"{request.search_run_id}:{request.label}"
    count = _executions(request)
    return (arm,) if count == 1 else tuple(f"{arm}#{index}" for index in range(count))


@dataclass(slots=True)
class W2TrialRunner:
    bridge: AdasExperimentBridge
    ledger: ExecutionBudgetLedgerPort
    accounting: AdasReservingAccountingPort
    scope: AdasExperimentScope
    limits: AdasExperimentLimits
    width: int
    cancelled: Callable[[], bool]
    clock: Callable[[], datetime] = lambda: datetime.now(UTC)
    tokens_consumed: float = 0.0
    monetary_consumed: float = 0.0
    dispatched: int = 0
    tokens_unknown: bool = False
    monetary_unknown: bool = False
    execution_ids: tuple[str, ...] = ()
    # Candidate arms the search may admit in total; ``None`` leaves only the execution limit.
    max_candidates: int | None = None
    # Highest cost one token can incur on the arm's model routes; unknown (None) blocks admission.
    cost_bound: AdasArmCostBound | None = None
    baseline_label: str = "baseline"
    candidates_admitted: int = 0
    peak_parallelism: int = 0
    stops: tuple[AdasStopRecord, ...] = ()
    # Reservations of failed arms settled at a cost upper bound (tokens charged x highest price), not at a
    # measured cost; kept so the report can label those amounts as bounds.
    cost_bounded: tuple[str, ...] = ()
    _token_parts: list[float] = field(default_factory=list, init=False, repr=False)
    _money_parts: list[float] = field(default_factory=list, init=False, repr=False)
    # Without a meter the owner accounting gets no measurement and the arm stays unknown.
    meter: AdasArmMeterPort | None = None
    # The owner re-derives tokens and cost from the canonical execution records of the arm.
    canonical_settlement: bool = False
    _blocked: bool = False
    _binding: tuple[object, ...] | None = None
    _partitions: dict[str, tuple[str, tuple[object, ...]]] = field(default_factory=dict)
    _labels: frozenset[str] = frozenset()
    _search_run_id: str = ""

    def __post_init__(self) -> None:
        if type(self.width) is not int or not 1 <= self.width <= 2:
            raise ValueError("trial width must be 1 or 2")
        if self.limits.max_executions < 1:
            raise ValueError("at least one execution must be authorized")
        if self.max_candidates is not None and (type(self.max_candidates) is not int or self.max_candidates < 0):
            raise ValueError("max_candidates must be a non-negative integer")

    @property
    def search_envelope(self) -> AdasSearchEnvelope:
        """The declared envelope of this search; every dimension is enforced before dispatch."""
        return AdasSearchEnvelope(
            tokens=self.limits.token_allowance,
            cost=self.limits.monetary_allowance,
            deadline_at=self.limits.deadline_at,
            parallelism=self.width,
            executions=self.limits.max_executions,
            candidates=self.max_candidates,
        )

    def budget_report(self) -> AdasSearchBudgetReport:
        """Consumption against the envelope, re-derived from the accounting authority's records."""
        records = bound = usage = None
        admitted = self.candidates_admitted
        if isinstance(self.accounting, AdasCandidateAccountingPort):
            try:
                # The durable count, so a restart or a second runner of the scope is included.
                admitted = self.accounting.read_candidates(self.scope) or admitted
            except Exception:
                admitted = self.candidates_admitted
        if isinstance(self.accounting, AdasAccountingRecordsPort):
            try:
                records = self.accounting.read_records(self.scope)
                bound = self.accounting.read_limits(self.scope)
                usage = self.accounting.read_usage(self.scope)
            except Exception:
                records = bound = usage = None
        return build_search_budget_report(
            self.search_envelope,
            records=records,
            bound_limits=bound,
            usage=usage,
            now=self.clock(),
            candidates_admitted=admitted,
            peak_parallelism=self.peak_parallelism,
            dispatched=self.dispatched,
            stops=self.stops,
            cost_bounded=self.cost_bounded,
            search_run_id=self._search_run_id,
        )

    @property
    def envelope(self) -> AdasArmEnvelope:
        """The identical per-arm grant; its worst-case cost never exceeds the arm's share of the cost.

        The arm's token grant is the smaller of its token share and its cost share divided by the
        highest known cost per token, so the cost of an arm that stays inside its grant cannot exceed
        the reserved amount. An unknown price blocks admission; it is never treated as free.
        """
        share_tokens = float(int(self.limits.token_allowance / self.limits.max_executions))
        share_cost = self.limits.monetary_allowance / self.limits.max_executions
        per_token = self.cost_bound.max_cost_per_token() if self.cost_bound is not None else None
        if per_token is None or not is_known_amount(per_token):
            raise AdasTrialStopped("admission_rejected_unknown_accounting", "model price unknown")
        tokens = share_tokens if per_token == 0 else min(share_tokens, float(math.floor(share_cost / per_token)))
        return AdasArmEnvelope(tokens=tokens, monetary=share_cost)

    def _route_bound(self) -> dict[str, object]:
        """Declared priced routes and the highest per-token cost, so dispatch can refuse any other route."""
        if self.cost_bound is None:
            return {}
        return {
            "priced_routes": self.cost_bound.priced_routes(),
            "max_cost_per_token": self.cost_bound.max_cost_per_token(),
        }

    def open(self) -> None:
        try:
            self.accounting.open_scope(self.scope, self.limits)
            if self.max_candidates is not None:
                if not isinstance(self.accounting, AdasCandidateAccountingPort):
                    raise AdasTrialStopped("admission_rejected_unknown_accounting", "candidate limit unsupported")
                self.accounting.bind_candidate_limit(self.scope, self.max_candidates)
        except AdasTrialStopped:
            raise
        except Exception as exc:
            raise AdasTrialStopped("admission_rejected_unknown_accounting", type(exc).__name__) from exc

    async def run(
        self,
        requests: Sequence[AdasRootExecutionRequest],
        *,
        arm_size: int = 1,
        stop_before_next_arm: Callable[[tuple[AdasRootExecutionOutcome, ...]], bool] | None = None,
    ) -> tuple[AdasRootExecutionOutcome, ...]:
        """Dispatch in batches of ``width``; outcomes keep the request order.

        ``stop_before_next_arm`` is asked between batches with the outcomes so far. Once it says
        stop, an arm (``arm_size`` requests) not yet started is not started; a started arm is
        dispatched to its end. The result then covers the started arms only.

        Raises ``AdasTrialStopped`` when admission or accounting forbids going on. Arms already
        dispatched stay in ``execution_ids``.
        """
        # The whole request set is bound before the first arm of it is reserved or dispatched.
        try:
            self._check_comparability(requests)
        except AdasTrialStopped as stop:
            self.note_stop(stop, tuple(item.label for item in requests))
            raise
        outcomes: list[AdasRootExecutionOutcome] = []
        start = 0
        while start < len(requests):
            if start and stop_before_next_arm is not None and stop_before_next_arm(tuple(outcomes)):
                requests = requests[: -(-start // arm_size) * arm_size]
                stop_before_next_arm = None
                continue
            batch = requests[start : start + self.width]
            start += self.width
            before = self.dispatched
            try:
                outcomes.extend(await self._batch(batch))
            except AdasTrialStopped as stop:
                labels = tuple(item.label for item in batch)
                # A stop after dispatch concerns arms that ran; one before it, arms kept from running.
                if self.dispatched > before:
                    self.note_stop(stop, (), dispatched=labels)
                else:
                    self.note_stop(stop, labels)
                raise
        return tuple(outcomes)

    def note_stop(
        self,
        stop: AdasTrialStopped,
        refused: tuple[str, ...],
        *,
        dispatched: tuple[str, ...] = (),
    ) -> None:
        """Keep a stop as evidence, once; arms it refused and arms already dispatched stay apart."""
        if stop.recorded:
            return
        stop.recorded = True
        self.stops += (AdasStopRecord(stop.reason, stop.detail, refused, dispatched),)

    def _check_comparability(self, batch: Sequence[AdasRootExecutionRequest]) -> None:
        """Fail closed before any reservation or dispatch when an arm is not comparable.

        The first arm of the search (the baseline) fixes the binding: scope, model settings and the
        search identity; the first arm of each partition fixes its task input and scenario inputs (the
        dataset the arms run). The per-arm envelope is issued here, so an arm that arrives with its own budget
        is refused.
        """
        labels: set[str] = set()
        for request in batch:
            key: tuple[object, ...] = (
                request.tenant_id,
                request.workspace_id,
                request.model_settings_digest,
                request.search_run_id,
                request.objective_id,
            )
            if self._binding is None:
                self._binding = key
                self._search_run_id = request.search_run_id
            elif key != self._binding:
                names = ("scope", "scope", "model_settings", "search", "objective")
                field = next(name for name, a, b in zip(names, key, self._binding, strict=True) if a != b)
                raise AdasTrialStopped("comparability_mismatch", field)
            task_input, scenarios = self._partitions.setdefault(
                request.partition, (request.task_input, request.scenario_inputs)
            )
            if task_input != request.task_input:
                raise AdasTrialStopped("comparability_mismatch", "task_input")
            if scenarios != request.scenario_inputs:
                raise AdasTrialStopped("comparability_mismatch", "dataset")
            if request.admitted_run_budget != RunBudget():
                raise AdasTrialStopped("comparability_mismatch", "arm_envelope")
            if request.label in labels or request.label in self._labels:
                raise AdasTrialStopped("comparability_mismatch", "arm_identity")
            labels.add(request.label)
        self._labels |= labels

    def _admit(
        self, batch: Sequence[AdasRootExecutionRequest]
    ) -> list[tuple[tuple[str, ...], AdasRootExecutionRequest]]:
        if self.cancelled():
            raise AdasTrialStopped("cancelled", "search cancelled")
        if self._blocked:
            raise AdasTrialStopped("accounting_incomplete", "previous trial accounting incomplete")
        now = self.clock()
        if now >= self.limits.deadline_at:
            raise AdasTrialStopped("admission_rejected_deadline", "deadline exceeded")
        envelope = self.envelope
        try:
            available = self.ledger.snapshot_root_available().max_total_tokens
        except Exception as exc:
            raise AdasTrialStopped("admission_rejected_unknown_accounting", "ledger unavailable") from exc
        # Parallel arms draw on the same canonical pool: the whole batch has to fit.
        executions = sum(_executions(request) for request in batch)
        if envelope.tokens < 1 or (available is not None and envelope.tokens * executions > available):
            raise AdasTrialStopped("admission_rejected_budget", "canonical admission rejected")
        candidates = sum(1 for request in batch if self._is_candidate(request))
        self._check_batch_fits(batch, envelope, now, candidates)
        remaining = (self.limits.deadline_at - now).total_seconds()
        admitted: list[tuple[tuple[str, ...], AdasRootExecutionRequest]] = []
        reserved: list[str] = []
        for request in batch:
            reservations = _reservations(request)
            for index, reservation in enumerate(reservations):
                try:
                    # One candidate slot per arm, one execution slot per root execution of the arm.
                    if index == 0 and self.max_candidates is not None and self._is_candidate(request):
                        if not isinstance(self.accounting, AdasCandidateAccountingPort):
                            raise AdasTrialStopped(
                                "admission_rejected_unknown_accounting", "candidate limit unsupported"
                            )
                        reserve = self.accounting.reserve_candidate
                    else:
                        reserve = self.accounting.reserve
                    reserve(self.scope, reservation, tokens=envelope.tokens, monetary=envelope.monetary, now=now)
                except Exception as exc:
                    # Nothing of this batch was dispatched: release what it already reserved.
                    for released in reserved:
                        self._release(released)
                    if isinstance(exc, AdasTrialStopped):
                        raise
                    detail = str(exc.refusal.value) if isinstance(exc, AdasAccountingRefused) else type(exc).__name__
                    reason = "admission_rejected_budget"
                    if isinstance(exc, AdasAccountingRefused) and exc.refusal is AdasBudgetRefusal.CANDIDATES_EXHAUSTED:
                        reason = "admission_rejected_candidates"
                    raise AdasTrialStopped(reason, detail) from exc
                reserved.append(reservation)
            # Each arm gets its own child grant object of the common envelope: no state is shared.
            grant = RunBudget(
                max_total_tokens=int(envelope.tokens) * len(reservations), max_wall_time_seconds=remaining
            )
            admitted.append(
                (
                    reservations,
                    replace(
                        request,
                        admitted_run_budget=grant,
                        deadline_at=self.limits.deadline_at,
                        clock=self.clock,
                        **self._route_bound(),
                    ),
                )
            )
        self.candidates_admitted += candidates
        self.peak_parallelism = max(self.peak_parallelism, len(admitted))
        return admitted

    def _check_batch_fits(
        self,
        batch: Sequence[AdasRootExecutionRequest],
        envelope: AdasArmEnvelope,
        now: datetime,
        candidates: int,
    ) -> None:
        """Refuse the whole batch before anything is reserved when its next arm would not fit.

        This pre-check is advisory: it only keeps a batch that cannot fit from taking slots. The
        binding decision is ``reserve`` in the accounting authority, atomic per arm, which holds the
        hard limit even when another runner of the scope reserves between the check and the reserve.

        Reservations are read from the accounting authority, so arms in flight are charged. A batch
        that does not fit never takes an execution slot or an allowance it cannot use.
        """
        verdict = AdasExperimentBudgetGuard(self.scope, self.limits, self.accounting).check(
            requested=self.scope,
            now=now,
            local_executions=self.dispatched,
            local_tokens=self.tokens_consumed,
            local_monetary=self.monetary_consumed,
        )
        remaining = verdict.remaining
        if verdict.refusal is not None or remaining is None:
            refusal = verdict.refusal or AdasBudgetRefusal.ACCOUNTING_UNAVAILABLE
            unknown = {
                AdasBudgetRefusal.ACCOUNTING_UNAVAILABLE,
                AdasBudgetRefusal.ACCOUNTING_UNKNOWN,
                AdasBudgetRefusal.ACCOUNTING_STALE,
                AdasBudgetRefusal.SCOPE_MISMATCH,
            }
            reason = "admission_rejected_unknown_accounting" if refusal in unknown else "admission_rejected_budget"
            if refusal is AdasBudgetRefusal.DEADLINE_EXCEEDED:
                reason = "admission_rejected_deadline"
            raise AdasTrialStopped(reason, refusal.value)
        count = sum(_executions(request) for request in batch)
        if self.max_candidates is not None and isinstance(self.accounting, AdasCandidateAccountingPort):
            taken = self.accounting.read_candidates(self.scope)
            if taken is None:
                raise AdasTrialStopped("admission_rejected_unknown_accounting", "candidate count unknown")
            if taken + candidates > self.max_candidates:
                raise AdasTrialStopped("admission_rejected_candidates", AdasBudgetRefusal.CANDIDATES_EXHAUSTED.value)
        if remaining.executions < count:
            raise AdasTrialStopped("admission_rejected_budget", AdasBudgetRefusal.EXECUTIONS_EXHAUSTED.value)
        if math.fsum([envelope.tokens] * count) > remaining.tokens:
            raise AdasTrialStopped("admission_rejected_budget", AdasBudgetRefusal.TOKENS_EXHAUSTED.value)
        if math.fsum([envelope.monetary] * count) > remaining.monetary:
            raise AdasTrialStopped("admission_rejected_budget", AdasBudgetRefusal.COST_EXHAUSTED.value)

    def _is_candidate(self, request: AdasRootExecutionRequest) -> bool:
        return request.label != self.baseline_label and request.evidence_of is None

    def _release(self, reservation: str) -> None:
        """Settle a reservation that was never dispatched: nothing was consumed."""
        if isinstance(self.accounting, OwnerAggregateAccountingAdapter):
            self.accounting.settle(self.scope, reservation, tokens=0.0, monetary=0.0, wall_seconds=0.0, parallel_work=1)
            return
        self.accounting.settle(self.scope, reservation, tokens=0.0, monetary=0.0)

    async def _batch(self, batch: Sequence[AdasRootExecutionRequest]) -> list[AdasRootExecutionOutcome]:
        admitted = self._admit(batch)
        self.dispatched += sum(len(reservations) for reservations, _ in admitted)
        tasks = [asyncio.ensure_future(self._arm(request)) for _, request in admitted]
        try:
            measured = list(await asyncio.gather(*tasks))
        except BaseException:
            for task in tasks:
                task.cancel()
            finished = await asyncio.gather(*tasks, return_exceptions=True)
            self._blocked = True
            for (reservations, _), result in zip(admitted, finished, strict=True):
                if isinstance(result, tuple):
                    # This arm finished before the interruption: its accounting is known.
                    self.execution_ids += result[0].root_execution_ids
                    self._settle_arm(reservations, *result)
                    continue
                # Consumption of an interrupted dispatch is unknown, never zero.
                self.tokens_unknown = self.monetary_unknown = True
                for reservation in reservations:
                    self.accounting.settle(self.scope, reservation, tokens=None, monetary=None)
            raise
        outcomes = [outcome for outcome, _ in measured]
        ids = [identity for item in outcomes for identity in item.root_execution_ids]
        shared = len(set(ids)) != len(ids) or bool(set(ids) & set(self.execution_ids))
        self.execution_ids += tuple(ids)
        settled = [
            self._settle_arm(reservations, *result)
            for (reservations, _), result in zip(admitted, measured, strict=True)
        ]
        failures = [failure for failure, _ in settled]
        if shared:
            self._blocked = True
            raise AdasTrialStopped("trial_isolation_violated", "arms share a root execution identity")
        failure = next((item for item in failures if item is not None), None)
        if failure is not None:
            self._blocked = True
            raise AdasTrialStopped("accounting_incomplete", failure)
        return [outcome for _, outcome in settled]

    def _settle_arm(
        self,
        reservations: tuple[str, ...],
        outcome: AdasRootExecutionOutcome,
        measurement: AdasArmMeasurementResult | None,
    ) -> tuple[str | None, AdasRootExecutionOutcome]:
        """Settle every root execution of one arm against its own reservation.

        The returned outcome carries the arm's money as the accounting holds it, never the token proxy.
        """
        units = outcome.scenario_outputs
        if not units:
            if len(reservations) == 1:
                return self._settle(reservations[0], outcome, measurement)
            # No per-scenario accounting came back: what each execution spent is unknown.
            unknown = replace(outcome, execution_id="", tokens_consumed=None, monetary_consumed=None)
            failures = [self._settle(reservation, unknown, measurement)[0] for reservation in reservations]
            return next((item for item in failures if item is not None), None), outcome
        if len(units) != len(reservations):
            unknown = replace(outcome, execution_id="", tokens_consumed=None, monetary_consumed=None)
            for reservation in reservations:
                self._settle(reservation, unknown, measurement)
            return "scenario executions do not match the reservations", outcome
        failures: list[str | None] = []
        settled: list[AdasRootExecutionOutcome] = []
        for reservation, unit in zip(reservations, units, strict=True):
            one = replace(
                outcome,
                execution_id=unit.execution_id,
                tokens_consumed=None if unit.tokens is None else float(unit.tokens),
                monetary_consumed=unit.cost,
                monetary_upper_bound=unit.monetary_upper_bound,
                succeeded=unit.succeeded,
                scenario_outputs=(),
            )
            if not unit.dispatched:
                # The arm refused it before dispatch: the reservation settles as not spent.
                self.dispatched -= 1
                try:
                    self._release(reservation)
                except Exception as exc:
                    failures.append(f"accounting write failed: {type(exc).__name__}")
                self._count(0.0, 0.0, money_known=True)
                settled.append(one)
                continue
            wall = None if unit.latency_ms is None else unit.latency_ms / 1000.0
            measured = None if measurement is None else _UnitMeasurement(wall, measurement.parallel_work)
            failure, priced = self._settle(reservation, one, measured)
            failures.append(failure)
            settled.append(priced)
        money = tuple(item.monetary_consumed for item in settled)
        total = None if None in money else math.fsum(item for item in money if item is not None)
        if self._authority_prices(settled[0]):
            # Per-scenario cost stays in the evaluation's units; the arm's money is the authority's.
            outcome = replace(
                outcome,
                monetary_consumed=total,
                monetary_upper_bound=outcome.monetary_upper_bound if total is None else None,
            )
        return next((item for item in failures if item is not None), None), outcome

    def _settle(
        self,
        reservation: str,
        outcome: AdasRootExecutionOutcome,
        measurement: AdasArmMeasurementResult | None,
    ) -> tuple[str | None, AdasRootExecutionOutcome]:
        tokens = outcome.tokens_consumed if is_known_amount(outcome.tokens_consumed) else None
        monetary = outcome.monetary_consumed if is_known_amount(outcome.monetary_consumed) else None
        priced = self._authority_prices(outcome)
        # A failed arm with known tokens: settle at the labelled bound (the reservation is never
        # lowered below what the arm can have cost); it is not recorded as a measured consumption.
        bounded = monetary is None and is_known_amount(outcome.monetary_upper_bound) and not outcome.succeeded
        if bounded:
            monetary = outcome.monetary_upper_bound
            if not priced:
                self.cost_bounded += (reservation,)
        recorded: tuple[float, float] | None = None
        failure = None
        try:
            recorded = self._record_settlement(reservation, outcome, tokens, monetary, measurement)
        except Exception as exc:
            failure = f"accounting write failed: {type(exc).__name__}"
        # Each amount is added once, as the authority holds it, so the totals never read above it.
        if priced:
            # Only the authority prices the arm: what it could not price is unknown, not the proxy.
            money = None if recorded is None else recorded[1]
            self._count(tokens if recorded is None else recorded[0], money, money_known=money is not None)
            outcome = replace(
                outcome,
                monetary_consumed=money,
                monetary_upper_bound=outcome.monetary_upper_bound if money is None else None,
            )
        else:
            self._count(tokens, None if bounded else monetary, money_known=monetary is not None)
        if failure is not None:
            return failure, outcome
        if recorded is None or not outcome.execution_id:
            return "trial consumption or identity unknown", outcome
        spent_tokens, spent_money = recorded
        try:
            participant = validate_execution_id(outcome.execution_id)
            self.ledger.ensure_shared_participant(participant, parent_execution_id=ROOT_BUDGET_POOL_PARENT)
            self.ledger.consume_budget(participant, BudgetUsageTotals(total_tokens=int(spent_tokens)))
        except Exception as exc:
            return f"accounting write failed: {type(exc).__name__}", outcome
        if spent_tokens > self.envelope.tokens or spent_money > self.envelope.monetary:
            return "trial exceeded its envelope", outcome
        return None, outcome

    def _count(self, tokens: float | None, monetary: float | None, *, money_known: bool) -> None:
        """Add one arm's amounts to the search totals; fsum matches the authority's summation."""
        self.tokens_unknown |= tokens is None
        self.monetary_unknown |= not money_known
        if tokens is not None:
            self._token_parts.append(tokens)
            self.tokens_consumed = math.fsum(self._token_parts)
        if monetary is not None:
            self._money_parts.append(monetary)
            self.monetary_consumed = math.fsum(self._money_parts)

    def _authority_prices(self, outcome: AdasRootExecutionOutcome) -> bool:
        """True when the accounting authority re-reads and prices this execution itself."""
        return (
            self.canonical_settlement
            and bool(outcome.execution_id)
            and isinstance(self.accounting, OwnerAggregateAccountingAdapter)
        )

    def _record_settlement(
        self,
        reservation: str,
        outcome: AdasRootExecutionOutcome,
        tokens: float | None,
        monetary: float | None,
        measurement: AdasArmMeasurementResult | None,
    ) -> tuple[float, float] | None:
        """Settle in the accounting authority; returns the amounts it recorded, None when unknown."""
        accounting = self.accounting
        known = None if tokens is None or monetary is None else (tokens, monetary)
        if not isinstance(accounting, OwnerAggregateAccountingAdapter):
            accounting.settle(self.scope, reservation, tokens=tokens, monetary=monetary)
            return known
        wall = None if measurement is None else measurement.wall_seconds
        parallel = None if measurement is None else measurement.parallel_work
        if not self._authority_prices(outcome):
            accounting.settle(
                self.scope,
                reservation,
                tokens=tokens,
                monetary=monetary,
                wall_seconds=wall,
                parallel_work=parallel,
            )
            return known
        accounting.settle_from_execution(
            self.scope,
            reservation,
            outcome.execution_id,
            reported_tokens=outcome.tokens_consumed,
            wall_seconds=wall,
            parallel_work=parallel,
        )
        record = next((r for r in accounting.read_records(self.scope) or () if r.execution_id == reservation), None)
        if record is None or record.actual_tokens is None or record.actual_monetary is None:
            return None
        return record.actual_tokens, record.actual_monetary

    async def _arm(
        self, request: AdasRootExecutionRequest
    ) -> tuple[AdasRootExecutionOutcome, AdasArmMeasurementResult | None]:
        if self.meter is None:
            return await self._dispatch(request), None
        token, started = self.meter.start()
        outcome = await self._dispatch(request)
        return outcome, self.meter.finish(token, started)

    async def _dispatch(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        try:
            return await self.bridge.run_configuration_arm(request)
        except Exception as exc:
            # Only the exception type is evidence; messages may carry sensitive data.
            return AdasRootExecutionOutcome(
                execution_id="",
                final_response="",
                effective_merge_strategy=request.merge_strategy,
                succeeded=False,
                tokens_consumed=None,
                monetary_consumed=None,
                failure_reason=type(exc).__name__,
            )
