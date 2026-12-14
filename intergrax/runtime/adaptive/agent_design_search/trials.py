# © Artur Czarnecki. All rights reserved.

"""W2 comparable isolated trials, sequential or parallel, inside the W5 aggregate budget.

Every arm gets the same envelope, its own reservation before dispatch and its own settlement.
This module holds no budget: reservations go to the aggregate accounting port and consumption
to the canonical execution budget ledger.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Protocol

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
    AdasExperimentBudgetGuard,
    AdasExperimentLimits,
    AdasExperimentScope,
    is_known_amount,
)
from intergrax.runtime.adaptive.agent_design_search.search_envelope import (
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


class AdasTrialStopped(RuntimeError):
    """No further trial may be dispatched; ``reason`` is the structured stop code."""

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True, slots=True)
class AdasArmEnvelope:
    """The identical resource envelope of every arm of one search."""

    tokens: float
    monetary: float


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
    baseline_label: str = "baseline"
    candidates_admitted: int = 0
    peak_parallelism: int = 0
    stops: tuple[AdasStopRecord, ...] = ()
    _blocked: bool = False
    _binding: tuple[object, ...] | None = None
    _labels: frozenset[str] = frozenset()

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
            candidates=self.limits.max_executions if self.max_candidates is None else self.max_candidates,
        )

    def budget_report(self) -> AdasSearchBudgetReport:
        """Consumption against the envelope, re-derived from the accounting authority's records."""
        records = bound = usage = None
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
            candidates_admitted=self.candidates_admitted,
            peak_parallelism=self.peak_parallelism,
            dispatched=self.dispatched,
            stops=self.stops,
        )

    @property
    def envelope(self) -> AdasArmEnvelope:
        return AdasArmEnvelope(
            tokens=float(int(self.limits.token_allowance / self.limits.max_executions)),
            monetary=self.limits.monetary_allowance / self.limits.max_executions,
        )

    def open(self) -> None:
        try:
            self.accounting.open_scope(self.scope, self.limits)
        except Exception as exc:
            raise AdasTrialStopped("admission_rejected_unknown_accounting", type(exc).__name__) from exc

    async def run(self, requests: Sequence[AdasRootExecutionRequest]) -> tuple[AdasRootExecutionOutcome, ...]:
        """Dispatch in batches of ``width``; outcomes keep the request order.

        Raises ``AdasTrialStopped`` when admission or accounting forbids going on. Arms already
        dispatched stay in ``execution_ids``.
        """
        # The whole request set is bound before the first arm of it is reserved or dispatched.
        self._check_comparability(requests)
        outcomes: list[AdasRootExecutionOutcome] = []
        for start in range(0, len(requests), self.width):
            batch = requests[start : start + self.width]
            try:
                outcomes.extend(await self._batch(batch))
            except AdasTrialStopped as stop:
                # The refusal and the arms it kept from dispatch stay as evidence.
                self.stops += (AdasStopRecord(stop.reason, stop.detail, tuple(item.label for item in batch)),)
                raise
        return tuple(outcomes)

    def _check_comparability(self, batch: Sequence[AdasRootExecutionRequest]) -> None:
        """Fail closed before any reservation or dispatch when an arm is not comparable.

        The first arm of the search (the baseline) fixes the binding: scope, task input, scenario
        inputs (the dataset the arms run), model settings and the search identity. The per-arm
        envelope is issued here, so an arm that arrives with its own budget is refused.
        """
        labels: set[str] = set()
        for request in batch:
            key: tuple[object, ...] = (
                request.tenant_id,
                request.workspace_id,
                request.task_input,
                request.scenario_inputs,
                request.model_settings_digest,
                request.search_run_id,
                request.objective_id,
            )
            if self._binding is None:
                self._binding = key
            elif key != self._binding:
                names = ("scope", "scope", "task_input", "dataset", "model_settings", "search", "objective")
                field = next(name for name, a, b in zip(names, key, self._binding, strict=True) if a != b)
                raise AdasTrialStopped("comparability_mismatch", field)
            if request.admitted_run_budget != RunBudget():
                raise AdasTrialStopped("comparability_mismatch", "arm_envelope")
            if request.label in labels or request.label in self._labels:
                raise AdasTrialStopped("comparability_mismatch", "arm_identity")
            labels.add(request.label)
        self._labels |= labels

    def _admit(self, batch: Sequence[AdasRootExecutionRequest]) -> list[tuple[str, AdasRootExecutionRequest]]:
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
        if envelope.tokens < 1 or (available is not None and envelope.tokens * len(batch) > available):
            raise AdasTrialStopped("admission_rejected_budget", "canonical admission rejected")
        candidates = sum(1 for request in batch if request.label != self.baseline_label)
        if self.max_candidates is not None and self.candidates_admitted + candidates > self.max_candidates:
            raise AdasTrialStopped("admission_rejected_candidates", "candidate limit would be exceeded")
        self._check_batch_fits(batch, envelope, now)
        remaining = (self.limits.deadline_at - now).total_seconds()
        admitted: list[tuple[str, AdasRootExecutionRequest]] = []
        for request in batch:
            reservation = f"{request.search_run_id}:{request.label}"
            try:
                self.accounting.reserve(
                    self.scope,
                    reservation,
                    tokens=envelope.tokens,
                    monetary=envelope.monetary,
                    now=now,
                )
            except Exception as exc:
                # Nothing of this batch was dispatched: release what it already reserved.
                for released, _ in admitted:
                    self.accounting.settle(self.scope, released, tokens=0.0, monetary=0.0)
                detail = str(exc.refusal.value) if isinstance(exc, AdasAccountingRefused) else type(exc).__name__
                raise AdasTrialStopped("admission_rejected_budget", detail) from exc
            # Each arm gets its own child grant object of the common envelope: no state is shared.
            grant = RunBudget(max_total_tokens=int(envelope.tokens), max_wall_time_seconds=remaining)
            admitted.append((reservation, replace(request, admitted_run_budget=grant)))
        self.candidates_admitted += candidates
        self.peak_parallelism = max(self.peak_parallelism, len(admitted))
        return admitted

    def _check_batch_fits(
        self, batch: Sequence[AdasRootExecutionRequest], envelope: AdasArmEnvelope, now: datetime
    ) -> None:
        """Refuse the whole batch before anything is reserved when its next arm would not fit.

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
        count = len(batch)
        if remaining.executions < count:
            raise AdasTrialStopped("admission_rejected_budget", AdasBudgetRefusal.EXECUTIONS_EXHAUSTED.value)
        if math.fsum([envelope.tokens] * count) > remaining.tokens:
            raise AdasTrialStopped("admission_rejected_budget", AdasBudgetRefusal.TOKENS_EXHAUSTED.value)
        if math.fsum([envelope.monetary] * count) > remaining.monetary:
            raise AdasTrialStopped("admission_rejected_budget", AdasBudgetRefusal.COST_EXHAUSTED.value)

    async def _batch(self, batch: Sequence[AdasRootExecutionRequest]) -> list[AdasRootExecutionOutcome]:
        admitted = self._admit(batch)
        self.dispatched += len(admitted)
        tasks = [asyncio.ensure_future(self._arm(request)) for _, request in admitted]
        try:
            outcomes = list(await asyncio.gather(*tasks))
        except BaseException:
            for task in tasks:
                task.cancel()
            finished = await asyncio.gather(*tasks, return_exceptions=True)
            self._blocked = True
            for (reservation, _), result in zip(admitted, finished, strict=True):
                if isinstance(result, AdasRootExecutionOutcome):
                    # This arm finished before the interruption: its accounting is known.
                    if result.execution_id:
                        self.execution_ids += (result.execution_id,)
                    self._settle(reservation, result)
                    continue
                # Consumption of an interrupted dispatch is unknown, never zero.
                self.tokens_unknown = self.monetary_unknown = True
                self.accounting.settle(self.scope, reservation, tokens=None, monetary=None)
            raise
        ids = [item.execution_id for item in outcomes if item.execution_id]
        shared = len(set(ids)) != len(ids) or bool(set(ids) & set(self.execution_ids))
        self.execution_ids += tuple(ids)
        failures = [
            self._settle(reservation, outcome) for (reservation, _), outcome in zip(admitted, outcomes, strict=True)
        ]
        if shared:
            self._blocked = True
            raise AdasTrialStopped("trial_isolation_violated", "arms share a root execution identity")
        failure = next((item for item in failures if item is not None), None)
        if failure is not None:
            self._blocked = True
            raise AdasTrialStopped("accounting_incomplete", failure)
        return outcomes

    def _settle(self, reservation: str, outcome: AdasRootExecutionOutcome) -> str | None:
        tokens = outcome.tokens_consumed if is_known_amount(outcome.tokens_consumed) else None
        monetary = outcome.monetary_consumed if is_known_amount(outcome.monetary_consumed) else None
        self.tokens_unknown |= tokens is None
        self.monetary_unknown |= monetary is None
        self.tokens_consumed += tokens or 0.0
        self.monetary_consumed += monetary or 0.0
        try:
            self.accounting.settle(self.scope, reservation, tokens=tokens, monetary=monetary)
            if tokens is None or monetary is None or not outcome.execution_id:
                return "trial consumption or identity unknown"
            participant = validate_execution_id(outcome.execution_id)
            self.ledger.ensure_shared_participant(participant, parent_execution_id=ROOT_BUDGET_POOL_PARENT)
            self.ledger.consume_budget(participant, BudgetUsageTotals(total_tokens=int(tokens)))
        except Exception as exc:
            return f"accounting write failed: {type(exc).__name__}"
        if tokens > self.envelope.tokens or monetary > self.envelope.monetary:
            return "trial exceeded its envelope"
        return None

    async def _arm(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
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
