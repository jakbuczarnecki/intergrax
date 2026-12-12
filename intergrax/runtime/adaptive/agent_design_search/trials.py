# © Artur Czarnecki. All rights reserved.

"""W2 comparable isolated trials, sequential or parallel, inside the W5 aggregate budget.

Every arm gets the same envelope, its own reservation before dispatch and its own settlement.
This module holds no budget: reservations go to the aggregate accounting port and consumption
to the canonical execution budget ledger.
"""

from __future__ import annotations

import asyncio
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
    AdasAggregateAccountingPort,
    AdasExperimentLimits,
    AdasExperimentScope,
    is_known_amount,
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
    _blocked: bool = False

    def __post_init__(self) -> None:
        if type(self.width) is not int or not 1 <= self.width <= 2:
            raise ValueError("trial width must be 1 or 2")
        if self.limits.max_executions < 1:
            raise ValueError("at least one execution must be authorized")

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
        outcomes: list[AdasRootExecutionOutcome] = []
        for start in range(0, len(requests), self.width):
            outcomes.extend(await self._batch(requests[start : start + self.width]))
        return tuple(outcomes)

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
        budget = RunBudget(
            max_total_tokens=int(envelope.tokens),
            max_wall_time_seconds=(self.limits.deadline_at - now).total_seconds(),
        )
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
            admitted.append((reservation, replace(request, admitted_run_budget=budget)))
        return admitted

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
