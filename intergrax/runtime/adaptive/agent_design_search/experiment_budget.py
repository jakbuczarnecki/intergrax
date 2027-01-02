# © Artur Czarnecki. All rights reserved.

"""W5 hard aggregate experiment limits over consumption accounted by the canonical owners.

This module holds no budget and debits nothing: usage is read from the consumed port, and a
missing, failing, unknown or stale reading refuses admission.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Protocol, runtime_checkable

from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AdasOperationalEnvelope,
    AggregateResourceLimits,
)
from intergrax.runtime.execution.budget.aggregate_accounting import (
    AccountingLimits,
    AggregateUsage,
)


class AdasBudgetRefusal(str, Enum):  # noqa: UP042
    ACCOUNTING_UNAVAILABLE = "aggregate_accounting_unavailable"
    ACCOUNTING_UNKNOWN = "aggregate_accounting_unknown"
    ACCOUNTING_STALE = "aggregate_accounting_stale"
    SCOPE_MISMATCH = "aggregate_accounting_scope_mismatch"
    DEADLINE_EXCEEDED = "aggregate_deadline_exceeded"
    EXECUTIONS_EXHAUSTED = "aggregate_executions_exhausted"
    TOKENS_EXHAUSTED = "aggregate_tokens_exhausted"
    COST_EXHAUSTED = "aggregate_cost_exhausted"
    CANDIDATES_EXHAUSTED = "aggregate_candidates_exhausted"


def is_known_amount(value: float | None) -> bool:
    return value is not None and math.isfinite(value) and value >= 0


@dataclass(frozen=True, slots=True)
class AdasExperimentScope:
    tenant_id: str
    workspace_id: str
    accepted_scope_ref: str

    @classmethod
    def from_envelope(cls, envelope: AdasOperationalEnvelope) -> AdasExperimentScope:
        return cls(envelope.tenant_id, envelope.workspace_id, envelope.accepted_scope_ref)


# One canonical definition: the execution-owned accounting contracts (AHS-XP-02).
AdasExperimentLimits = AccountingLimits
AdasAggregateUsage = AggregateUsage


def experiment_limits_from_aggregate(limits: AggregateResourceLimits) -> AccountingLimits:
    """Authorized aggregate limits of an objective as the canonical accounting limits."""
    return AccountingLimits(
        max_executions=limits.max_root_executions,
        token_allowance=limits.aggregate_token_allowance,
        monetary_allowance=limits.aggregate_monetary_allowance,
        deadline_at=limits.deadline_at,
    )


class AdasAggregateAccountingPort(Protocol):
    """Consumed read view of Execution and cost-governance accounting.

    The reading covers every reconciled execution of the scope, including proposal, diagnosis
    and evaluation model calls, and survives restart.
    """

    def read_usage(self, scope: AdasExperimentScope) -> AdasAggregateUsage: ...


@dataclass(frozen=True, slots=True)
class AdasReservationRecord:
    """One durable reservation as the accounting recorded it; ``actual_*`` is ``None`` while unknown."""

    execution_id: str
    reserved_tokens: float
    # None: the reservation amount is not recorded (never read as 0).
    reserved_monetary: float | None
    settled: bool
    actual_tokens: float | None
    actual_monetary: float | None
    # Whether the reservation was charged against the candidate limit.
    candidate: bool = False
    # False: a proposal, diagnosis or assessment model call; consumption that is not an execution.
    arm: bool = True


@runtime_checkable
class AdasCandidateAccountingPort(Protocol):
    """Durable candidate limit kept by the accounting authority, per scope like the execution count.

    ``reserve_candidate`` is ``reserve`` plus one candidate slot, decided atomically; the limit is
    bound once per scope, so a restart or a second runner cannot reset it.
    """

    def bind_candidate_limit(self, scope: AdasExperimentScope, max_candidates: int) -> None: ...

    def reserve_candidate(
        self,
        scope: AdasExperimentScope,
        execution_id: str,
        *,
        tokens: float,
        monetary: float,
        now: datetime,
    ) -> None: ...

    def read_candidates(self, scope: AdasExperimentScope) -> int | None: ...


@runtime_checkable
class AdasAccountingRecordsPort(Protocol):
    """Read view of the per-reservation records and bound limits behind an accounting reading."""

    def read_records(self, scope: AdasExperimentScope) -> tuple[AdasReservationRecord, ...] | None: ...

    def read_limits(self, scope: AdasExperimentScope) -> AdasExperimentLimits | None: ...


@dataclass(frozen=True, slots=True)
class AdasRemainingBudget:
    executions: int
    tokens: float
    monetary: float
    seconds: float


@dataclass(frozen=True, slots=True)
class AdasBudgetVerdict:
    refusal: AdasBudgetRefusal | None
    remaining: AdasRemainingBudget | None = None

    @property
    def admitted(self) -> bool:
        return self.refusal is None and self.remaining is not None


@dataclass(frozen=True, slots=True)
class AdasExperimentBudgetGuard:
    """Refuse the next experiment unless every authorized limit still has room."""

    scope: AdasExperimentScope
    limits: AdasExperimentLimits
    accounting: AdasAggregateAccountingPort | None

    def check(
        self,
        *,
        requested: AdasExperimentScope,
        now: datetime,
        local_executions: int = 0,
        local_tokens: float = 0.0,
        local_monetary: float = 0.0,
    ) -> AdasBudgetVerdict:
        """``local_*`` is what this search already reconciled; a reading below it is stale.

        A guard bound to another tenant, workspace or accepted scope refuses without reading.
        """
        if requested != self.scope:
            return AdasBudgetVerdict(AdasBudgetRefusal.SCOPE_MISMATCH)
        if self.accounting is None:
            return AdasBudgetVerdict(AdasBudgetRefusal.ACCOUNTING_UNAVAILABLE)
        try:
            usage = self.accounting.read_usage(self.scope)
        except Exception:
            return AdasBudgetVerdict(AdasBudgetRefusal.ACCOUNTING_UNAVAILABLE)
        executions, tokens, monetary = usage.executions, usage.tokens, usage.monetary
        if (
            executions is None
            or tokens is None
            or monetary is None
            or executions < 0
            or not is_known_amount(tokens)
            or not is_known_amount(monetary)
        ):
            return AdasBudgetVerdict(AdasBudgetRefusal.ACCOUNTING_UNKNOWN)
        if executions < local_executions or tokens < local_tokens or monetary < local_monetary:
            return AdasBudgetVerdict(AdasBudgetRefusal.ACCOUNTING_STALE)
        seconds = (self.limits.deadline_at - now).total_seconds()
        if seconds <= 0:
            return AdasBudgetVerdict(AdasBudgetRefusal.DEADLINE_EXCEEDED)
        if executions >= self.limits.max_executions:
            return AdasBudgetVerdict(AdasBudgetRefusal.EXECUTIONS_EXHAUSTED)
        if tokens >= self.limits.token_allowance:
            return AdasBudgetVerdict(AdasBudgetRefusal.TOKENS_EXHAUSTED)
        if monetary >= self.limits.monetary_allowance:
            return AdasBudgetVerdict(AdasBudgetRefusal.COST_EXHAUSTED)
        return AdasBudgetVerdict(
            None,
            AdasRemainingBudget(
                executions=self.limits.max_executions - executions,
                tokens=self.limits.token_allowance - tokens,
                monetary=self.limits.monetary_allowance - monetary,
                seconds=seconds,
            ),
        )
