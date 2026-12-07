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
from typing import Protocol

from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AdasOperationalEnvelope,
    AggregateResourceLimits,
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


@dataclass(frozen=True, slots=True)
class AdasExperimentLimits:
    """Authorized aggregate limits of one experiment scope; all finite."""

    max_executions: int
    token_allowance: float
    monetary_allowance: float
    deadline_at: datetime

    def __post_init__(self) -> None:
        if type(self.max_executions) is not int or self.max_executions < 0:
            raise ValueError("max_executions must be a non-negative integer")
        if not is_known_amount(self.token_allowance) or not is_known_amount(self.monetary_allowance):
            raise ValueError("allowances must be finite and non-negative")
        if self.deadline_at.tzinfo is None:
            raise ValueError("deadline_at must be timezone-aware")

    @classmethod
    def from_aggregate_limits(cls, limits: AggregateResourceLimits) -> AdasExperimentLimits:
        return cls(
            max_executions=limits.max_root_executions,
            token_allowance=limits.aggregate_token_allowance,
            monetary_allowance=limits.aggregate_monetary_allowance,
            deadline_at=limits.deadline_at,
        )


@dataclass(frozen=True, slots=True)
class AdasAggregateUsage:
    """Consumption of the whole scope as the canonical owners account it; None is unknown."""

    executions: int | None
    tokens: float | None
    monetary: float | None


class AdasAggregateAccountingPort(Protocol):
    """Consumed read view of Execution and cost-governance accounting.

    The reading covers every reconciled execution of the scope, including proposal, diagnosis
    and evaluation model calls, and survives restart.
    """

    def read_usage(self, scope: AdasExperimentScope) -> AdasAggregateUsage: ...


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
