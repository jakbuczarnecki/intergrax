# © Artur Czarnecki. All rights reserved.

"""Bounded ADAS search resource coordination (W1)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import Enum

from intergrax.contracts.budget_usage_totals import BudgetUsageTotals
from intergrax.contracts.execution_budget_ledger_port import ExecutionBudgetLedgerPort
from intergrax.contracts.execution_identity import validate_execution_id
from intergrax.contracts.run_budget import RunBudget
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AdasW1LabStopEvidence,
    AdasW1LabStopKind,
    AgentDesignObjective,
    ResourceAccountingEvidence,
    StructuredSearchStopReason,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import (
    AdasBudgetRefusal,
    AdasExperimentBudgetGuard,
    AdasExperimentScope,
)
from intergrax.runtime.execution.budget.ledger import ROOT_BUDGET_POOL_PARENT


class SearchAdmissionOutcome(str, Enum):  # noqa: UP042
    ADMITTED = "admitted"
    REJECTED_BUDGET = "rejected_budget"
    REJECTED_DEADLINE = "rejected_deadline"
    REJECTED_CANCELLED = "rejected_cancelled"
    REJECTED_UNKNOWN_ACCOUNTING = "rejected_unknown_accounting"


_GUARD_ADMISSION = {
    AdasBudgetRefusal.ACCOUNTING_UNAVAILABLE: SearchAdmissionOutcome.REJECTED_UNKNOWN_ACCOUNTING,
    AdasBudgetRefusal.ACCOUNTING_UNKNOWN: SearchAdmissionOutcome.REJECTED_UNKNOWN_ACCOUNTING,
    AdasBudgetRefusal.ACCOUNTING_STALE: SearchAdmissionOutcome.REJECTED_UNKNOWN_ACCOUNTING,
    AdasBudgetRefusal.SCOPE_MISMATCH: SearchAdmissionOutcome.REJECTED_UNKNOWN_ACCOUNTING,
    AdasBudgetRefusal.DEADLINE_EXCEEDED: SearchAdmissionOutcome.REJECTED_DEADLINE,
}


@dataclass
class AgentDesignSearchPolicy:
    """Coordinate aggregate search envelope against canonical per-run ledger."""

    objective: AgentDesignObjective
    ledger: ExecutionBudgetLedgerPort
    aggregate_guard: AdasExperimentBudgetGuard | None = None
    cancelled: bool = False
    _root_executions: int = 0
    _tokens: float | None = None
    _monetary: float | None = None
    _money_parts: list[float] = field(default_factory=list)
    _accounting_complete: bool = True
    _reconciliation_pending: bool = False
    _last_admitted_run_budget: RunBudget | None = None
    _dispatched: int = 0
    _observed_tokens: float | None = None
    _observed_monetary: float | None = None
    _tokens_unknown: bool = False
    _monetary_unknown: bool = False
    _ledger_error: str | None = None
    _model_calls_charged: bool = False
    _model_call_monetary_unknown: bool = False

    def request_cancel(self) -> None:
        self.cancelled = True

    @property
    def root_executions_consumed(self) -> int:
        return self._root_executions

    @property
    def accounting_reconciled(self) -> bool:
        return self._accounting_complete and not self._reconciliation_pending

    @property
    def ledger_error(self) -> str | None:
        """Exception type name of a failed canonical ledger consume, if any."""
        return self._ledger_error

    @property
    def admitted_run_budget(self) -> RunBudget:
        if self._last_admitted_run_budget is None:
            msg = "root execution was not admitted"
            raise RuntimeError(msg)
        return self._last_admitted_run_budget

    def _aggregate_limits(self) -> tuple[float, float, int, datetime]:
        limits = self.objective.aggregate_limits
        return (
            limits.aggregate_token_allowance,
            limits.aggregate_monetary_allowance,
            limits.max_root_executions,
            limits.deadline_at,
        )

    def admit_search_root(
        self,
        *,
        search_run_id: str,
        candidate_id: str = "baseline",
        now: datetime | None = None,
    ) -> tuple[SearchAdmissionOutcome, AdasW1LabStopEvidence | None]:
        instant = now or datetime.now(UTC)
        scope = self.objective
        if self.cancelled:
            return SearchAdmissionOutcome.REJECTED_CANCELLED, _stop(
                kind=AdasW1LabStopKind.POST_GATE_ADMISSION_REJECTION,
                detail="search cancelled",
                search_run_id=search_run_id,
                candidate_id=candidate_id,
                tenant_id=scope.tenant_id,
                workspace_id=scope.workspace_id,
            )
        token_cap, monetary_cap, root_cap, deadline = self._aggregate_limits()
        if instant > deadline:
            return SearchAdmissionOutcome.REJECTED_DEADLINE, _stop(
                kind=AdasW1LabStopKind.POST_GATE_ADMISSION_REJECTION,
                detail="deadline exceeded",
                search_run_id=search_run_id,
                candidate_id=candidate_id,
                tenant_id=scope.tenant_id,
                workspace_id=scope.workspace_id,
            )
        # An unpriced model call leaves money unknown: with a monetary allowance, nothing is admitted.
        if self._reconciliation_pending or not self._accounting_complete or self._model_call_monetary_unknown:
            return SearchAdmissionOutcome.REJECTED_UNKNOWN_ACCOUNTING, _stop(
                kind=AdasW1LabStopKind.POST_GATE_ADMISSION_REJECTION,
                detail="previous execution accounting incomplete",
                search_run_id=search_run_id,
                candidate_id=candidate_id,
                tenant_id=scope.tenant_id,
                workspace_id=scope.workspace_id,
            )
        if self._root_executions >= root_cap:
            return SearchAdmissionOutcome.REJECTED_BUDGET, _stop(
                kind=AdasW1LabStopKind.POST_GATE_ADMISSION_REJECTION,
                detail="root execution budget exhausted",
                search_run_id=search_run_id,
                candidate_id=candidate_id,
                tenant_id=scope.tenant_id,
                workspace_id=scope.workspace_id,
            )
        consumed_tokens = self._tokens or 0.0
        consumed_monetary = self._monetary or 0.0
        if consumed_tokens >= token_cap or consumed_monetary >= monetary_cap:
            return SearchAdmissionOutcome.REJECTED_BUDGET, _stop(
                kind=AdasW1LabStopKind.POST_GATE_ADMISSION_REJECTION,
                detail="aggregate budget exhausted",
                search_run_id=search_run_id,
                candidate_id=candidate_id,
                tenant_id=scope.tenant_id,
                workspace_id=scope.workspace_id,
            )
        token_room = token_cap - consumed_tokens
        wall_seconds: float | None = None
        if self.aggregate_guard is not None:
            verdict = self.aggregate_guard.check(
                requested=AdasExperimentScope.from_envelope(scope.envelope),
                now=instant,
                local_executions=self._root_executions,
                local_tokens=consumed_tokens,
                local_monetary=consumed_monetary,
            )
            if verdict.remaining is None:
                refusal = verdict.refusal or AdasBudgetRefusal.ACCOUNTING_UNKNOWN
                return _GUARD_ADMISSION.get(refusal, SearchAdmissionOutcome.REJECTED_BUDGET), _stop(
                    kind=AdasW1LabStopKind.POST_GATE_ADMISSION_REJECTION,
                    detail=refusal.value,
                    search_run_id=search_run_id,
                    candidate_id=candidate_id,
                    tenant_id=scope.tenant_id,
                    workspace_id=scope.workspace_id,
                )
            token_room = min(token_room, verdict.remaining.tokens)
            wall_seconds = min(verdict.remaining.seconds, (deadline - instant).total_seconds())
        remaining = RunBudget(
            max_total_tokens=max(0, int(token_room)),
        )
        try:
            available = self.ledger.snapshot_root_available()
        except Exception:
            return SearchAdmissionOutcome.REJECTED_UNKNOWN_ACCOUNTING, _stop(
                kind=AdasW1LabStopKind.POST_GATE_ADMISSION_REJECTION,
                detail="ledger unavailable",
                search_run_id=search_run_id,
                candidate_id=candidate_id,
                tenant_id=scope.tenant_id,
                workspace_id=scope.workspace_id,
            )
        admitted = _derive_admitted_run_budget(remaining, available)
        if admitted.max_total_tokens is not None and admitted.max_total_tokens < 1:
            return SearchAdmissionOutcome.REJECTED_BUDGET, _stop(
                kind=AdasW1LabStopKind.POST_GATE_ADMISSION_REJECTION,
                detail="canonical admission rejected",
                search_run_id=search_run_id,
                candidate_id=candidate_id,
                tenant_id=scope.tenant_id,
                workspace_id=scope.workspace_id,
            )
        if wall_seconds is not None:
            admitted = replace(admitted, max_wall_time_seconds=wall_seconds)
        self._last_admitted_run_budget = admitted
        return SearchAdmissionOutcome.ADMITTED, None

    def mark_dispatched(self) -> None:
        self._dispatched += 1
        self._reconciliation_pending = True
        self._last_admitted_run_budget = None

    def reconcile_execution(
        self,
        *,
        tokens: float | None,
        monetary: float | None,
        execution_id: str,
    ) -> ResourceAccountingEvidence:
        self._observe(tokens=tokens, monetary=monetary)
        if tokens is None or monetary is None:
            return self._unreconciled_evidence()
        amounts = BudgetUsageTotals(total_tokens=int(tokens))
        try:
            # The search policy owns the root execution: register it in the Run pool before consuming.
            participant = validate_execution_id(execution_id)
            self.ledger.ensure_shared_participant(participant, parent_execution_id=ROOT_BUDGET_POOL_PARENT)
            self.ledger.consume_budget(participant, amounts)
        except Exception as exc:
            self._ledger_error = type(exc).__name__
            return self._unreconciled_evidence()
        self._tokens = (self._tokens or 0.0) + tokens
        self._add_money(monetary)
        self._root_executions += 1
        self._reconciliation_pending = False
        self._accounting_complete = True
        return self.evidence()

    def _add_money(self, monetary: float) -> None:
        # fsum, as the accounting authority sums: a running total could read above it by one ulp.
        self._money_parts.append(monetary)
        self._monetary = math.fsum(self._money_parts)

    @property
    def model_calls_charged(self) -> bool:
        return self._model_calls_charged

    def charge_model_call(self, *, tokens: float, monetary: float | None) -> None:
        """Charge a proposal or assessment model call to the per-run accounting.

        Used when no owner accounting records it. ``monetary=None`` is an unpriced call: the run's
        monetary consumption then stays unknown, never zero.
        """
        self._tokens = (self._tokens or 0.0) + tokens
        if monetary is None:
            self._model_call_monetary_unknown = True
        else:
            self._add_money(monetary)
        self._model_calls_charged = True

    def evidence(self) -> ResourceAccountingEvidence:
        return ResourceAccountingEvidence(
            tokens_consumed=self._tokens,
            monetary_consumed=None if self._model_call_monetary_unknown else self._monetary,
            root_executions_consumed=self._root_executions,
        )

    def record_unattributed_dispatch(
        self,
        *,
        tokens: float | None,
        monetary: float | None,
    ) -> ResourceAccountingEvidence:
        """Account a dispatched root that has no execution id to reconcile against."""
        self._observe(tokens=tokens, monetary=monetary)
        return self._unreconciled_evidence()

    def _observe(self, *, tokens: float | None, monetary: float | None) -> None:
        """Track search-wide observations; a metric unknown on any arm stays unknown."""
        if tokens is None:
            self._tokens_unknown = True
        else:
            self._observed_tokens = (self._observed_tokens or 0.0) + tokens
        if monetary is None:
            self._monetary_unknown = True
        else:
            self._observed_monetary = (self._observed_monetary or 0.0) + monetary

    def _unreconciled_evidence(self) -> ResourceAccountingEvidence:
        """Block further admission and report observations over every dispatched root."""
        self._accounting_complete = False
        self._reconciliation_pending = True
        return ResourceAccountingEvidence(
            tokens_consumed=None if self._tokens_unknown else self._observed_tokens,
            monetary_consumed=None if self._monetary_unknown else self._observed_monetary,
            root_executions_consumed=self._dispatched,
        )


def _derive_admitted_run_budget(remaining: RunBudget, available: RunBudget) -> RunBudget:
    remain_tokens = remaining.max_total_tokens
    available_tokens = available.max_total_tokens
    if remain_tokens is not None and available_tokens is not None:
        return RunBudget(max_total_tokens=min(remain_tokens, available_tokens))
    if remain_tokens is not None:
        return RunBudget(max_total_tokens=remain_tokens)
    if available_tokens is not None:
        return RunBudget(max_total_tokens=available_tokens)
    return RunBudget()


def _stop(
    *,
    kind: AdasW1LabStopKind,
    detail: str,
    search_run_id: str,
    candidate_id: str,
    tenant_id: str,
    workspace_id: str,
) -> AdasW1LabStopEvidence:
    return AdasW1LabStopEvidence(
        kind=kind,
        candidate_id=candidate_id,
        search_run_id=search_run_id,
        tenant_id=tenant_id,
        workspace_id=workspace_id,
        detail=detail,
        structured_stop_reason=StructuredSearchStopReason(reason_code=kind.value, detail=detail),
    )
