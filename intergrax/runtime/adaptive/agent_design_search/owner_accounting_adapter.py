# © Artur Czarnecki. All rights reserved.

"""ADAS consumption adapter over the Execution-owned aggregate accounting port (AHS-XP-02).

It holds no ledger: every call is delegated to the owner port, which keeps the canonical
records. It satisfies ``AdasReservingAccountingPort`` so the budget guard and trial runner use
the owner's accounting; ``SQLiteAdasAggregateAccounting`` is demoted to a cache.
"""

from __future__ import annotations

from datetime import datetime

from intergrax.runtime.adaptive.agent_design_search.experiment_budget import (
    AdasAggregateUsage,
    AdasBudgetRefusal,
    AdasExperimentLimits,
    AdasExperimentScope,
    AdasReservationRecord,
)
from intergrax.runtime.adaptive.agent_design_search.sqlite_aggregate_accounting import (
    AdasAccountingError,
    AdasAccountingRefused,
)
from intergrax.runtime.execution.budget.aggregate_accounting import (
    AccountingLimits,
    AccountingRefusal,
    AccountingScope,
    AggregateAccountingError,
    AggregateAccountingPort,
    AggregateAccountingRefused,
    AggregateVerification,
    ConsumptionKind,
    ExecutionAggregateAccounting,
    ModelUsage,
)

_REFUSALS = {
    AccountingRefusal.UNAVAILABLE: AdasBudgetRefusal.ACCOUNTING_UNAVAILABLE,
    AccountingRefusal.UNKNOWN: AdasBudgetRefusal.ACCOUNTING_UNKNOWN,
    AccountingRefusal.DEADLINE_EXCEEDED: AdasBudgetRefusal.DEADLINE_EXCEEDED,
    AccountingRefusal.EXECUTIONS_EXHAUSTED: AdasBudgetRefusal.EXECUTIONS_EXHAUSTED,
    AccountingRefusal.TOKENS_EXHAUSTED: AdasBudgetRefusal.TOKENS_EXHAUSTED,
    AccountingRefusal.COST_EXHAUSTED: AdasBudgetRefusal.COST_EXHAUSTED,
    AccountingRefusal.CANDIDATES_EXHAUSTED: AdasBudgetRefusal.CANDIDATES_EXHAUSTED,
}


def _owner_scope(scope: AdasExperimentScope) -> AccountingScope:
    try:
        return AccountingScope(scope.tenant_id, scope.workspace_id, scope.accepted_scope_ref)
    except AggregateAccountingError as exc:
        raise AdasAccountingError(str(exc)) from exc


class OwnerAggregateAccountingAdapter:
    """``AdasReservingAccountingPort`` backed by the owner's aggregate accounting."""

    @property
    def is_durable(self) -> bool:
        return isinstance(self._owner, ExecutionAggregateAccounting) and self._owner.is_durable

    def __init__(self, owner: AggregateAccountingPort) -> None:
        self._owner = owner
        # Used only for an owner without a record view: what this adapter bound itself.
        self._bound: dict[AdasExperimentScope, AdasExperimentLimits] = {}

    def open_scope(self, scope: AdasExperimentScope, limits: AdasExperimentLimits) -> None:
        try:
            self._owner.open_scope(
                _owner_scope(scope),
                AccountingLimits(
                    max_executions=limits.max_executions,
                    token_allowance=limits.token_allowance,
                    monetary_allowance=limits.monetary_allowance,
                    deadline_at=limits.deadline_at,
                ),
            )
            self._bound[scope] = limits
        except AggregateAccountingError as exc:
            raise AdasAccountingError(str(exc)) from exc

    def reserve(
        self,
        scope: AdasExperimentScope,
        execution_id: str,
        *,
        tokens: float,
        monetary: float,
        now: datetime,
    ) -> None:
        try:
            self._owner.reserve(_owner_scope(scope), execution_id, tokens=tokens, monetary=monetary, now=now)
        except AggregateAccountingRefused as exc:
            raise AdasAccountingRefused(_REFUSALS[exc.refusal]) from exc
        except AggregateAccountingError as exc:
            raise AdasAccountingError(str(exc)) from exc

    def _candidate_owner(self) -> ExecutionAggregateAccounting:
        """The candidate count is kept by the owner store itself; an owner without it is unknown."""
        if not isinstance(self._owner, ExecutionAggregateAccounting):
            raise AdasAccountingError("owner accounting keeps no candidate limit")
        return self._owner

    def bind_candidate_limit(self, scope: AdasExperimentScope, max_candidates: int) -> None:
        """Bind the durable candidate limit of the scope in the owner's event log, once."""
        try:
            self._candidate_owner().bind_candidate_limit(_owner_scope(scope), max_candidates)
        except AggregateAccountingRefused as exc:
            raise AdasAccountingRefused(_REFUSALS[exc.refusal]) from exc
        except AggregateAccountingError as exc:
            raise AdasAccountingError(str(exc)) from exc

    def reserve_candidate(
        self,
        scope: AdasExperimentScope,
        execution_id: str,
        *,
        tokens: float,
        monetary: float,
        now: datetime,
    ) -> None:
        """``reserve`` plus one candidate slot, decided by the owner in one locked step."""
        try:
            self._candidate_owner().reserve_candidate(
                _owner_scope(scope), execution_id, tokens=tokens, monetary=monetary, now=now
            )
        except AggregateAccountingRefused as exc:
            raise AdasAccountingRefused(_REFUSALS[exc.refusal]) from exc
        except AggregateAccountingError as exc:
            raise AdasAccountingError(str(exc)) from exc

    def read_candidates(self, scope: AdasExperimentScope) -> int | None:
        return self._candidate_owner().read_candidates(_owner_scope(scope))

    def settle(
        self,
        scope: AdasExperimentScope,
        execution_id: str,
        *,
        tokens: float | None,
        monetary: float | None,
        usages: tuple[ModelUsage, ...] | None = None,
        wall_seconds: float | None = None,
        parallel_work: int | None = None,
    ) -> None:
        """Reconcile through the owner, from per-model usages when given.

        Without ``usages`` the reported totals are reconciled as the execution owner's own;
        an unknown total leaves the arm unknown and blocks further admission. ``wall_seconds`` and
        ``parallel_work`` default to ``None`` (not measured, never 0 or 1): the arm stays unknown. The
        defaults only keep the method assignable to the consumer's budget port.
        """
        try:
            if usages is None:
                self._owner.reconcile_reported(
                    _owner_scope(scope),
                    execution_id,
                    tokens,
                    monetary,
                    wall_seconds=wall_seconds,
                    parallel_work=parallel_work,
                )
                return
            self._owner.reconcile(
                _owner_scope(scope),
                execution_id,
                usages,
                wall_seconds=wall_seconds,
                parallel_work=parallel_work,
            )
        except AggregateAccountingError as exc:
            raise AdasAccountingError(str(exc)) from exc

    def settle_from_execution(
        self,
        scope: AdasExperimentScope,
        reservation_id: str,
        execution_id: str,
        *,
        reported_tokens: float | None,
        wall_seconds: float | None,
        parallel_work: int | None,
    ) -> None:
        """Reconcile an arm from the canonical execution records of ``execution_id``.

        The tokens and cost the owner records are re-read from the execution's usage records and
        the price source; the totals the arm reported are only a cross-check. ``wall_seconds`` and
        ``parallel_work`` are the consumer's measurements; ``None`` means not measurable and the
        owner leaves the arm unknown.
        """
        try:
            self._owner.reconcile_from_execution(
                _owner_scope(scope),
                reservation_id,
                execution_id,
                reported_tokens,
                wall_seconds=wall_seconds,
                parallel_work=parallel_work,
            )
        except AggregateAccountingError as exc:
            raise AdasAccountingError(str(exc)) from exc

    def verify(self, scope: AdasExperimentScope) -> AggregateVerification:
        """Aggregate versus totals re-derived from canonical execution records."""
        return self._owner.verify(_owner_scope(scope))

    def reserve_model_call(
        self,
        scope: AdasExperimentScope,
        call_id: str,
        kind: ConsumptionKind,
        *,
        tokens: float,
        monetary: float,
        now: datetime,
    ) -> None:
        """Reserve one model call in the owner; ``record_model_call`` with the same id settles it."""
        try:
            self._owner.reserve_model_call(
                _owner_scope(scope), call_id, kind, tokens=tokens, monetary=monetary, now=now
            )
        except AggregateAccountingRefused as exc:
            raise AdasAccountingRefused(_REFUSALS[exc.refusal]) from exc
        except AggregateAccountingError as exc:
            raise AdasAccountingError(str(exc)) from exc

    def record_model_call(
        self,
        scope: AdasExperimentScope,
        call_id: str,
        kind: ConsumptionKind,
        usages: tuple[ModelUsage, ...],
        *,
        wall_seconds: float | None,
    ) -> None:
        """Proposal, diagnosis and assessment calls enter the owner's aggregate.

        ``wall_seconds`` is the measured duration of the calls; ``None`` is recorded as unknown.
        """
        try:
            self._owner.record_model_call(_owner_scope(scope), call_id, kind, usages, wall_seconds=wall_seconds)
        except AggregateAccountingError as exc:
            raise AdasAccountingError(str(exc)) from exc

    def read_usage(self, scope: AdasExperimentScope) -> AdasAggregateUsage:
        usage = self._owner.read_usage(_owner_scope(scope))
        return AdasAggregateUsage(usage.executions, usage.tokens, usage.monetary)

    def read_records(self, scope: AdasExperimentScope) -> tuple[AdasReservationRecord, ...] | None:
        """The owner's consumption of the scope; ``None`` without a record view.

        Every arm reservation is listed, so an arm in flight counts as reserved and an arm left
        unknown reads with unknown amounts. Model calls (proposal, diagnosis, assessment) follow
        as non-arm entries, open reservations included: they consume the envelope but are not
        executions.
        """
        if not isinstance(self._owner, ExecutionAggregateAccounting):
            return None
        owner_scope = _owner_scope(scope)
        if self._owner.read_usage(owner_scope).executions is None:
            return None
        records = self._owner.records(owner_scope)
        arms = {item.record_id: item for item in records if item.kind is ConsumptionKind.ARM_EXECUTION}
        entries: list[AdasReservationRecord] = []
        for view in self._owner.reservations(owner_scope):
            record = arms.get(view.reservation_id)
            entries.append(
                AdasReservationRecord(
                    execution_id=view.reservation_id,
                    reserved_tokens=view.tokens,
                    reserved_monetary=view.monetary,
                    settled=view.reconciled or view.unknown,
                    actual_tokens=None if record is None else record.tokens,
                    actual_monetary=None if record is None else record.monetary,
                    candidate=view.candidate,
                )
            )
        entries.extend(
            AdasReservationRecord(
                execution_id=record.record_id,
                reserved_tokens=0.0,
                reserved_monetary=0.0,
                settled=True,
                actual_tokens=record.tokens,
                actual_monetary=record.monetary,
                arm=False,
            )
            for record in records
            if record.kind is not ConsumptionKind.ARM_EXECUTION
        )
        entries.extend(
            AdasReservationRecord(
                execution_id=call.call_id,
                reserved_tokens=call.tokens,
                reserved_monetary=call.monetary,
                settled=call.unknown,
                actual_tokens=None,
                actual_monetary=None,
                arm=False,
            )
            for call in self._owner.model_reservations(owner_scope)
        )
        return tuple(entries)

    def read_limits(self, scope: AdasExperimentScope) -> AdasExperimentLimits | None:
        """The limits the owner holds for the scope, so they survive a restart."""
        if isinstance(self._owner, ExecutionAggregateAccounting):
            return self._owner.limits(_owner_scope(scope))
        return self._bound.get(scope)
