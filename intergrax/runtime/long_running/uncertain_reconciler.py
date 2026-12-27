# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Reconciler for UNCERTAIN scheduled resumes (PDC-D7-R015).

A lease-expired ``RUNNING`` schedule and a quarantined malformed ``PENDING`` row end as ``UNCERTAIN``:
nobody knows whether the resume executed. A lease-expired ledger action ends ``UNCERTAIN`` only when its
own key is claimed again; until then it stays ``started``. This module decides, per entry and from existing
authorities only, what is proven:

- ``EXECUTION_PROVEN``: the terminal authority holds a terminal record for the task. The row is
  closed; it is never redriven.
- ``NOT_STARTED_PROVEN``: no attempt and no terminal record exist. The row may be redriven once.
- ``UNPROVEN``: evidence is missing or contradictory. The row stays ``UNCERTAIN`` and the recorded
  result says so; an operator decides. This is the fail-closed default.

Every entry also gets a double-execution check from the observed attempt count (at most one).
The resolve is a fenced transition of the source, so a second pass over the same row finds it
already resolved and records nothing for it.

Liveness: each entry is reconciled in isolation (a failing read or resolve is recorded with
``failed=True`` and the pass goes on; a failed entry is tried again on the next pass). An entry
recorded ``UNPROVEN`` is remembered with its fence for the life of the process and not recorded
again until its fence changes; the listing is widened by the remembered entries, so rows behind
them are still reached. The memory is process-local and pruned to the rows the source still lists.

Both durable schedule stores (``SQLiteTaskCheckpointStore``, ``PostgreSQLTaskCheckpointStore``) implement
``UncertainScheduleSource``: ``list_uncertain`` (optionally narrowed by ``tenant_id``; a malformed quarantined
row is skipped and left for an operator) and a fenced ``resolve_uncertain`` (status, fence and optional tenant
match, else ``False`` and nothing changes).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from intergrax.runtime.long_running.persistence_contract import require_tenant_filter
from intergrax.runtime.long_running.scheduled_resume import ScheduledResume

if TYPE_CHECKING:
    from collections.abc import Callable

    from intergrax.runtime.execution.execution_terminal.service import ExecutionTerminalService
    from intergrax.runtime.long_running.scheduler_claim import ScheduledResumeClaim

__all__ = [
    "ScheduleAttemptEvidence",
    "StartedMarker",
    "StartedMarkerSource",
    "attempts_from_started_marker",
    "UNCERTAIN_RECONCILED_LOG_CODE",
    "DoubleExecutionCheck",
    "ReconciliationRecord",
    "ExecutionTerminalEvidence",
    "UncertainExecutionEvidence",
    "UncertainOutcome",
    "UncertainReconciler",
    "UncertainScheduleSource",
]

logger = logging.getLogger(__name__)

UNCERTAIN_RECONCILED_LOG_CODE = "scheduled_resume_uncertain_reconciled"
DEFAULT_RECONCILE_BATCH_LIMIT = 100


class UncertainOutcome(StrEnum):
    EXECUTION_PROVEN = "execution_proven"
    NOT_STARTED_PROVEN = "not_started_proven"
    UNPROVEN = "unproven"


class DoubleExecutionCheck(StrEnum):
    AT_MOST_ONCE = "at_most_once"
    VIOLATED = "violated"
    NOT_OBSERVABLE = "not_observable"


@runtime_checkable
class UncertainScheduleSource(Protocol):
    """Schedule rows in ``UNCERTAIN`` and their fenced resolution."""

    def list_uncertain(self, limit: int, *, tenant_id: str | None = None) -> Sequence[ScheduledResume]:
        """At most ``limit`` rows whose status is ``UNCERTAIN``, in a stable order (oldest first)."""
        ...

    def resolve_uncertain(
        self,
        schedule_id: str,
        *,
        expected_fence: int,
        outcome: UncertainOutcome,
        tenant_id: str | None = None,
    ) -> bool:
        """Fenced transition out of ``UNCERTAIN``; False when the race was lost and nothing changed.

        ``EXECUTION_PROVEN`` closes the row as completed; ``NOT_STARTED_PROVEN`` returns it to
        ``PENDING`` for one redrive. ``UNPROVEN`` is never passed.
        """
        ...


@runtime_checkable
class UncertainExecutionEvidence(Protocol):
    """Reads over the existing terminal authority and attempt lifecycle; ``None`` means unavailable."""

    def terminal_record_present(self, *, tenant_id: str, task_id: str) -> bool | None: ...

    def attempts_observed(self, *, tenant_id: str, task_id: str) -> int | None: ...


@dataclass(frozen=True, slots=True)
class StartedMarker:
    """Durable "execution started" marker of one schedule row (PDC-D7-R015).

    ``started_count`` counts the fences whose execution was handed to the host (written, fenced, before
    the hand-off); ``started_fence`` is the latest of them (``None`` while none started).
    """

    started_fence: int | None
    started_count: int


@runtime_checkable
class StartedMarkerSource(Protocol):
    """Schedule store that records and reads the execution-started marker."""

    def mark_execution_started(self, claim: ScheduledResumeClaim) -> None:
        """Fenced conditional write before the host hand-off; ``StaleClaimError`` when the claim is not current."""
        ...

    def read_started_marker(self, schedule_id: str) -> StartedMarker | None:
        """The marker, or ``None`` when unknown (no row, or a row that predates the marker); a failed read raises."""
        ...


@runtime_checkable
class ScheduleAttemptEvidence(Protocol):
    """Attempt evidence for the specific schedule row (schedule_id and fence) being reconciled."""

    def attempts_observed_for_schedule(self, entry: ScheduledResume) -> int | None: ...


def attempts_from_started_marker(marker: StartedMarker | None, *, fence: int) -> int | None:
    """Attempts observed for a schedule row; ``None`` (unknown, fail closed) unless the marker is coherent.

    ``None`` marker: a row that predates the marker, never 0. A count of 0 proves nothing was handed to the
    host. Otherwise the count of started fences is returned, so more than one start stays detectable
    (``DoubleExecutionCheck.VIOLATED``); a start at an earlier fence keeps the count above zero, so such a
    row is never proven not started.
    """
    if marker is None:
        return None
    count, started = marker.started_count, marker.started_fence
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        return None
    if count == 0:
        return 0 if started is None else None
    if started is None or started < 0 or started > fence:
        return None
    return count


class ExecutionTerminalEvidence:
    """Product evidence over the execution terminal authority; fails closed.

    ``terminal_record_present`` reads the terminal service (a failing read is ``None``, never ``False``).
    ``attempts_observed`` needs an attempt authority; without an ``attempt_counter`` it is ``None``, so
    no entry can reach ``NOT_STARTED_PROVEN`` or ``EXECUTION_PROVEN`` and every entry stays ``UNPROVEN``.
    """

    def __init__(
        self,
        terminal: ExecutionTerminalService,
        *,
        attempt_counter: Callable[[str, str], int | None] | None = None,
        schedule_attempt_counter: Callable[[ScheduledResume], int | None] | None = None,
    ) -> None:
        self._terminal = terminal
        self._attempt_counter = attempt_counter
        self._schedule_attempt_counter = schedule_attempt_counter

    def terminal_record_present(self, *, tenant_id: str, task_id: str) -> bool | None:
        try:
            return self._terminal.get_terminal_record(tenant_id=tenant_id, task_id=task_id) is not None
        except Exception:
            logger.exception("%s terminal evidence read failed task_id=%s", UNCERTAIN_RECONCILED_LOG_CODE, task_id)
            return None

    def attempts_observed_for_schedule(self, entry: ScheduledResume) -> int | None:
        """Attempts for this schedule row (a task may own several rows); ``None`` when not observable."""
        if self._schedule_attempt_counter is None:
            return self.attempts_observed(tenant_id=entry.tenant_id, task_id=entry.task_id)
        try:
            return self._schedule_attempt_counter(entry)
        except Exception:
            logger.exception(
                "%s attempt evidence read failed schedule_id=%s", UNCERTAIN_RECONCILED_LOG_CODE, entry.schedule_id
            )
            return None

    def attempts_observed(self, *, tenant_id: str, task_id: str) -> int | None:
        if self._attempt_counter is None:
            return None
        try:
            return self._attempt_counter(tenant_id, task_id)
        except Exception:
            logger.exception("%s attempt evidence read failed task_id=%s", UNCERTAIN_RECONCILED_LOG_CODE, task_id)
            return None


@dataclass(frozen=True, slots=True)
class ReconciliationRecord:
    """Recorded result of one UNCERTAIN entry in one pass."""

    schedule_id: str
    tenant_id: str
    task_id: str
    outcome: UncertainOutcome
    resolve_applied: bool
    redrive_eligible: bool
    attempts_observed: int | None
    double_execution: DoubleExecutionCheck
    reconciled_at: datetime
    failed: bool = False


class UncertainReconciler:
    """Resolve UNCERTAIN schedules exactly once with a recorded double-execution check."""

    def __init__(
        self,
        source: UncertainScheduleSource,
        evidence: UncertainExecutionEvidence,
        *,
        batch_limit: int = DEFAULT_RECONCILE_BATCH_LIMIT,
        tenant_id: str | None = None,
    ) -> None:
        if batch_limit < 1:
            raise ValueError("batch_limit must be at least 1")
        self._source = source
        self._evidence = evidence
        self._batch_limit = batch_limit
        # A host bound to a tenant judges only that tenant's rows: its evidence says nothing about others.
        self._tenant_id = (tenant_id or "").strip() or None
        if self._tenant_id is not None:
            require_tenant_filter(source.list_uncertain, source.resolve_uncertain)
        # schedule_id -> fence of entries already recorded UNPROVEN (process-local, pruned per pass).
        self._recorded_unproven: dict[str, int] = {}

    def reconcile_once(self, now: datetime) -> tuple[ReconciliationRecord, ...]:
        listed = self._source.list_uncertain(self._batch_limit + len(self._recorded_unproven), **self._tenant_filter())
        if self._tenant_id is not None:
            listed = [entry for entry in listed if entry.tenant_id.strip() == self._tenant_id]
        listed_ids = {entry.schedule_id for entry in listed}
        self._recorded_unproven = {
            schedule_id: fence for schedule_id, fence in self._recorded_unproven.items() if schedule_id in listed_ids
        }
        records: list[ReconciliationRecord] = []
        for entry in listed:
            if len(records) >= self._batch_limit:
                break
            if self._recorded_unproven.get(entry.schedule_id) == entry.fence:
                continue
            record = self._reconcile_isolated(entry, now)
            records.append(record)
            if record.outcome is UncertainOutcome.UNPROVEN and not record.failed:
                self._recorded_unproven[entry.schedule_id] = entry.fence
            log = logger.error if record.failed else logger.warning
            log(
                "%s schedule_id=%s outcome=%s resolve_applied=%s attempts=%s double_execution=%s failed=%s",
                UNCERTAIN_RECONCILED_LOG_CODE,
                record.schedule_id,
                record.outcome.value,
                record.resolve_applied,
                record.attempts_observed,
                record.double_execution.value,
                record.failed,
            )
        return tuple(records)

    def _tenant_filter(self) -> dict[str, str]:
        return {} if self._tenant_id is None else {"tenant_id": self._tenant_id}

    def _reconcile_isolated(self, entry: ScheduledResume, now: datetime) -> ReconciliationRecord:
        """One entry; a failure is recorded (fail closed: UNPROVEN, nothing resolved) instead of raised."""
        try:
            return self._reconcile_entry(entry, now)
        except Exception:
            logger.exception(
                "%s schedule_id=%s reconciliation failed", UNCERTAIN_RECONCILED_LOG_CODE, entry.schedule_id
            )
            return ReconciliationRecord(
                schedule_id=entry.schedule_id,
                tenant_id=entry.tenant_id,
                task_id=entry.task_id,
                outcome=UncertainOutcome.UNPROVEN,
                resolve_applied=False,
                redrive_eligible=False,
                attempts_observed=None,
                double_execution=DoubleExecutionCheck.NOT_OBSERVABLE,
                reconciled_at=now,
                failed=True,
            )

    def _reconcile_entry(self, entry: ScheduledResume, now: datetime) -> ReconciliationRecord:
        terminal = self._evidence.terminal_record_present(tenant_id=entry.tenant_id, task_id=entry.task_id)
        if isinstance(self._evidence, ScheduleAttemptEvidence):
            attempts = self._evidence.attempts_observed_for_schedule(entry)
        else:
            attempts = self._evidence.attempts_observed(tenant_id=entry.tenant_id, task_id=entry.task_id)
        double_execution = _double_execution_check(attempts)
        outcome = _classify(terminal=terminal, attempts=attempts, double_execution=double_execution)
        applied = False
        if outcome is not UncertainOutcome.UNPROVEN:
            applied = self._source.resolve_uncertain(
                entry.schedule_id,
                expected_fence=entry.fence,
                outcome=outcome,
                **self._tenant_filter(),
            )
        return ReconciliationRecord(
            schedule_id=entry.schedule_id,
            tenant_id=entry.tenant_id,
            task_id=entry.task_id,
            outcome=outcome,
            resolve_applied=applied,
            redrive_eligible=applied and outcome is UncertainOutcome.NOT_STARTED_PROVEN,
            attempts_observed=attempts,
            double_execution=double_execution,
            reconciled_at=now,
        )


def _double_execution_check(attempts: int | None) -> DoubleExecutionCheck:
    if attempts is None:
        return DoubleExecutionCheck.NOT_OBSERVABLE
    if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 0:
        return DoubleExecutionCheck.NOT_OBSERVABLE
    if attempts > 1:
        return DoubleExecutionCheck.VIOLATED
    return DoubleExecutionCheck.AT_MOST_ONCE


def _classify(
    *,
    terminal: bool | None,
    attempts: int | None,
    double_execution: DoubleExecutionCheck,
) -> UncertainOutcome:
    """Fail closed: anything short of proof, and any observed double execution, stays UNPROVEN."""
    if double_execution is not DoubleExecutionCheck.AT_MOST_ONCE:
        return UncertainOutcome.UNPROVEN
    if terminal is True:
        return UncertainOutcome.EXECUTION_PROVEN
    if terminal is False and attempts == 0:
        return UncertainOutcome.NOT_STARTED_PROVEN
    return UncertainOutcome.UNPROVEN
