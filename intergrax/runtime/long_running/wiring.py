# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Shared long-running scheduler wiring for Tier-3 application factories (B.05)."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from intergrax.runtime.execution.execution_terminal.service import ExecutionTerminalService
from intergrax.runtime.execution.host_task import HostTaskExecutionPort
from intergrax.runtime.long_running.notification import NotificationAdapter
from intergrax.runtime.long_running.persistence_contract import TaskCheckpointPersistence
from intergrax.runtime.long_running.recurrence import (
    RecurrenceError,
    RecurrenceMaterializer,
    RecurrenceRule,
    RecurrenceStartResult,
)
from intergrax.runtime.long_running.scheduled_resume import ScheduledResume
from intergrax.runtime.long_running.scheduler import (
    DEFAULT_SCHEDULER_POLL_SECONDS,
    ENV_SCHEDULER_POLL_SECONDS,
    HostTaskResumeExecutor,
    LongRunningScheduler,
)
from intergrax.runtime.long_running.uncertain_reconciler import (
    ExecutionTerminalEvidence,
    StartedMarkerSource,
    UncertainReconciler,
    UncertainScheduleSource,
    attempts_from_started_marker,
)
from intergrax.runtime.task.task import Task

TaskEnricher = Callable[[Task], Task]


@dataclass(frozen=True)
class LongRunningSchedulerWiring:
    """In-process scheduler bound to checkpoint store + host task resume executor."""

    scheduler: LongRunningScheduler
    recurrence_starts: tuple[tuple[str, str, RecurrenceStartResult], ...] = ()


def _poll_interval_seconds(explicit: float | None) -> float:
    if explicit is not None:
        return explicit
    raw = os.getenv(ENV_SCHEDULER_POLL_SECONDS, "").strip()
    if raw:
        try:
            return float(raw)
        except ValueError:
            pass
    return DEFAULT_SCHEDULER_POLL_SECONDS


def started_marker_attempt_counter(store: StartedMarkerSource) -> Callable[[ScheduledResume], int | None]:
    """Attempt counter over the durable started marker of the schedule row (PDC-D7-R015).

    Marker never written (row predates it) or unreadable: ``None``; nothing started: 0; else the number of
    started fences (a start at the current fence is at least 1). Read failures propagate to the evidence
    adapter, which turns them into ``None`` (fail closed).
    """

    def count(entry: ScheduledResume) -> int | None:
        return attempts_from_started_marker(store.read_started_marker(entry.schedule_id), fence=entry.fence)

    return count


def wire_long_running_scheduler_with_host_execution(
    *,
    checkpoint_store: TaskCheckpointPersistence,
    host_execution: HostTaskExecutionPort,
    execution_terminal: ExecutionTerminalService | None = None,
    task_enricher: TaskEnricher | None = None,
    notification_adapter: NotificationAdapter | None = None,
    poll_interval_seconds: float | None = None,
    enabled: bool = True,
    recurrence_rules: Sequence[RecurrenceRule] = (),
    attempt_counter: Callable[[str, str], int | None] | None = None,
    host_tenant_id: str | None = None,
) -> LongRunningSchedulerWiring | None:
    """Build scheduler wired to canonical host task execution.

    ``recurrence_rules`` (already validated) start their chains on the scheduler
    ledger and enable successor materialization; empty keeps one-shot behaviour.
    Configured rules with a disabled scheduler fail closed.

    PDC-D7-R015: when the checkpoint store is an ``UncertainScheduleSource`` and a terminal service is given,
    an ``UncertainReconciler`` over ``ExecutionTerminalEvidence`` is composed. Without ``attempt_counter``
    attempts are read from the store's durable started marker when it has one; otherwise they are not observable
    and every UNCERTAIN row stays UNPROVEN (fail closed, never redriven).

    ``host_tenant_id`` is the tenant the host execution is bound to: the scheduler and the reconciler then act
    only on rows of that tenant, and a recurrence rule of another tenant fails closed. Unset: no restriction.
    """
    rules = tuple(recurrence_rules)
    if not enabled:
        if rules:
            raise RecurrenceError("recurrence rules are configured but the long-running scheduler is disabled")
        return None
    tenant_id = (host_tenant_id or "").strip() or None
    if tenant_id is not None:
        foreign = [rule.rule_id for rule in rules if rule.tenant_id.strip() != tenant_id]
        if foreign:
            raise RecurrenceError(f"recurrence rules name a tenant this host does not serve: {', '.join(foreign)}")
    recurrence = RecurrenceMaterializer(checkpoint_store) if rules else None
    schedule_counter = (
        started_marker_attempt_counter(checkpoint_store)
        if attempt_counter is None and isinstance(checkpoint_store, StartedMarkerSource)
        else None
    )
    reconciler = (
        UncertainReconciler(
            checkpoint_store,
            ExecutionTerminalEvidence(
                execution_terminal,
                attempt_counter=attempt_counter,
                schedule_attempt_counter=schedule_counter,
            ),
            tenant_id=tenant_id,
        )
        if execution_terminal is not None and isinstance(checkpoint_store, UncertainScheduleSource)
        else None
    )
    scheduler = LongRunningScheduler(
        checkpoint_store,
        HostTaskResumeExecutor(host_execution, task_enricher=task_enricher),
        schedule_store=checkpoint_store,
        ledger=checkpoint_store,
        notification_adapter=notification_adapter,
        poll_interval_seconds=_poll_interval_seconds(poll_interval_seconds),
        execution_terminal=execution_terminal,
        recurrence=recurrence,
        uncertain_reconciler=reconciler,
        host_tenant_id=tenant_id,
    )
    starts: list[tuple[str, str, RecurrenceStartResult]] = []
    if recurrence is not None:
        for rule in rules:
            starts.append((rule.tenant_id, rule.rule_id, recurrence.start_checked(rule)))
    return LongRunningSchedulerWiring(scheduler=scheduler, recurrence_starts=tuple(starts))
