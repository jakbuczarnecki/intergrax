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
from intergrax.runtime.long_running.scheduler import (
    DEFAULT_SCHEDULER_POLL_SECONDS,
    ENV_SCHEDULER_POLL_SECONDS,
    HostTaskResumeExecutor,
    LongRunningScheduler,
)
from intergrax.runtime.long_running.uncertain_reconciler import (
    ExecutionTerminalEvidence,
    UncertainReconciler,
    UncertainScheduleSource,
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
) -> LongRunningSchedulerWiring | None:
    """Build scheduler wired to canonical host task execution.

    ``recurrence_rules`` (already validated) start their chains on the scheduler
    ledger and enable successor materialization; empty keeps one-shot behaviour.
    Configured rules with a disabled scheduler fail closed.

    PDC-D7-R015: when the checkpoint store is an ``UncertainScheduleSource`` and a terminal service is given,
    an ``UncertainReconciler`` over ``ExecutionTerminalEvidence`` is composed. Without ``attempt_counter``
    attempts are not observable and every UNCERTAIN row stays UNPROVEN (fail closed, never redriven).
    """
    rules = tuple(recurrence_rules)
    if not enabled:
        if rules:
            raise RecurrenceError("recurrence rules are configured but the long-running scheduler is disabled")
        return None
    recurrence = RecurrenceMaterializer(checkpoint_store) if rules else None
    reconciler = (
        UncertainReconciler(
            checkpoint_store,
            ExecutionTerminalEvidence(execution_terminal, attempt_counter=attempt_counter),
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
    )
    starts: list[tuple[str, str, RecurrenceStartResult]] = []
    if recurrence is not None:
        for rule in rules:
            starts.append((rule.tenant_id, rule.rule_id, recurrence.start_checked(rule)))
    return LongRunningSchedulerWiring(scheduler=scheduler, recurrence_starts=tuple(starts))
