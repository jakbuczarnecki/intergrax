# © Artur Czarnecki. All rights reserved.

"""Counting for the load case on the product RabbitMQWorker (pure, no broker)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

#: One delivery as logged by a worker: task id, the broker's redelivered flag, worker number.
Delivery = tuple[str, bool, int]


@dataclass(frozen=True, slots=True)
class WorkerLoadAccounting:
    submitted: int
    succeeded: int
    failed: int
    without_terminal: tuple[str, ...]
    never_delivered: tuple[str, ...]
    #: Deliveries the broker marked as redelivered.
    redeliveries: int
    #: Deliveries beyond the first of a task.
    extra_deliveries: int
    worker_ids: tuple[int, ...]


def account_worker_load(
    *,
    task_ids: Sequence[str],
    statuses: Mapping[str, str | None],
    deliveries: Sequence[Delivery],
) -> WorkerLoadAccounting:
    """``statuses`` holds the stored terminal status of a task, or None when it has none."""
    submitted = set(task_ids)
    delivered = {task_id for task_id, _, _ in deliveries}
    return WorkerLoadAccounting(
        submitted=len(submitted),
        succeeded=sum(1 for t in submitted if statuses.get(t) == "succeeded"),
        failed=sum(1 for t in submitted if statuses.get(t) == "failed"),
        without_terminal=tuple(sorted(t for t in submitted if statuses.get(t) not in ("succeeded", "failed"))),
        never_delivered=tuple(sorted(submitted - delivered)),
        redeliveries=sum(1 for _, redelivered, _ in deliveries if redelivered),
        extra_deliveries=len(deliveries) - len(delivered),
        worker_ids=tuple(sorted({worker for _, _, worker in deliveries})),
    )


def load_violations(accounting: WorkerLoadAccounting, *, min_tasks: int, min_processes: int) -> tuple[str, ...]:
    """Every task ends in one terminal status; a failed task is terminal and is reported, not a violation."""
    found: list[str] = []
    if accounting.without_terminal:
        found.append(f"{len(accounting.without_terminal)} tasks without a terminal status")
    if accounting.submitted < min_tasks:
        found.append(f"submitted {accounting.submitted}, at least {min_tasks} required")
    if len(accounting.worker_ids) < min_processes:
        found.append(f"worker processes {len(accounting.worker_ids)}, at least {min_processes} required")
    if accounting.never_delivered:
        found.append(f"{len(accounting.never_delivered)} tasks never delivered")
    if not accounting.redeliveries:
        found.append("no redelivery observed although a worker was killed")
    return tuple(found)
