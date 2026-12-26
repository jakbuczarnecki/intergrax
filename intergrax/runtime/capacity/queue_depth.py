# © Artur Czarnecki. All rights reserved.

"""Queue depth signal provider (ECP-PROD.1)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from intergrax.distributed.contracts.kv_store import DistributedKVStore
from intergrax.queueing.contracts.task_queue import TaskStatus
from intergrax.queueing.task_index import load_task_index


def pending_queue_depth(
    kv_store: DistributedKVStore,
    tenant_id: str,
    *,
    provider: str,
) -> float:
    """Count pending tasks for a broker provider in the task index."""
    depth = 0
    for record in load_task_index(kv_store, tenant_id):
        if record.provider != provider:
            continue
        if record.status == TaskStatus.PENDING.value:
            depth += 1
    return float(depth)


def make_queue_depth_provider(
    kv_store: DistributedKVStore,
    tenant_id: str,
    *,
    provider: str,
) -> Callable[[], float]:
    """Factory for CapacitySignalCollector.queue_depth_provider."""

    def _provider() -> float:
        return pending_queue_depth(kv_store, tenant_id, provider=provider)

    return _provider


class ProcessLocalAdmissionQueue(Protocol):
    """Admission that reports how many callers it has queued in this process."""

    @property
    def waiting_count(self) -> int: ...


def make_process_local_admission_depth_provider(
    admission: ProcessLocalAdmissionQueue,
) -> Callable[[], float]:
    """Queue depth of one in-process admission line, not of a broker or a cluster."""

    def _provider() -> float:
        return float(admission.waiting_count)

    return _provider
