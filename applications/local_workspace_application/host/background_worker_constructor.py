# © Artur Czarnecki. All rights reserved.

"""Typed background worker construction seam for LKW product composition."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from intergrax.contracts.idempotency_store import IdempotencyStore
from intergrax.contracts.task_artifacts import ARTIFACT_RETENTION_SWEEP_TASK_NAME
from intergrax.distributed.contracts.kv_store import DistributedKVStore
from intergrax.integrations.providers.message_bus.kafka.bundle import KafkaTenantCoverage, create_kafka_worker
from intergrax.queueing.worker.registry import TaskExecutionRegistry
from intergrax.runtime.observability.causal_evidence_persistence import CausalEvidencePersistence


@runtime_checkable
class BlockingBackgroundWorker(Protocol):
    def start(self) -> None: ...


class BackgroundWorkerConstructor(Protocol):
    def __call__(
        self,
        *,
        kv_store: DistributedKVStore,
        execution_registry: TaskExecutionRegistry,
        idempotency_store: IdempotencyStore | None,
        causal_evidence_persistence: CausalEvidencePersistence,
        tenant_coverage: KafkaTenantCoverage | None = None,
    ) -> BlockingBackgroundWorker: ...


def worker_tenant_coverage(host_tenant_id: str, tenant_ids: tuple[str, ...]) -> KafkaTenantCoverage:
    """
    The worker runs the host tenant's tasks and, for the other covered tenants, their retention sweep.

    Refusals are kept by the host tenant.
    """
    return KafkaTenantCoverage(
        host_tenant_id=host_tenant_id,
        tenant_ids=frozenset(tenant_ids),
        foreign_tenant_task_names=frozenset({ARTIFACT_RETENTION_SWEEP_TASK_NAME}),
    )


def create_default_background_worker(
    *,
    kv_store: DistributedKVStore,
    execution_registry: TaskExecutionRegistry,
    idempotency_store: IdempotencyStore | None,
    causal_evidence_persistence: CausalEvidencePersistence,
    tenant_coverage: KafkaTenantCoverage | None = None,
    topic: str | None = None,
    consumer_group: str | None = None,
) -> BlockingBackgroundWorker:
    """The factory binds ``topic``, ``consumer_group`` and ``tenant_coverage`` to its host."""
    worker = create_kafka_worker(
        kv_store=kv_store,
        execution_registry=execution_registry,
        idempotency_store=idempotency_store,
        causal_evidence_persistence=causal_evidence_persistence,
        topic=topic,
        consumer_group=consumer_group,
        tenant_coverage=tenant_coverage,
    )
    if not isinstance(worker, BlockingBackgroundWorker):
        raise TypeError("create_kafka_worker returned an invalid worker type")
    return worker
