# © Artur Czarnecki. All rights reserved.

"""Optional Celery-backed run dispatch for Tier-3 fastapi_core hosts (H-APP-WIRING.3)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from intergrax.applications._shared.production_queue_resolver import (
    ProductionQueueBackend,
    UnsupportedQueueBackendError,
    UnsupportedQueueBackendReason,
    broker_url_refused_in_strict_posture,
    production_queue_requires_worker,
    require_celery_broker_url_for_strict,
    resolve_celery_queue_env_config,
    resolve_production_queue_backend,
)
from intergrax.applications._shared.reliability_wiring import (
    assert_idempotency_store_satisfies_host_topology,
)
from intergrax.applications._shared.task_control_wiring import TaskEnricher
from intergrax.background_tasks.active_work import ActiveWorkSource
from intergrax.contracts.idempotency_store import IdempotencyStore
from intergrax.contracts.persistence_topology import PersistenceTopology
from intergrax.distributed.contracts.kv_store import DistributedKVStore, kv_store_survives_process_restart
from intergrax.fastapi_core.execution.adapters.adapter import ExecutionAdapter
from intergrax.fastapi_core.execution.adapters.in_flight_adapter import InFlightExecutionAdapter
from intergrax.fastapi_core.runs.default_service import DefaultRunService
from intergrax.integrations.contracts.document_store import ConditionalDocumentStore, DocumentStore
from intergrax.integrations.contracts.document_store_process_durability import (
    document_store_survives_process_restart,
)
from intergrax.runtime.agent_governance.audit import GovernanceAuditRecorder
from intergrax.runtime.execution.agent_runtime_context import ArtifactStore
from intergrax.runtime.execution.host_task import HostTaskExecutionPort
from intergrax.runtime.long_running.persistence_contract import TaskCheckpointPersistence
from intergrax.runtime.observability.causal_evidence_persistence import (
    CausalEvidencePersistence,
)
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead
from intergrax.runtime.task.host_task_execution_run_adapter import (
    HostTaskExecutionRunAdapter,
)
from intergrax.runtime.task.queued_host_task_execution_adapter import (
    QueuedHostTaskExecutionAdapter,
)
from intergrax.skills.execution_binding import SkillExecutionPinningStore
from intergrax.utils.attribute_access import optional


@dataclass(frozen=True, slots=True)
class QueueWorkerWiring:
    """Resolved queue worker stack for a product host."""

    execution_adapter: ExecutionAdapter
    celery_app: object | None = None
    worker_kind: str = "inline"
    active_work_sources: tuple[ActiveWorkSource, ...] = ()


def _closers(*clients: object) -> tuple[Callable[[], object], ...]:
    """``close`` of every client that has one, for release at adapter shutdown."""
    return tuple(close for client in clients if callable(close := optional(client, "close", None)))


def _with_active_work_gate(
    adapter: ExecutionAdapter,
    *,
    release: Sequence[Callable[[], object]] = (),
    **fields: object,
) -> QueueWorkerWiring:
    """Wire ``adapter`` behind the in-flight gate and register the gate as the active-work source."""
    gate = InFlightExecutionAdapter(adapter, release=release)
    return QueueWorkerWiring(execution_adapter=gate, active_work_sources=(gate,), **fields)  # type: ignore[arg-type]


def _assert_durable_task_store(document_store: DocumentStore) -> ConditionalDocumentStore:
    if not isinstance(document_store, ConditionalDocumentStore):
        raise UnsupportedQueueBackendError(
            UnsupportedQueueBackendReason.TASK_STORE_NOT_DURABLE,
            "out-of-process queue execution requires ConditionalDocumentStore with CAS",
        )
    if not document_store_survives_process_restart(document_store):
        raise UnsupportedQueueBackendError(
            UnsupportedQueueBackendReason.TASK_STORE_NOT_DURABLE,
            "out-of-process queue execution requires a document store that survives process restart",
        )
    return document_store


def _open_worker_idempotency_store(
    host_store: IdempotencyStore,
    opener: Callable[[], IdempotencyStore] | None,
) -> IdempotencyStore:
    """The worker's own client of the host ledger configuration, never the host's object."""
    if opener is not None:
        store = opener()
        if store is host_store:
            raise ValueError("worker_idempotency_store_opener must open a new client, not return the host store")
        return store
    from intergrax.runtime.persistence.sqlite_opens import open_idempotency_store_at
    from intergrax.runtime.tools.sqlite_idempotency_store import SQLiteIdempotencyStore

    if isinstance(host_store, SQLiteIdempotencyStore):
        return open_idempotency_store_at(Path(host_store._db_path))
    raise UnsupportedQueueBackendError(
        UnsupportedQueueBackendReason.TASK_STORE_NOT_DURABLE,
        "out-of-process queue execution cannot reopen this idempotency ledger in the worker; "
        "supply worker_idempotency_store_opener",
    )


def wire_optional_queue_execution(
    *,
    enabled: bool,
    host_execution: HostTaskExecutionPort,
    registry: AgentRegistryRead,
    run_service: DefaultRunService,
    task_enricher: TaskEnricher | None = None,
    wait_for_result: bool = True,
    app_name: str = "tier3_host_task_worker",
    queue_backend: ProductionQueueBackend | None = None,
    kv_store: DistributedKVStore | None = None,
    causal_evidence_persistence: CausalEvidencePersistence | None = None,
    document_store: DocumentStore | None = None,
    idempotency_store: IdempotencyStore | None = None,
    required_idempotency_persistence_topology: PersistenceTopology | None = None,
    orchestration_triggers: frozenset[str] = frozenset(),
    pipeline_capability_suffix: str = ".pipeline",
    production_mode: bool,
    artifact_store: ArtifactStore | None = None,
    artifact_audit: GovernanceAuditRecorder | None = None,
    artifact_sweep_tenant_ids: Sequence[str] = (),
    artifact_sweep_interval_seconds: float | None = None,
    worker_idempotency_store_opener: Callable[[], IdempotencyStore] | None = None,
    skill_pinning_store: SkillExecutionPinningStore | None = None,
    worker_checkpoint_store_opener: Callable[[], TaskCheckpointPersistence] | None = None,
) -> QueueWorkerWiring:
    """``artifact_sweep_tenant_ids`` adds the periodic retention sweep to the Celery beat schedule.

    ``worker_checkpoint_store_opener`` opens the worker's own client of the host checkpoint
    configuration (like ``worker_idempotency_store_opener``); the wiring closes what it opened.
    Without it the default SQLite task checkpoint store is opened.
    """
    backend = queue_backend or resolve_production_queue_backend()
    if artifact_sweep_tenant_ids and not (
        production_mode
        and document_store is not None
        and artifact_store is not None
        and backend is ProductionQueueBackend.CELERY
    ):
        raise ValueError(
            "a periodic artifact retention sweep needs the out-of-process durable Celery worker and an artifact_store"
        )
    if not enabled and not production_queue_requires_worker(backend):
        adapter: ExecutionAdapter = HostTaskExecutionRunAdapter(
            host_execution,
            task_enricher=task_enricher,
        )
        adapter.bind_run_service(run_service)
        return _with_active_work_gate(adapter)

    if backend in (ProductionQueueBackend.RABBITMQ, ProductionQueueBackend.KAFKA):
        raise UnsupportedQueueBackendError(
            UnsupportedQueueBackendReason.BROKER_WIRING_NOT_BUILT,
            f"queue backend {backend.value!r} has no Tier-3 broker wiring; "
            "it is not rewritten to the in-process eager Celery worker",
        )

    if production_mode and document_store is not None and backend is ProductionQueueBackend.CELERY:
        _assert_durable_task_store(document_store)
        celery_config = resolve_celery_queue_env_config(app_name=app_name)
        require_celery_broker_url_for_strict(broker_url=celery_config.broker_url)
        from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore

        if idempotency_store is None or isinstance(idempotency_store, InMemoryIdempotencyStore):
            raise UnsupportedQueueBackendError(
                UnsupportedQueueBackendReason.TASK_STORE_NOT_DURABLE,
                "out-of-process queue execution requires a durable idempotency ledger for the task fence",
            )
        if required_idempotency_persistence_topology is not None:
            assert_idempotency_store_satisfies_host_topology(
                idempotency_store=idempotency_store,
                required_topology=required_idempotency_persistence_topology,
            )
        if kv_store is None:
            raise ValueError(
                "wire_optional_queue_execution requires kv_store for Celery worker identity persistence",
            )
        if causal_evidence_persistence is None:
            raise ValueError(
                "wire_optional_queue_execution requires causal_evidence_persistence "
                "for required transport→execution audit evidence admission",
            )
        if not kv_store_survives_process_restart(kv_store):
            raise UnsupportedQueueBackendError(
                UnsupportedQueueBackendReason.TASK_STORE_NOT_DURABLE,
                "out-of-process queue execution requires a worker identity kv_store that survives process restart",
            )
        from intergrax.debug.store import open_default_task_checkpoint_persistence
        from intergrax.queueing.providers.document_store.document_store_task_queue import (
            DocumentStoreTaskQueue,
        )
        from intergrax.queueing.providers.document_store.durable_wake_task_queue import (
            DurableWakeTaskQueue,
        )
        from intergrax.runtime.task.worker_bootstrap import (
            DEFAULT_ARTIFACT_SWEEP_INTERVAL_SECONDS,
            create_nexus_celery_worker_app,
            schedule_artifact_retention_sweep,
            schedule_pending_wake_republish,
        )

        durable_queue = DocumentStoreTaskQueue(
            document_store,
            idempotency_store=idempotency_store,
        )
        worker_idempotency_store = _open_worker_idempotency_store(
            idempotency_store,
            worker_idempotency_store_opener,
        )
        opened_clients: list[object] = [worker_idempotency_store]
        try:
            if required_idempotency_persistence_topology is not None:
                assert_idempotency_store_satisfies_host_topology(
                    idempotency_store=worker_idempotency_store,
                    required_topology=required_idempotency_persistence_topology,
                )
            if skill_pinning_store is None:
                from intergrax.skills.skill_execution_pinning_wiring import (
                    resolve_skill_execution_pinning_wiring,
                )

                # Resolved exactly as the host does (KV store first, document store otherwise), so a
                # skill-bound run resumes in the worker against the pins the API process wrote.
                skill_pinning_store = resolve_skill_execution_pinning_wiring(
                    production_mode=production_mode,
                    kv_store=kv_store,
                    document_store=document_store,
                ).pinning_store
            worker_checkpoint_store = (
                worker_checkpoint_store_opener()
                if worker_checkpoint_store_opener is not None
                else open_default_task_checkpoint_persistence()
            )
            opened_clients.append(worker_checkpoint_store)
            worker_app = create_nexus_celery_worker_app(
                app_name=celery_config.app_name,
                broker_url=celery_config.broker_url,
                backend_url=celery_config.backend_url,
                agent_registry=registry,
                host_execution=host_execution,
                task_always_eager=False,
                kv_store=kv_store,
                causal_evidence_persistence=causal_evidence_persistence,
                idempotency_store=worker_idempotency_store,
                skill_pinning_store=skill_pinning_store,
                # The worker's own client of the host checkpoint configuration, so a resume in the
                # worker process is reconciled against the checkpoint the API process wrote.
                checkpoint_store=worker_checkpoint_store,
                orchestration_triggers=orchestration_triggers,
                pipeline_capability_suffix=pipeline_capability_suffix,
                task_enricher=task_enricher,
                production_mode=production_mode,
                document_store_task_queue=durable_queue,
                artifact_store=artifact_store,
                artifact_audit=artifact_audit,
                artifact_sweep_tenant_ids=artifact_sweep_tenant_ids,
            )
            opened_clients.append(worker_app)

            def _publish_wake(handle, request) -> None:  # noqa: ANN001
                worker_app.send_task(
                    "intergrax.execute",
                    kwargs={
                        "logical_task_name": request.task_name,
                        "tenant_id": request.tenant_id,
                        "run_id": request.run_id,
                        "payload": request.payload,
                        "idempotency_key": request.idempotency_key,
                        "document_task_id": handle.task_id,
                    },
                )

            task_queue = DurableWakeTaskQueue(
                durable_queue=durable_queue,
                publish_wake=_publish_wake,
            )
            # A wake lost at publish (broker failure, process death) is republished from the PENDING row.
            schedule_pending_wake_republish(worker_app, task_queue)
            if artifact_sweep_tenant_ids:
                schedule_artifact_retention_sweep(
                    worker_app,
                    task_queue,
                    tenant_ids=artifact_sweep_tenant_ids,
                    interval_seconds=artifact_sweep_interval_seconds or DEFAULT_ARTIFACT_SWEEP_INTERVAL_SECONDS,
                )
            adapter = QueuedHostTaskExecutionAdapter(
                task_queue,
                run_service,
                wait_for_result=wait_for_result,
            )
            return _with_active_work_gate(
                adapter,
                release=_closers(worker_idempotency_store, worker_checkpoint_store, worker_app),
                celery_app=worker_app,
                worker_kind="out_of_process_durable",
            )
        except BaseException:
            for _client in reversed(opened_clients):
                _close = optional(_client, "close", None)
                if callable(_close):
                    try:
                        _close()
                    except Exception:  # noqa: BLE001 - the original error must not be hidden
                        pass
            raise

    if production_mode:
        raise UnsupportedQueueBackendError(
            UnsupportedQueueBackendReason.EAGER_WORKER_FORBIDDEN_IN_PRODUCTION,
            "the Tier-3 queue worker is an in-process eager worker on a memory broker "
            "and is not allowed with production_mode=True",
        )

    from intergrax.queueing.providers.celery.celery_task_queue import CeleryTaskQueue
    from intergrax.runtime.task.worker_bootstrap import create_nexus_celery_worker_app

    if kv_store is None:
        raise ValueError(
            "wire_optional_queue_execution requires kv_store for Celery worker identity persistence",
        )
    if causal_evidence_persistence is None:
        raise ValueError(
            "wire_optional_queue_execution requires causal_evidence_persistence "
            "for required transport→execution audit evidence admission",
        )

    if idempotency_store is None:
        # The task handler is refused without a ledger; this worker is in-process and lab-only.
        from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore

        idempotency_store = InMemoryIdempotencyStore()

    worker_app = create_nexus_celery_worker_app(
        app_name=app_name,
        broker_url="memory://",
        backend_url="cache+memory://",
        agent_registry=registry,
        host_execution=host_execution,
        task_always_eager=True,
        kv_store=kv_store,
        causal_evidence_persistence=causal_evidence_persistence,
        idempotency_store=idempotency_store,
        orchestration_triggers=orchestration_triggers,
        pipeline_capability_suffix=pipeline_capability_suffix,
        task_enricher=task_enricher,
        production_mode=production_mode,
    )
    if broker_url_refused_in_strict_posture("memory://"):
        pass
    queue = CeleryTaskQueue(worker_app, kv_store=kv_store)
    adapter = QueuedHostTaskExecutionAdapter(
        queue,
        run_service,
        wait_for_result=wait_for_result,
    )
    return _with_active_work_gate(
        adapter,
        celery_app=worker_app,
        worker_kind="eager_in_process_lab",
    )
