# © Artur Czarnecki. All rights reserved.

"""C5-fix-B (B7) - the worker resolves its skill pin store as the host does and executes against it."""

from __future__ import annotations

import dataclasses
import sys
import types
from unittest.mock import MagicMock

import pytest
from intergrax.agents.persistence.skill_host_wiring import HostSkillCatalogWiring
from intergrax.applications._shared.production_queue_resolver import ProductionQueueBackend
from intergrax.applications._shared.queue_worker_wiring import wire_optional_queue_execution
from intergrax.contracts.execution_identity import mint_execution_id
from intergrax.distributed.contracts.kv_store import DistributedKVStore
from intergrax.runtime.execution.host_task import HostTaskExecution
from intergrax.runtime.observability.causal_evidence_persistence import CausalEvidencePersistence
from intergrax.runtime.tools.sqlite_idempotency_store import SQLiteIdempotencyStore
from intergrax.skills.execution_binding import (
    InMemorySkillExecutionPinningStore,
    bind_resolved_skill_pack,
    recover_skill_execution_binding,
)
from intergrax.skills.execution_pinning_persistence import KvSkillExecutionPinningStore
from intergrax.skills.registry.profile import SkillProfile
from intergrax.skills.registry.runtime import SkillRegistry
from intergrax.skills.skill_execution_pinning_wiring import resolve_skill_execution_pinning_wiring
from testing_support.cross_process_spine.durable_document_store import SqliteFileDocumentStore

pytestmark = [pytest.mark.unit, pytest.mark.gate]


class _DurableKV(DistributedKVStore):
    def __init__(self) -> None:
        self._data: dict[tuple[str, str], bytes] = {}

    @property
    def survives_process_restart(self) -> bool:
        return True

    def get(self, tenant_id: str, key: str) -> bytes | None:
        return self._data.get((tenant_id, key))

    def set(self, tenant_id: str, key: str, value: bytes, *, ttl_seconds: int | None = None) -> None:
        _ = ttl_seconds
        self._data[(tenant_id, key)] = value

    def delete(self, tenant_id: str, key: str) -> None:
        self._data.pop((tenant_id, key), None)

    def compare_and_set(
        self,
        tenant_id: str,
        key: str,
        expected: bytes | None,
        new_value: bytes,
        *,
        ttl_seconds: int | None = None,
    ) -> bool:
        _ = ttl_seconds
        if self._data.get((tenant_id, key)) != expected:
            return False
        self._data[(tenant_id, key)] = new_value
        return True


@pytest.fixture
def celery_stub(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr(
        "intergrax.debug.store.resolve_task_checkpoints_db_path",
        lambda explicit=None: explicit or tmp_path / "checkpoints.sqlite3",
    )
    stub = types.ModuleType("celery")
    stub.Celery = MagicMock()
    monkeypatch.setitem(sys.modules, "celery", stub)
    monkeypatch.setattr(
        "intergrax.runtime.task.worker_bootstrap.create_nexus_celery_worker_app",
        MagicMock(),
    )
    monkeypatch.setenv("INTERGRAX_CELERY_BROKER_URL", "amqp://guest:guest@localhost:5672//")


def test_worker_reads_the_binding_the_api_process_pinned_through_host_wiring(
    tmp_path,
    celery_stub: None,
) -> None:
    from intergrax.runtime.task import worker_bootstrap

    kv = _DurableKV()
    document_store = SqliteFileDocumentStore(tmp_path / "tasks.db", cursor_secret=b"arch-freeze-f-topology-secret-32b")
    # The API process pins through the host wiring (KV store first when both backends exist).
    host_store = resolve_skill_execution_pinning_wiring(
        production_mode=True,
        kv_store=kv,
        document_store=document_store,
    ).pinning_store
    execution_id = mint_execution_id()
    pinned = bind_resolved_skill_pack(
        tenant_id="tenant-a",
        execution_id=execution_id,
        skill_profile=SkillProfile(),
        skill_registry=SkillRegistry(),
        pinning_store=host_store,
    )

    wire_optional_queue_execution(
        enabled=True,
        host_execution=MagicMock(),
        registry=MagicMock(),
        run_service=MagicMock(),
        queue_backend=ProductionQueueBackend.CELERY,
        kv_store=kv,
        causal_evidence_persistence=MagicMock(spec=CausalEvidencePersistence),
        document_store=document_store,
        idempotency_store=SQLiteIdempotencyStore(str(tmp_path / "idempotency.sqlite3")),
        production_mode=True,
    )
    worker_store = worker_bootstrap.create_nexus_celery_worker_app.call_args.kwargs["skill_pinning_store"]

    assert isinstance(worker_store, KvSkillExecutionPinningStore)
    recovered = recover_skill_execution_binding(
        tenant_id="tenant-a",
        execution_id=execution_id,
        pinning_store=worker_store,
    )
    assert recovered.resolved_pack.snapshot_digest == pinned.resolved_pack.snapshot_digest


def _host_execution(wiring: HostSkillCatalogWiring | None) -> HostTaskExecution:
    values: dict[str, object] = {}
    for field in dataclasses.fields(HostTaskExecution):
        if field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING:
            values[field.name] = MagicMock()
    values["_skill_host_wiring"] = wiring
    return HostTaskExecution(**values)  # type: ignore[arg-type]


def test_host_execution_rebinds_skill_pin_store_and_keeps_catalog() -> None:
    host_store = InMemorySkillExecutionPinningStore()
    worker_store = InMemorySkillExecutionPinningStore()
    registry = SkillRegistry()
    execution = _host_execution(HostSkillCatalogWiring(SkillProfile(), registry, host_store))

    rebound = execution.with_skill_pinning_store(worker_store)

    assert rebound is not execution
    assert rebound._skill_host_wiring.skill_pinning_store is worker_store  # noqa: SLF001
    assert rebound._skill_host_wiring.skill_registry is registry  # noqa: SLF001
    assert execution._skill_host_wiring.skill_pinning_store is host_store  # noqa: SLF001


def test_host_execution_without_skill_wiring_is_unchanged() -> None:
    execution = _host_execution(None)
    assert execution.with_skill_pinning_store(InMemorySkillExecutionPinningStore()) is execution


def test_worker_app_executes_skill_bound_runs_against_the_worker_pin_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from intergrax.runtime.task import worker_bootstrap

    captured: dict[str, object] = {}
    monkeypatch.setattr(
        worker_bootstrap,
        "build_nexus_task_execution_registry",
        lambda registry, **kwargs: captured.update(kwargs) or MagicMock(),
    )
    monkeypatch.setattr(worker_bootstrap, "register_dispatcher_task", MagicMock())
    stub = types.ModuleType("celery")
    stub.Celery = MagicMock()
    monkeypatch.setitem(sys.modules, "celery", stub)

    worker_store = KvSkillExecutionPinningStore(_DurableKV())
    host_execution = _host_execution(
        HostSkillCatalogWiring(SkillProfile(), SkillRegistry(), InMemorySkillExecutionPinningStore()),
    )
    worker_bootstrap.create_nexus_celery_worker_app(
        app_name="x",
        broker_url="memory://",
        backend_url=None,
        agent_registry=MagicMock(),
        host_execution=host_execution,
        kv_store=_DurableKV(),
        causal_evidence_persistence=MagicMock(spec=CausalEvidencePersistence),
        production_mode=True,
        skill_pinning_store=worker_store,
    )

    executed_with = captured["host_execution"]
    assert executed_with._skill_host_wiring.skill_pinning_store is worker_store  # noqa: SLF001
