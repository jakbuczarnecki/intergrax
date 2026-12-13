# © Artur Czarnecki. All rights reserved.

"""Shared doubles for background execution re-entry admission tests."""

from __future__ import annotations

import tempfile
from pathlib import Path

from intergrax.distributed.contracts.kv_store import DistributedKVStore
from intergrax.distributed.providers.sqlite_kv_store import SqliteDistributedKVStore
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.runtime.background_execution.admission_wiring import (
    BackgroundExecutionAdmissionDependencies,
    wire_background_execution_admission_dependencies,
)
from intergrax.runtime.execution.attempt_lifecycle import (
    AttemptLifecycleService,
    InMemoryAttemptLifecycleStore,
)
from intergrax.runtime.execution.execution_terminal import (
    ExecutionTerminalService,
    InMemoryExecutionTerminalStore,
)
from testing_support.uca6c_process_restart_durable_document_store import (
    ProcessRestartQualificationDocumentStore,
)


class InMemoryKVStore(DistributedKVStore):
    def __init__(self) -> None:
        self._data: dict[tuple[str, str], bytes] = {}

    def get(self, tenant_id: str, key: str) -> bytes | None:
        return self._data.get((tenant_id, key))

    def set(
        self,
        tenant_id: str,
        key: str,
        value: bytes,
        *,
        ttl_seconds: int | None = None,
    ) -> None:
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
        current = self.get(tenant_id, key)
        if expected is None and current is not None:
            return False
        if expected is not None and current != expected:
            return False
        self.set(tenant_id, key, new_value, ttl_seconds=ttl_seconds)
        return True


_DEFAULT_KV_DIRS: list[tempfile.TemporaryDirectory[str]] = []


def durable_default_kv_store() -> SqliteDistributedKVStore:
    """Genuinely durable default backend (file-backed SQLite) for strict admission compositions."""
    workdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    _DEFAULT_KV_DIRS.append(workdir)
    return SqliteDistributedKVStore(Path(workdir.name) / "kv.db")


def make_inmemory_admission_dependencies() -> BackgroundExecutionAdmissionDependencies:
    return BackgroundExecutionAdmissionDependencies(
        identity_persistence=wire_background_execution_admission_dependencies(
            kv_store=durable_default_kv_store(),
        ).identity_persistence,
        attempt_lifecycle=AttemptLifecycleService(InMemoryAttemptLifecycleStore()),
        execution_terminal=ExecutionTerminalService(InMemoryExecutionTerminalStore()),
    )


def make_kv_admission_dependencies(
    kv_store: DistributedKVStore | None = None,
) -> BackgroundExecutionAdmissionDependencies:
    return wire_background_execution_admission_dependencies(
        kv_store=kv_store or durable_default_kv_store(),
    )


def make_document_store_admission_dependencies(
    document_store: InMemoryDocumentStore | None = None,
) -> BackgroundExecutionAdmissionDependencies:
    return wire_background_execution_admission_dependencies(
        document_store=document_store or ProcessRestartQualificationDocumentStore(),
    )


def admission_kwargs(deps: BackgroundExecutionAdmissionDependencies) -> dict[str, object]:
    return {
        "identity_persistence": deps.identity_persistence,
        "attempt_lifecycle": deps.attempt_lifecycle,
        "execution_terminal": deps.execution_terminal,
    }
