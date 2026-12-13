# © Artur Czarnecki. All rights reserved.

"""Typed durable provider factories for P0C-8 conformance matrix."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from intergrax.contracts.execution_terminal import ExecutionTerminalStore
from intergrax.distributed.contracts.kv_store import DistributedKVStore
from intergrax.distributed.providers.sqlite_kv_store import SqliteDistributedKVStore
from intergrax.integrations.contracts.document_store import DocumentStore
from intergrax.runtime.background_execution.admission_wiring import (
    BackgroundExecutionAdmissionDependencies,
    wire_background_execution_admission_dependencies,
)
from intergrax.runtime.execution.execution_terminal import ExecutionTerminalService
from intergrax.runtime.execution.execution_terminal.persistence import (
    CheckpointStoreExecutionTerminalStore,
)
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from testing_support.uca6c_process_restart_durable_document_store import (
    ProcessRestartQualificationDocumentStore,
)


class DurableProviderKind(StrEnum):
    KV = "kv"
    DOCUMENT_STORE = "document_store"


@dataclass(frozen=True, slots=True)
class DurableAdmissionBacking:
    """Shared durable primitive; service instances are recreated per restart."""

    kind: DurableProviderKind
    kv_store: DistributedKVStore | None = None
    document_store: DocumentStore | None = None
    # Keeps the file-backed KV directory alive for the lifetime of the backing.
    workdir: object | None = None

    @classmethod
    def fresh_kv(cls) -> DurableAdmissionBacking:
        # The admission composition is strict: the KV backend must be genuinely durable (file-backed SQLite).
        workdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        return cls(
            kind=DurableProviderKind.KV,
            kv_store=SqliteDistributedKVStore(Path(workdir.name) / "kv.db"),
            workdir=workdir,
        )

    @classmethod
    def fresh_document_store(cls) -> DurableAdmissionBacking:
        return cls(
            kind=DurableProviderKind.DOCUMENT_STORE,
            document_store=ProcessRestartQualificationDocumentStore(),
        )


BACKGROUND_IDENTITY_PROVIDERS: tuple[DurableProviderKind, ...] = (
    DurableProviderKind.KV,
    DurableProviderKind.DOCUMENT_STORE,
)


def create_admission_dependencies(
    backing: DurableAdmissionBacking,
    *,
    execution_terminal_store: ExecutionTerminalStore | None = None,
) -> BackgroundExecutionAdmissionDependencies:
    if backing.kind is DurableProviderKind.KV:
        if backing.kv_store is None:
            raise ValueError("KV backing requires kv_store")
        return wire_background_execution_admission_dependencies(
            kv_store=backing.kv_store,
            execution_terminal_store=execution_terminal_store,
        )
    if backing.document_store is None:
        raise ValueError("DocumentStore backing requires document_store")
    return wire_background_execution_admission_dependencies(
        document_store=backing.document_store,
        execution_terminal_store=execution_terminal_store,
    )


def create_shared_terminal_composition(
    admission_backing: DurableAdmissionBacking,
    checkpoint_db_path: Path,
) -> tuple[BackgroundExecutionAdmissionDependencies, SQLiteTaskCheckpointStore]:
    """One canonical terminal authority for background + checkpoint/resume consumers."""
    admission = create_admission_dependencies(admission_backing)
    checkpoint_store = create_checkpoint_store(checkpoint_db_path)
    return admission, checkpoint_store


def create_checkpoint_store(db_path: Path) -> SQLiteTaskCheckpointStore:
    return SQLiteTaskCheckpointStore(db_path=db_path)


def create_checkpoint_terminal_service(
    checkpoint_store: SQLiteTaskCheckpointStore,
) -> ExecutionTerminalService:
    return ExecutionTerminalService(
        CheckpointStoreExecutionTerminalStore(checkpoint_store),
    )


def provider_qualification_matrix() -> dict[str, dict[str, str]]:
    """Explicit provider capability matrix (must match running tests)."""
    yes = "yes"
    na = "n/a"
    return {
        "background identity": {
            "KV": yes,
            "DocumentStore": yes,
            "Checkpoint": na,
        },
        "attempt lifecycle": {
            "KV": yes,
            "DocumentStore": yes,
            "Checkpoint": na,
        },
        "terminal authority": {
            "KV": yes,
            "DocumentStore": yes,
            "Checkpoint": yes,
            "note": "selected per composition graph; not simultaneous authorities",
        },
        "checkpoint/recovery": {
            "KV": na,
            "DocumentStore": na,
            "Checkpoint": yes,
        },
    }
