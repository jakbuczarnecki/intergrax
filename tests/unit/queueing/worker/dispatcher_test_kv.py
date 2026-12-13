# © Artur Czarnecki. All rights reserved.

"""Shared KV fake for Celery dispatcher unit tests."""

from __future__ import annotations

import tempfile
from pathlib import Path

from intergrax.distributed.providers.sqlite_kv_store import SqliteDistributedKVStore
from intergrax.runtime.background_execution.admission_wiring import (
    BackgroundExecutionAdmissionDependencies,
    wire_background_execution_admission_dependencies,
)
from intergrax.runtime.observability.memory_causal_evidence_persistence import (
    InMemoryCausalEvidencePersistence,
)


class DispatcherTestKVStore(SqliteDistributedKVStore):
    """Genuinely durable (file-backed SQLite) KV for strict admission compositions."""

    def __init__(self) -> None:
        self._workdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        super().__init__(Path(self._workdir.name) / "kv.db")


def dispatcher_test_causal_persistence() -> InMemoryCausalEvidencePersistence:
    return InMemoryCausalEvidencePersistence()


def dispatcher_test_admission() -> BackgroundExecutionAdmissionDependencies:
    return wire_background_execution_admission_dependencies(kv_store=DispatcherTestKVStore())
