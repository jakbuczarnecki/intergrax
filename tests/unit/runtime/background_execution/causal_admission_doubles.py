# © Artur Czarnecki. All rights reserved.

"""Test doubles for DIAG-1I causal evidence admission path tests."""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import Mock

from intergrax.distributed.providers.sqlite_kv_store import SqliteDistributedKVStore
from intergrax.runtime.observability.causal_evidence_persistence import (
    CausalEvidencePersistence,
)
from intergrax.runtime.observability.memory_causal_evidence_persistence import (
    InMemoryCausalEvidencePersistence,
)


class _KV(SqliteDistributedKVStore):
    """Genuinely durable (file-backed SQLite) KV for strict admission compositions."""

    def __init__(self) -> None:
        self._workdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        super().__init__(Path(self._workdir.name) / "kv.db")


def make_kv_store() -> _KV:
    return _KV()


def make_causal_persistence() -> InMemoryCausalEvidencePersistence:
    return InMemoryCausalEvidencePersistence()


def failing_causal_persistence() -> CausalEvidencePersistence:
    persistence = Mock(spec=CausalEvidencePersistence)
    persistence.append.side_effect = RuntimeError("backend unavailable")
    return persistence
