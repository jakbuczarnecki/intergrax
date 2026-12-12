# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Strict Decision finalization persistence composition (NT-ROW-151)."""

from __future__ import annotations

from pathlib import Path

from intergrax.runtime.execution.decision_artifact_payload_codec import (
    decision_artifact_payload_codec_registry,
)
from intergrax.runtime.execution.decision_finalization_persistence import (
    DecisionFinalizationPersistence,
)
from intergrax.runtime.execution.in_memory_decision_finalization_persistence import (
    InMemoryDecisionFinalizationPersistence,
)
from intergrax.runtime.execution.sqlite_decision_finalization_persistence import (
    SQLiteDecisionFinalizationPersistence,
)
from intergrax.runtime.long_running.store import resolve_task_checkpoints_db_path

DECISION_FINALIZATIONS_DB_NAME = "decision_finalizations.db"


class DecisionFinalizationPersistenceNotConfiguredError(RuntimeError):
    """Fail closed when strict composition is given a non-durable finalization store."""


def resolve_decision_finalization_db_path(checkpoints_db_path: Path | None = None) -> Path:
    """Durable finalization DB path adjacent to Nexus task checkpoints."""
    return resolve_task_checkpoints_db_path(checkpoints_db_path).parent / DECISION_FINALIZATIONS_DB_NAME


def require_strict_decision_finalization_persistence(
    *,
    explicit: DecisionFinalizationPersistence | None,
    production_mode: bool,
    checkpoints_db_path: Path | None = None,
) -> DecisionFinalizationPersistence | None:
    """Strict composition binds a durable store; non-strict composition passes ``explicit`` through.

    The default store has no payload codecs, so committing an artifact of any kind fails closed.
    A domain that needs codecs injects its own store.
    """
    if not production_mode:
        return explicit
    if isinstance(explicit, InMemoryDecisionFinalizationPersistence):
        raise DecisionFinalizationPersistenceNotConfiguredError(
            "production_mode refuses an in-memory decision finalization store.",
        )
    if explicit is not None:
        return explicit
    return SQLiteDecisionFinalizationPersistence(
        db_path=resolve_decision_finalization_db_path(checkpoints_db_path),
        payload_codecs=decision_artifact_payload_codec_registry(codecs={}),
    )


__all__ = [
    "DECISION_FINALIZATIONS_DB_NAME",
    "DecisionFinalizationPersistenceNotConfiguredError",
    "require_strict_decision_finalization_persistence",
    "resolve_decision_finalization_db_path",
]
