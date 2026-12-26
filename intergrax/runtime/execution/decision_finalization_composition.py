# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Strict Decision finalization persistence composition (NT-ROW-151)."""

from __future__ import annotations

from pathlib import Path

from intergrax.contracts.decision_record import DecisionArtifactKind
from intergrax.runtime.execution.decision_artifact_payload_codec import (
    JsonObjectDecisionArtifactPayloadCodec,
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

GOAL_OUTCOME_ARTIFACT_KIND = DecisionArtifactKind("goal_outcome")
#: Fields of the goal completion projection metadata an accepted goal outcome carries.
_GOAL_OUTCOME_FIELDS = (
    "goal_id",
    "goal_revision",
    "goal_digest",
    "tenant_id",
    "task_id",
    "run_id",
    "attempt_id",
    "execution_id",
    "execution_state",
    "verdict",
    "criteria",
    "unattributed",
    "remaining_criteria",
    "blocker",
)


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

    The default store carries the goal-outcome codec only; committing any other artifact kind
    fails closed. A domain that needs more codecs injects its own store.
    """
    if not production_mode:
        return explicit
    if isinstance(explicit, InMemoryDecisionFinalizationPersistence):
        raise DecisionFinalizationPersistenceNotConfiguredError(
            "production_mode refuses an in-memory decision finalization store.",
        )
    if explicit is not None:
        return explicit
    return default_decision_finalization_persistence(checkpoints_db_path)


def default_decision_finalization_persistence(
    checkpoints_db_path: Path | None = None,
) -> SQLiteDecisionFinalizationPersistence:
    """The durable finalization store next to the task checkpoints."""
    return SQLiteDecisionFinalizationPersistence(
        db_path=resolve_decision_finalization_db_path(checkpoints_db_path),
        payload_codecs=decision_artifact_payload_codec_registry(
            codecs={GOAL_OUTCOME_ARTIFACT_KIND: JsonObjectDecisionArtifactPayloadCodec(_GOAL_OUTCOME_FIELDS)},
        ),
    )


__all__ = [
    "DECISION_FINALIZATIONS_DB_NAME",
    "GOAL_OUTCOME_ARTIFACT_KIND",
    "default_decision_finalization_persistence",
    "DecisionFinalizationPersistenceNotConfiguredError",
    "require_strict_decision_finalization_persistence",
    "resolve_decision_finalization_db_path",
]
