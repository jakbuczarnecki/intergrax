# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Durable accepted-goal revisions, readable before the first run of a goal (IIS-W2-06).

The task checkpoint carries the goal of a running task (``goal_checkpoint``); it cannot answer
for a goal that has no run yet. This module keeps the same ``AcceptedGoal`` wire form in the
existing conditional ``DocumentStore`` port: one record per tenant and goal holding every
revision, so each acceptance is a single compare-and-set. It records acceptance only; it has
no status, grants nothing and judges no change authority (that stays with Governance).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from hashlib import sha256

from intergrax.contracts.accepted_goal import (
    AcceptedGoal,
    AcceptedGoalError,
    AcceptedGoalId,
    GoalRevisionRef,
    accepted_goal_from_wire,
)
from intergrax.contracts.actor_identity import ActorIdentity, ActorKind
from intergrax.integrations.contracts.document_store import ConditionalDocumentStore, DocumentRecord

ACCEPTED_GOAL_RECORD_SCHEMA_VERSION = "accepted_goal_record.v1"
_PARTITION_PREFIX = "intergrax.accepted_goal.v1"


class AcceptedGoalStoreRefusal(StrEnum):
    """Why a revision is not recorded or a record is not served."""

    HUMAN_SUBMISSION_REQUIRED = "human_submission_required"
    FOREIGN_TENANT = "foreign_tenant"
    STALE_REVISION = "stale_revision"
    CONFLICTING_REVISION = "conflicting_revision"
    CRITERIA_AUTHORITY_REQUIRED = "criteria_authority_required"
    CORRUPT_RECORD = "corrupt_record"


class AcceptedGoalStoreError(RuntimeError):
    """A refused read or write; ``reason`` is the stable part."""

    def __init__(self, reason: AcceptedGoalStoreRefusal) -> None:
        super().__init__(reason.value)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class _Stored:
    record: DocumentRecord
    revisions: tuple[AcceptedGoal, ...]


class DocumentAcceptedGoalStore:
    """``AcceptedGoalSource`` and recorder of accepted revisions over one document store."""

    def __init__(self, documents: ConditionalDocumentStore, *, serving_tenant_id: str | None = None) -> None:
        """``serving_tenant_id`` limits a single-tenant host to its own tenant."""
        self._documents = documents
        self._serving_tenant_id = serving_tenant_id

    def load_current_accepted_goal(
        self,
        *,
        tenant_id: str,
        goal_id: AcceptedGoalId,
    ) -> AcceptedGoal | None:
        """The highest accepted revision; ``None`` when this tenant has no such goal."""
        if self._serving_tenant_id not in (None, tenant_id):
            return None
        stored = self._read(tenant_id, goal_id)
        return None if stored is None else stored.revisions[-1]

    def accept(
        self,
        goal: AcceptedGoal,
        *,
        actor: ActorIdentity,
        human_submission_ref: str | None,
    ) -> GoalRevisionRef:
        """Record ``goal`` as the next revision; a repeat of a recorded digest changes nothing."""
        if actor.tenant_id != goal.tenant_id or self._serving_tenant_id not in (None, goal.tenant_id):
            raise AcceptedGoalStoreError(AcceptedGoalStoreRefusal.FOREIGN_TENANT)
        if actor.kind is not ActorKind.USER or not (human_submission_ref or "").strip():
            raise AcceptedGoalStoreError(AcceptedGoalStoreRefusal.HUMAN_SUBMISSION_REQUIRED)
        stored = self._read(goal.tenant_id, goal.goal_id)
        if _is_recorded(stored, goal):
            return goal.revision_ref
        self._admit_next(stored, goal, actor)
        entry = {"goal": goal.to_wire(), "human_submission_ref": human_submission_ref}
        if not self._append(stored, goal, entry) and not _is_recorded(self._read(goal.tenant_id, goal.goal_id), goal):
            raise AcceptedGoalStoreError(AcceptedGoalStoreRefusal.CONFLICTING_REVISION)
        return goal.revision_ref

    def _admit_next(self, stored: _Stored | None, goal: AcceptedGoal, actor: ActorIdentity) -> None:
        current = None if stored is None else stored.revisions[-1]
        recorded = 0 if current is None else current.revision
        if goal.revision <= recorded:
            raise AcceptedGoalStoreError(AcceptedGoalStoreRefusal.STALE_REVISION)
        if goal.revision != recorded + 1 or (current is not None and goal.parent != current.revision_ref):
            raise AcceptedGoalStoreError(AcceptedGoalStoreRefusal.CONFLICTING_REVISION)
        if goal.accepted_by_kind is not ActorKind.USER or goal.accepted_by_actor_id != actor.actor_id:
            raise AcceptedGoalStoreError(AcceptedGoalStoreRefusal.HUMAN_SUBMISSION_REQUIRED)
        if (
            current is not None
            and goal.success_criteria != current.success_criteria
            and goal.change_authority_ref is None
        ):
            raise AcceptedGoalStoreError(AcceptedGoalStoreRefusal.CRITERIA_AUTHORITY_REQUIRED)

    def _append(self, stored: _Stored | None, goal: AcceptedGoal, entry: Mapping[str, object]) -> bool:
        earlier = [] if stored is None else list(stored.record.data["revisions"])
        record = DocumentRecord(
            partition_key=_partition(goal.tenant_id),
            row_key=goal.goal_id,
            data={
                "schema_version": ACCEPTED_GOAL_RECORD_SCHEMA_VERSION,
                "tenant_id": goal.tenant_id,
                "goal_id": goal.goal_id,
                "revisions": [*earlier, dict(entry)],
            },
        )
        if stored is None:
            return self._documents.put_if_absent(record)
        return self._documents.replace_if_match(expected=stored.record, replacement=record)

    def _read(self, tenant_id: str, goal_id: AcceptedGoalId) -> _Stored | None:
        record = self._documents.get(_partition(tenant_id), goal_id)
        if record is None:
            return None
        corrupt = AcceptedGoalStoreError(AcceptedGoalStoreRefusal.CORRUPT_RECORD)
        data = record.data
        entries = data.get("revisions")
        if (
            data.get("schema_version") != ACCEPTED_GOAL_RECORD_SCHEMA_VERSION
            or data.get("tenant_id") != tenant_id
            or data.get("goal_id") != goal_id
            or not isinstance(entries, list)
            or not entries
        ):
            raise corrupt
        try:
            revisions = tuple(accepted_goal_from_wire(entry["goal"]) for entry in entries)
        except (AcceptedGoalError, KeyError, TypeError) as exc:
            raise corrupt from exc
        parent: GoalRevisionRef | None = None
        for number, goal in enumerate(revisions, start=1):
            if (goal.tenant_id, goal.goal_id, goal.revision, goal.parent) != (tenant_id, goal_id, number, parent):
                raise corrupt
            parent = goal.revision_ref
        return _Stored(record=record, revisions=revisions)


def _partition(tenant_id: str) -> str:
    # Hashed so no tenant text can shape a partition key.
    return f"{_PARTITION_PREFIX}:{sha256(tenant_id.encode('utf-8')).hexdigest()}"


def _is_recorded(stored: _Stored | None, goal: AcceptedGoal) -> bool:
    if stored is None or goal.revision > len(stored.revisions):
        return False
    return stored.revisions[goal.revision - 1].digest == goal.digest


__all__ = [
    "ACCEPTED_GOAL_RECORD_SCHEMA_VERSION",
    "AcceptedGoalStoreError",
    "AcceptedGoalStoreRefusal",
    "DocumentAcceptedGoalStore",
]
