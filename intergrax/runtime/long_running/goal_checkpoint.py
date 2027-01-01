# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Accepted goal carried by the task checkpoint (IIS-W2-05).

The record lives in ``RuntimeCheckpoint.goal_state`` of the existing checkpoint stream; there
is no second store and no goal status of its own. A checkpoint without the field has no goal.
Every write appends a checkpoint revision under the store compare-and-set.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Literal, Protocol
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, ValidationError

from intergrax.contracts.accepted_goal import (
    AcceptedGoal,
    AcceptedGoalError,
    AcceptedGoalId,
    GoalChange,
    GoalRevisionRef,
    UnknownGoalSchemaVersionError,
    accepted_goal_from_wire,
    revise_accepted_goal,
)
from intergrax.contracts.structured_json_value import StructuredJsonObject
from intergrax.runtime.long_running.models import TaskCheckpoint
from intergrax.runtime.long_running.persistence_contract import (
    TaskCheckpointPersistence,
    TaskCheckpointReader,
)
from intergrax.utils.time_provider import SystemTimeProvider

GOAL_CHECKPOINT_SCHEMA_VERSION = "goal_checkpoint.v1"
_SNAPSHOT_GOAL_REF_FIELD = "accepted_goal_ref"


class AcceptedGoalReader(Protocol):
    """Read side of the host's accepted-goal source."""

    def load_current_accepted_goal(
        self,
        *,
        tenant_id: str,
        goal_id: AcceptedGoalId,
    ) -> AcceptedGoal | None: ...


class GoalCheckpointRefusal(StrEnum):
    """Why a checkpointed goal is not restored or written."""

    MISSING_CHECKPOINT = "missing_checkpoint"
    MISSING_GOAL = "missing_goal"
    FOREIGN_TENANT = "foreign_tenant"
    FOREIGN_TASK = "foreign_task"
    FOREIGN_GOAL = "foreign_goal"
    STALE_REVISION = "stale_revision"
    STALE_PLAN = "stale_plan"
    ALTERED = "altered"
    UNSUPPORTED_SCHEMA = "unsupported_schema"
    ALREADY_RECORDED = "already_recorded"
    NOT_INITIAL_REVISION = "not_initial_revision"
    UNKNOWN_CRITERION = "unknown_criterion"
    VERIFICATION_MISMATCH = "verification_mismatch"


class GoalCheckpointRefusedError(RuntimeError):
    """A typed refusal; ``reason`` is the cause."""

    def __init__(self, reason: GoalCheckpointRefusal) -> None:
        super().__init__(f"goal checkpoint refused: {reason.value}")
        self.reason = reason


class CriterionResultRecord(BaseModel):
    """One criterion result and the goal revision it was verified against."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    criterion_id: str
    verification_ref: str
    status: Literal["satisfied", "not_satisfied", "unknown"]
    evidence_refs: tuple[str, ...] = ()


class StampedCriterionResult(CriterionResultRecord):
    goal_revision: int
    goal_digest: str


class GoalCheckpointState(BaseModel):
    """Versioned payload stored in ``RuntimeCheckpoint.goal_state``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = GOAL_CHECKPOINT_SCHEMA_VERSION
    task_id: str
    goal: StructuredJsonObject
    execution_id: str | None = None
    parent_execution_id: str | None = None
    plan_id: str | None = None
    plan_revision: int | None = None
    criterion_results: tuple[StampedCriterionResult, ...] = ()
    #: Set by a goal-record append: its own checkpoint id and the execution-state revision
    #: under it, so the running writer of that state still passes the compare-and-set.
    append_checkpoint_id: str | None = None
    append_base_revision: int | None = None


@dataclass(frozen=True, slots=True)
class StoredGoal:
    goal: AcceptedGoal
    state: GoalCheckpointState


@dataclass(frozen=True, slots=True)
class ResumedGoal:
    """Goal restored for a resume; only ``pending_criterion_ids`` still need verification."""

    goal: AcceptedGoal
    goal_ref: GoalRevisionRef
    execution_id: str | None
    parent_execution_id: str | None
    plan_id: str | None
    plan_revision: int | None
    verified: tuple[StampedCriterionResult, ...]
    pending_criterion_ids: tuple[str, ...]


def read_goal_checkpoint(
    checkpoint: TaskCheckpoint,
    *,
    tenant_id: str,
    task_id: str,
) -> StoredGoal | None:
    """Scope-checked record of one checkpoint; ``None`` means the checkpoint has no goal."""
    if checkpoint.tenant_id != tenant_id:
        raise GoalCheckpointRefusedError(GoalCheckpointRefusal.FOREIGN_TENANT)
    if checkpoint.task_id != task_id:
        raise GoalCheckpointRefusedError(GoalCheckpointRefusal.FOREIGN_TASK)
    if checkpoint.runtime is None or checkpoint.runtime.goal_state is None:
        return None
    raw = checkpoint.runtime.goal_state
    if raw.get("schema_version") != GOAL_CHECKPOINT_SCHEMA_VERSION:
        raise GoalCheckpointRefusedError(GoalCheckpointRefusal.UNSUPPORTED_SCHEMA)
    try:
        state = GoalCheckpointState.model_validate(raw)
        goal = accepted_goal_from_wire(state.goal)
    except UnknownGoalSchemaVersionError as exc:
        raise GoalCheckpointRefusedError(GoalCheckpointRefusal.UNSUPPORTED_SCHEMA) from exc
    except (ValidationError, AcceptedGoalError) as exc:
        raise GoalCheckpointRefusedError(GoalCheckpointRefusal.ALTERED) from exc
    if state.task_id != task_id:
        raise GoalCheckpointRefusedError(GoalCheckpointRefusal.FOREIGN_TASK)
    if goal.tenant_id != tenant_id:
        raise GoalCheckpointRefusedError(GoalCheckpointRefusal.FOREIGN_TENANT)
    return StoredGoal(goal=goal, state=state)


def checkpoint_goal_refusal(checkpoint: TaskCheckpoint) -> GoalCheckpointRefusal | None:
    """Refuse a checkpoint whose snapshot and goal record do not agree."""
    declared = checkpoint.task_snapshot.get(_SNAPSHOT_GOAL_REF_FIELD)
    try:
        stored = read_goal_checkpoint(checkpoint, tenant_id=checkpoint.tenant_id, task_id=checkpoint.task_id)
    except GoalCheckpointRefusedError as exc:
        return exc.reason
    if stored is None:
        return None if declared is None else GoalCheckpointRefusal.MISSING_GOAL
    if declared is None:
        return GoalCheckpointRefusal.ALTERED
    current = asdict(stored.goal.revision_ref)
    if declared == current:
        return None
    if not isinstance(declared, dict) or declared.get("goal_id") != current["goal_id"]:
        return GoalCheckpointRefusal.FOREIGN_GOAL
    revision = declared.get("revision")
    if isinstance(revision, int) and revision < stored.goal.revision:
        return GoalCheckpointRefusal.STALE_REVISION
    return GoalCheckpointRefusal.ALTERED


def resume_goal_from_checkpoint(
    checkpoint: TaskCheckpoint,
    *,
    tenant_id: str,
    task_id: str,
    expected_ref: GoalRevisionRef | None,
) -> ResumedGoal | None:
    """Restore the goal for the work holding ``expected_ref``; ``None`` when neither has a goal."""
    stored = read_goal_checkpoint(checkpoint, tenant_id=tenant_id, task_id=task_id)
    refusal = checkpoint_goal_refusal(checkpoint)
    if refusal is not None:
        raise GoalCheckpointRefusedError(refusal)
    if stored is None:
        if expected_ref is not None:
            raise GoalCheckpointRefusedError(GoalCheckpointRefusal.MISSING_GOAL)
        return None
    if expected_ref is None:
        raise GoalCheckpointRefusedError(GoalCheckpointRefusal.MISSING_GOAL)
    goal = stored.goal
    _require_current_ref(goal, expected_ref)
    # Recorded results name criteria by plain text, so the lookup key is ``str``.
    criteria: dict[str, str] = {item.criterion_id: item.verification_ref for item in goal.success_criteria}
    verified = tuple(
        result
        for result in stored.state.criterion_results
        if result.status == "satisfied"
        and result.goal_revision == goal.revision
        and result.goal_digest == goal.digest
        and criteria.get(result.criterion_id) == result.verification_ref
    )
    done = {result.criterion_id for result in verified}
    return ResumedGoal(
        goal=goal,
        goal_ref=goal.revision_ref,
        execution_id=stored.state.execution_id,
        parent_execution_id=stored.state.parent_execution_id,
        plan_id=stored.state.plan_id,
        plan_revision=stored.state.plan_revision,
        verified=verified,
        pending_criterion_ids=tuple(key for key in criteria if key not in done),
    )


def record_accepted_goal(
    store: TaskCheckpointPersistence,
    *,
    tenant_id: str,
    task_id: str,
    goal: AcceptedGoal,
    execution_id: str | None = None,
    parent_execution_id: str | None = None,
) -> TaskCheckpoint:
    """Attach the first accepted revision to the latest checkpoint of the task."""
    latest = _require_latest(store, tenant_id=tenant_id, task_id=task_id)
    if read_goal_checkpoint(latest, tenant_id=tenant_id, task_id=task_id) is not None:
        raise GoalCheckpointRefusedError(GoalCheckpointRefusal.ALREADY_RECORDED)
    if goal.tenant_id != tenant_id:
        raise GoalCheckpointRefusedError(GoalCheckpointRefusal.FOREIGN_TENANT)
    if goal.revision != 1:
        raise GoalCheckpointRefusedError(GoalCheckpointRefusal.NOT_INITIAL_REVISION)
    declared = latest.task_snapshot.get(_SNAPSHOT_GOAL_REF_FIELD)
    if declared is not None and declared != asdict(goal.revision_ref):
        raise GoalCheckpointRefusedError(GoalCheckpointRefusal.FOREIGN_GOAL)
    state = GoalCheckpointState(
        task_id=task_id,
        goal=goal.to_wire(),
        execution_id=execution_id,
        parent_execution_id=parent_execution_id,
    )
    return _append(store, latest, state=state, goal_ref=goal.revision_ref)


def revise_checkpointed_goal(
    store: TaskCheckpointPersistence,
    *,
    tenant_id: str,
    task_id: str,
    change: GoalChange,
) -> AcceptedGoal:
    """Apply ``revise_accepted_goal`` to the stored revision.

    ``change.expected_revision`` is compared with the stored goal and the append is compared
    with the checkpoint revision read here, so a concurrent writer is refused.
    """
    latest, stored = _require_goal(store, tenant_id=tenant_id, task_id=task_id)
    revised = revise_accepted_goal(stored.goal, change)
    state = stored.state.model_copy(update={"goal": revised.to_wire()})
    _append(store, latest, state=state, goal_ref=revised.revision_ref)
    return revised


def record_goal_progress(
    store: TaskCheckpointPersistence,
    *,
    tenant_id: str,
    task_id: str,
    goal_ref: GoalRevisionRef,
    results: Sequence[CriterionResultRecord] = (),
    plan_id: str | None = None,
    plan_revision: int | None = None,
) -> TaskCheckpoint:
    """Record criterion results and the plan revision for the current goal revision."""
    latest, stored = _require_goal(store, tenant_id=tenant_id, task_id=task_id)
    goal = stored.goal
    _require_current_ref(goal, goal_ref)
    # Recorded results name criteria by plain text, so the lookup key is ``str``.
    criteria: dict[str, str] = {item.criterion_id: item.verification_ref for item in goal.success_criteria}
    merged = {item.criterion_id: item for item in stored.state.criterion_results}
    for result in results:
        if result.criterion_id not in criteria:
            raise GoalCheckpointRefusedError(GoalCheckpointRefusal.UNKNOWN_CRITERION)
        if criteria[result.criterion_id] != result.verification_ref:
            raise GoalCheckpointRefusedError(GoalCheckpointRefusal.VERIFICATION_MISMATCH)
        merged[result.criterion_id] = StampedCriterionResult(
            **result.model_dump(include=set(CriterionResultRecord.model_fields)),
            goal_revision=goal.revision,
            goal_digest=goal.digest,
        )
    update: dict[str, object] = {"criterion_results": tuple(merged[key] for key in sorted(merged))}
    if plan_id is not None:
        same_plan = plan_id == stored.state.plan_id
        if same_plan and stored.state.plan_revision is not None:
            if plan_revision is None or plan_revision < stored.state.plan_revision:
                raise GoalCheckpointRefusedError(GoalCheckpointRefusal.STALE_PLAN)
        update["plan_id"] = plan_id
        update["plan_revision"] = plan_revision
    return _append(store, latest, state=stored.state.model_copy(update=update), goal_ref=goal_ref)


@dataclass(frozen=True, slots=True)
class CheckpointAcceptedGoalSource:
    """``AcceptedGoalSource`` over the checkpoint stream of one tenant task."""

    store: TaskCheckpointReader
    tenant_id: str
    task_id: str

    def load_current_accepted_goal(
        self,
        *,
        tenant_id: str,
        goal_id: AcceptedGoalId,
    ) -> AcceptedGoal | None:
        if tenant_id != self.tenant_id:
            return None
        latest = self.store.get_latest(self.task_id, tenant_id)
        if latest is None:
            return None
        try:
            stored = read_goal_checkpoint(latest, tenant_id=tenant_id, task_id=self.task_id)
        except GoalCheckpointRefusedError:
            return None
        if stored is None or stored.goal.goal_id != goal_id:
            return None
        return stored.goal


def _require_current_ref(goal: AcceptedGoal, goal_ref: GoalRevisionRef) -> None:
    if goal_ref.goal_id != goal.goal_id:
        raise GoalCheckpointRefusedError(GoalCheckpointRefusal.FOREIGN_GOAL)
    if goal_ref.revision < goal.revision:
        raise GoalCheckpointRefusedError(GoalCheckpointRefusal.STALE_REVISION)
    if goal_ref != goal.revision_ref:
        raise GoalCheckpointRefusedError(GoalCheckpointRefusal.ALTERED)


def _require_latest(
    store: TaskCheckpointReader,
    *,
    tenant_id: str,
    task_id: str,
) -> TaskCheckpoint:
    latest = store.get_latest(task_id, tenant_id)
    if latest is None or latest.runtime is None:
        raise GoalCheckpointRefusedError(GoalCheckpointRefusal.MISSING_CHECKPOINT)
    return latest


def _require_goal(
    store: TaskCheckpointReader,
    *,
    tenant_id: str,
    task_id: str,
) -> tuple[TaskCheckpoint, StoredGoal]:
    latest = _require_latest(store, tenant_id=tenant_id, task_id=task_id)
    stored = read_goal_checkpoint(latest, tenant_id=tenant_id, task_id=task_id)
    if stored is None:
        raise GoalCheckpointRefusedError(GoalCheckpointRefusal.MISSING_GOAL)
    return latest, stored


def revision_after_goal_appends(latest: TaskCheckpoint, expected_revision: int | None) -> int | None:
    """Revision a live writer must compare with when only goal records were appended since its save.

    Any other writer's checkpoint keeps ``expected_revision`` and so is still refused.
    """
    state = None if latest.runtime is None else latest.runtime.goal_state
    if (
        state is not None
        and state.get("append_checkpoint_id") == latest.checkpoint_id
        and state.get("append_base_revision") == expected_revision
    ):
        return latest.revision
    return expected_revision


def resolve_run_goal(
    source: AcceptedGoalReader,
    store: TaskCheckpointReader | None,
    *,
    tenant_id: str,
    task_id: str,
    goal_ref: GoalRevisionRef,
    resumed: bool,
) -> AcceptedGoal:
    """The goal a live run works for; a resumed run also has to agree with its checkpoint."""
    if resumed and store is not None:
        latest = store.get_latest(task_id, tenant_id)
        if latest is not None and latest.runtime is not None:
            restored = resume_goal_from_checkpoint(
                latest,
                tenant_id=tenant_id,
                task_id=task_id,
                expected_ref=goal_ref,
            )
            if restored is not None:
                return restored.goal
    goal = source.load_current_accepted_goal(tenant_id=tenant_id, goal_id=goal_ref.goal_id)
    if goal is None or goal.tenant_id != tenant_id:
        raise GoalCheckpointRefusedError(GoalCheckpointRefusal.MISSING_GOAL)
    _require_current_ref(goal, goal_ref)
    return goal


def record_goal_once(
    store: TaskCheckpointPersistence,
    *,
    goal: AcceptedGoal,
    task_id: str,
) -> None:
    """Attach the goal after the first checkpoint of the task; later calls change nothing."""
    latest = store.get_latest(task_id, goal.tenant_id)
    if latest is None or latest.runtime is None or latest.runtime.goal_state is not None:
        return
    record_accepted_goal(store, tenant_id=goal.tenant_id, task_id=task_id, goal=goal)


def _append(
    store: TaskCheckpointPersistence,
    latest: TaskCheckpoint,
    *,
    state: GoalCheckpointState,
    goal_ref: GoalRevisionRef,
) -> TaskCheckpoint:
    assert latest.runtime is not None
    checkpoint_id = f"ckpt_{uuid4().hex[:16]}"
    previous = latest.runtime.goal_state
    base_revision = latest.revision
    if previous is not None and previous.get("append_checkpoint_id") == latest.checkpoint_id:
        base_revision = previous.get("append_base_revision")
    state = state.model_copy(
        update={
            "append_checkpoint_id": checkpoint_id,
            "append_base_revision": base_revision,
        }
    )
    checkpoint = latest.model_copy(
        update={
            "checkpoint_id": checkpoint_id,
            "revision": None,
            "store_sequence": None,
            "created_at_utc": SystemTimeProvider.utc_now().isoformat(),
            "task_snapshot": {**latest.task_snapshot, _SNAPSHOT_GOAL_REF_FIELD: asdict(goal_ref)},
            "runtime": latest.runtime.model_copy(update={"goal_state": state.model_dump(mode="json")}),
        }
    )
    return store.save(checkpoint, expected_revision=latest.revision)


__all__ = [
    "GOAL_CHECKPOINT_SCHEMA_VERSION",
    "CheckpointAcceptedGoalSource",
    "CriterionResultRecord",
    "GoalCheckpointRefusal",
    "GoalCheckpointRefusedError",
    "GoalCheckpointState",
    "ResumedGoal",
    "StampedCriterionResult",
    "StoredGoal",
    "checkpoint_goal_refusal",
    "read_goal_checkpoint",
    "record_accepted_goal",
    "record_goal_once",
    "record_goal_progress",
    "resolve_run_goal",
    "resume_goal_from_checkpoint",
    "revision_after_goal_appends",
    "revise_checkpointed_goal",
]
