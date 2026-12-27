# © Artur Czarnecki. All rights reserved.

"""Scoped checkpoints on the long-running store (the platform ships no in-memory one)."""

from __future__ import annotations

from pathlib import Path

import pytest
from agents.scenario_factory.persistence import (
    ScenarioCheckpointStore,
    SfxConflict,
    SfxScope,
    SfxScopeViolation,
    sfx_task_id,
)
from agents.scenario_factory.tests.persistence.support import FOREIGN_SCOPES, SCOPE
from intergrax.runtime.long_running.models import TaskCheckpoint
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from intergrax.runtime.task.task_state import TaskState

pytestmark = pytest.mark.unit


def _checkpoint(token: str = "resume-1") -> TaskCheckpoint:
    return TaskCheckpoint(
        task_id=sfx_task_id(SCOPE, "job-1"),
        tenant_id=SCOPE.tenant_id,
        resume_token=token,
        task_state=TaskState.RUNNING,
    )


def _store(tmp_path: Path) -> ScenarioCheckpointStore:
    return ScenarioCheckpointStore(SQLiteTaskCheckpointStore(db_path=tmp_path / "checkpoints.sqlite"))


def test_checkpoint_survives_restart_and_moves_by_cas(tmp_path: Path) -> None:
    first = _store(tmp_path).save(SCOPE, "job-1", _checkpoint(), expected_revision=None)

    reopened = _store(tmp_path)
    latest = reopened.latest(SCOPE, "job-1")
    assert latest is not None and latest.resume_token == "resume-1"
    reopened.save(SCOPE, "job-1", _checkpoint("resume-2"), expected_revision=first.revision)
    with pytest.raises(SfxConflict):
        reopened.save(SCOPE, "job-1", _checkpoint("resume-3"), expected_revision=first.revision)
    assert [item.resume_token for item in reopened.history(SCOPE, "job-1")] == ["resume-1", "resume-2"]


@pytest.mark.parametrize("foreign", FOREIGN_SCOPES)
def test_checkpoints_are_isolated(tmp_path: Path, foreign: SfxScope) -> None:
    store = _store(tmp_path)
    store.save(SCOPE, "job-1", _checkpoint(), expected_revision=None)

    assert store.latest(foreign, "job-1") is None
    assert store.history(foreign, "job-1") == ()
    with pytest.raises(SfxScopeViolation):
        store.save(foreign, "job-1", _checkpoint(), expected_revision=None)
