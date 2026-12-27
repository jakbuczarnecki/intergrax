# © Artur Czarnecki. All rights reserved.

"""Effect progress of one job in the platform long-running checkpoint stream.

The checkpoint is written with compare-and-swap before the handoff is called and again when its
outcome is known, so a later delivery can tell "not called", "called, outcome unknown" and
"called, result known" apart. Only references to the result are kept, never the generated files.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from intergrax.runtime.long_running.models import TaskCheckpoint
from intergrax.runtime.task.task_state import TaskState

from agents.scenario_factory.contracts import EngineeringJobFailure, EngineeringJobOutput, SefJobRef
from agents.scenario_factory.contracts.base import SfxContractModel
from agents.scenario_factory.persistence import ScenarioCheckpointStore, SfxScope, sfx_task_id

EffectPhase = Literal["STARTED", "DONE", "REFUSED", "UNCERTAIN"]


class JobProgress(SfxContractModel):
    phase: EffectPhase
    attempt: int
    output: EngineeringJobOutput | None = None
    sef_job_ref: SefJobRef | None = None
    failure: EngineeringJobFailure | None = None

    def task_state(self) -> TaskState:
        """``TaskState`` of this phase, after the mapping of ADR-SFX-002 D7."""
        if self.phase == "STARTED":
            return TaskState.RUNNING
        if self.phase != "DONE":
            return TaskState.FAILED
        return TaskState.COMPLETED if self.output is not None else TaskState.WAITING_FOR_RESOURCES


class JobCheckpoint:
    """The latest progress of a job and the revision a writer must present to replace it."""

    def __init__(self, progress: JobProgress | None, checkpoint: TaskCheckpoint | None) -> None:
        self.progress = progress
        self.checkpoint = checkpoint


def read_progress(store: ScenarioCheckpointStore, scope: SfxScope, job_id: str) -> JobCheckpoint:
    checkpoint = store.latest(scope, job_id)
    if checkpoint is None:
        return JobCheckpoint(None, None)
    return JobCheckpoint(JobProgress.model_validate(checkpoint.task_snapshot), checkpoint)


def save_progress(
    store: ScenarioCheckpointStore,
    scope: SfxScope,
    job_id: str,
    progress: JobProgress,
    *,
    previous: JobCheckpoint,
    at: datetime,
) -> JobCheckpoint:
    """Append ``progress`` after ``previous``; ``SfxConflict`` when another writer was first."""
    saved = store.save(
        scope,
        job_id,
        TaskCheckpoint(
            task_id=sfx_task_id(scope, job_id),
            tenant_id=scope.tenant_id,
            resume_token=job_id,
            task_state=progress.task_state(),
            task_snapshot=progress.model_dump(mode="json"),
            created_at_utc=at.isoformat(),
        ),
        expected_revision=None if previous.checkpoint is None else previous.checkpoint.revision,
    )
    return JobCheckpoint(progress, saved)
