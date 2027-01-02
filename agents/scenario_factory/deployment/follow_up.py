# © Artur Czarnecki. All rights reserved.

"""What follows a completed scheduled diagnosis: its recorded run goes to the portfolio once (SFP-S8-09).

The run row of the journal holds the run reference and digest and whether the admission is ``PENDING``,
``ADMITTED`` or ``REFUSED`` with its code. A fault leaves it ``PENDING`` and a later delivery, restart
or start of the deployment finishes it; admitting the same run again changes nothing.
"""

from __future__ import annotations

from typing import Protocol

from ..persistence.artifacts import SfxArtifactStore
from ..persistence.scope import DIAGNOSIS_SCHEDULE_KIND, SfxScope, sfx_artifact_id
from .errors import DeploymentRefused
from .journal import RunRef, RunState, WorkJournal

PENDING = "PENDING"


class RunFollowUp(Protocol):
    """Takes one recorded run in, or refuses it with ``DeploymentRefused``."""

    def admit(self, scope: SfxScope, *, scenario_id: str, run_id: str, run_digest: str) -> None: ...


def is_scheduled(records: SfxArtifactStore, run: RunRef) -> bool:
    artifact_id = sfx_artifact_id(run.scenario_id, DIAGNOSIS_SCHEDULE_KIND, run.deployment_id)
    return records.current_version_number(run.scope, artifact_id) > 0


def admit_pending(journal: WorkJournal, run: RunRef, follow_up: RunFollowUp) -> tuple[str, str] | None:
    """Admit the run of a ``DONE`` row that is still pending; ``None`` when there is nothing to admit.

    A refusal is kept in the row and raised.
    """
    row = journal.run_row(run)
    if row is None or row["state"] != RunState.DONE.value or row.get("admission") != PENDING:
        return None
    try:
        run_id, run_digest = row.get("run_id"), row.get("run_digest")
        if run_id is None or run_digest is None:
            raise DeploymentRefused(
                "sfx.diagnosis.run_unrecorded", "the runner recorded no run of this start; nothing is admitted"
            )
        follow_up.admit(run.scope, scenario_id=run.scenario_id, run_id=str(run_id), run_digest=str(run_digest))
    except DeploymentRefused as refused:
        journal.settle_admission(run, "REFUSED", refused.code)
        raise
    journal.settle_admission(run, "ADMITTED")
    return str(run_id), str(run_digest)
