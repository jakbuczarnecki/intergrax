# © Artur Czarnecki. All rights reserved.

"""Accepted starts, runs and write attempts of one scenario: what a stop has to account for."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any
from uuid import uuid4

from intergrax.integrations.contracts.document_store import ConditionalDocumentStore, DocumentRecord

from ..execution.write_stop import WriteEnd
from ..persistence.scope import SfxScope
from .errors import DeploymentRefused
from .ledger import start_digest
from .partitions import readable, suspension_partition

_PAGE = 500
_CAS_ATTEMPTS = 100
IN_PROGRESS = "IN_PROGRESS"


class RunState(StrEnum):
    STARTED = "STARTED"
    DONE = "DONE"
    FAILED = "FAILED"
    REFUSED = "REFUSED"
    #: The job was lost after it was claimed and before it ran; it is not run afterwards.
    NOT_RUN = "NOT_RUN"
    OUTCOME_UNKNOWN = "OUTCOME_UNKNOWN"


@dataclass(frozen=True, slots=True)
class RunRef:
    """One start of one deployment."""

    scope: SfxScope
    scenario_id: str
    deployment_id: str
    start: str

    @property
    def partition(self) -> str:
        return suspension_partition(self.scope, self.scenario_id)

    @property
    def digest(self) -> str:
        return start_digest(f"{len(self.deployment_id)}:{self.deployment_id}:{self.start}")


class WorkJournal:
    def __init__(self, store: ConditionalDocumentStore) -> None:
        self._store = store

    # Accepted starts: the suspension epoch under which a job was admitted to the queue.

    def accept(self, run: RunRef, epoch: int) -> None:
        data = {"deployment_id": run.deployment_id, "start": run.start, "epoch": epoch}
        self._put_if_absent(run.partition, f"accepted:{run.digest}", data)

    def accepted_epoch(self, run: RunRef) -> int | None:
        row = self._get(run.partition, f"accepted:{run.digest}")
        return None if row is None else int(row.data["epoch"])

    # Runs.

    def claim_run(self, run: RunRef, state: RunState = RunState.STARTED, code: str | None = None) -> bool:
        data = {"deployment_id": run.deployment_id, "start": run.start, "state": state.value, "code": code}
        return self._put_if_absent(run.partition, f"run:{run.digest}", data)

    def run_row(self, run: RunRef) -> Mapping[str, Any] | None:
        row = self._get(run.partition, f"run:{run.digest}")
        return None if row is None else row.data

    def run_state(self, run: RunRef) -> RunState | None:
        row = self.run_row(run)
        return None if row is None else RunState(str(row["state"]))

    def finish_run(
        self,
        run: RunRef,
        state: RunState,
        code: str | None = None,
        refused_by: str | None = None,
        result: Mapping[str, str | None] | None = None,
    ) -> None:
        """Only an unfinished run changes; a settled state stays. ``result`` is what the run recorded."""
        open_states = (RunState.STARTED.value, RunState.OUTCOME_UNKNOWN.value)
        row_key = f"run:{run.digest}"
        for _ in range(_CAS_ATTEMPTS):
            current = self._get(run.partition, row_key)
            if current is None or current.data["state"] not in open_states:
                return
            data = {**current.data, **(result or {}), "state": state.value, "code": code, "refused_by": refused_by}
            if self._replace(current, data):
                return
        raise DeploymentRefused("sfx.suspension.contention", "the run row kept changing; run the call again")

    def settle_admission(self, run: RunRef, admission: str, code: str | None = None) -> None:
        """Only a pending admission changes, so a settled one stays."""
        current = self._get(run.partition, f"run:{run.digest}")
        if current is None or current.data.get("admission") != "PENDING":
            return
        self._replace(current, {**current.data, "admission": admission, "admission_code": code})

    def pending_admissions(self, run: RunRef) -> tuple[RunRef, ...]:
        """Other starts of the same deployment whose completed run is not admitted yet."""
        return tuple(
            RunRef(run.scope, run.scenario_id, run.deployment_id, str(row["start"]))
            for row in self.run_rows(run.partition).values()
            if row.get("admission") == "PENDING"
            and row["deployment_id"] == run.deployment_id
            and row["start"] != run.start
        )

    # Write attempts.

    def open_write(self, partition: str, key: str) -> str:
        ticket = f"write:{start_digest(key)}:{uuid4().hex}"
        self._put_if_absent(partition, ticket, {"key": key, "state": IN_PROGRESS, "refused_by": None})
        return ticket

    def close_write(self, partition: str, ticket: str, end: WriteEnd, refused_by: str | None = None) -> None:
        current = self._get(partition, ticket)
        if current is None or current.data["state"] != IN_PROGRESS:
            return
        self._replace(current, {**current.data, "state": end.value, "refused_by": refused_by})

    # Listing.

    def accepted_rows(self, partition: str) -> dict[str, Mapping[str, Any]]:
        return self._rows(partition, "accepted:")

    def run_rows(self, partition: str) -> dict[str, Mapping[str, Any]]:
        return self._rows(partition, "run:")

    def write_rows(self, partition: str) -> dict[str, Mapping[str, Any]]:
        return self._rows(partition, "write:")

    # Internals.

    def _get(self, partition: str, row_key: str) -> DocumentRecord | None:
        return readable(lambda: self._store.get(partition, row_key))

    def _put_if_absent(self, partition: str, row_key: str, data: Mapping[str, Any]) -> bool:
        record = DocumentRecord(partition_key=partition, row_key=row_key, data=dict(data))
        return readable(lambda: self._store.put_if_absent(record))

    def _replace(self, current: DocumentRecord, data: Mapping[str, Any]) -> bool:
        replacement = DocumentRecord(partition_key=current.partition_key, row_key=current.row_key, data=dict(data))
        return readable(lambda: self._store.replace_if_match(expected=current, replacement=replacement))

    def _rows(self, partition: str, prefix: str) -> dict[str, Mapping[str, Any]]:
        found: dict[str, Mapping[str, Any]] = {}
        cursor: str | None = None
        while True:
            page = readable(lambda: self._store.query(partition, limit=_PAGE, row_key_prefix=prefix, cursor=cursor))
            found.update({row.row_key: row.data for row in page.documents})
            cursor = page.next_cursor
            if cursor is None:
                return found
