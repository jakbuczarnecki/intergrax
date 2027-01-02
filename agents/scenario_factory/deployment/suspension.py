# © Artur Czarnecki. All rights reserved.

"""The kill switch (SFP-S11-05): suspension state of a scenario's deployments on the platform document store.

One row per scenario, changed by compare-and-set. A run and a write first leave a marker and then read
the state, so a suspension either stops them or finds their marker. A state that is missing or cannot be
read means stop. A suspended deployment stops the writes of the whole scenario, because a proposal names
its scenario and no deployment.
"""

from __future__ import annotations

from collections.abc import Callable

from intergrax.integrations.contracts.document_store import ConditionalDocumentStore, DocumentRecord
from intergrax.integrations.contracts.document_store_process_durability import (
    document_store_survives_process_restart,
)
from pydantic import BaseModel, ConfigDict

from ..execution.errors import ActionRefused
from ..execution.write_stop import WriteEnd
from ..persistence.scope import SfxScope
from .errors import DeploymentRefused
from .journal import WorkJournal
from .ledger import StartLedger
from .partitions import readable, suspension_partition

#: Declared: a suspension is in force within this many seconds of the request.
SUSPENSION_LIMIT_SECONDS = 1.0
_STATE_ROW = "state"
_CAS_ATTEMPTS = 100


class BoardState(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    #: Suspended deployments and the incident that holds each one.
    suspended: dict[str, str]
    #: How often each registered deployment was suspended.
    epochs: dict[str, int]


class SuspensionBoard:
    def __init__(self, store: ConditionalDocumentStore) -> None:
        if not document_store_survives_process_restart(store):
            raise DeploymentRefused(
                "sfx.suspension.store_not_durable",
                "a suspension would be forgotten by a restart; hand in a document store that survives it",
            )
        self._store = store
        self.journal = WorkJournal(store)
        #: The same store: a read of the runs names the starts that were refused before they were queued.
        self.ledger = StartLedger(store)

    def register(self, scope: SfxScope, scenario_id: str, deployment_id: str) -> None:
        """Make the state of a deployment known as active; it never lifts a suspension."""

        def add(state: BoardState) -> BoardState:
            if deployment_id in state.epochs:
                return state
            return BoardState(suspended=state.suspended, epochs={**state.epochs, deployment_id: 0})

        self._change(scope, scenario_id, add, create=True)

    def suspend(self, scope: SfxScope, scenario_id: str, deployment_id: str, incident_id: str) -> str:
        """Suspend at once and return the incident that holds the suspension (the first one stays)."""

        def stop(state: BoardState) -> BoardState:
            if deployment_id in state.suspended:
                return state
            epoch = state.epochs.get(deployment_id, 0) + 1
            return BoardState(
                suspended={**state.suspended, deployment_id: incident_id},
                epochs={**state.epochs, deployment_id: epoch},
            )

        return self._change(scope, scenario_id, stop, create=True).suspended[deployment_id]

    def lift(self, scope: SfxScope, scenario_id: str, deployment_id: str, incident_id: str) -> None:
        """Only the resume decision of the incident service calls this."""

        def go(state: BoardState) -> BoardState:
            if state.suspended.get(deployment_id) != incident_id:
                raise DeploymentRefused(
                    "sfx.suspension.not_suspended", f"{deployment_id} is not suspended by {incident_id}"
                )
            rest = {key: value for key, value in state.suspended.items() if key != deployment_id}
            return BoardState(suspended=rest, epochs=state.epochs)

        self._change(scope, scenario_id, go, create=False)

    def holder(self, scope: SfxScope, scenario_id: str, deployment_id: str) -> str | None:
        """The incident that suspends the deployment, or ``None`` when it is active."""
        state = self._state(scope, scenario_id)
        return None if state is None else state.suspended.get(deployment_id)

    def require_active(self, scope: SfxScope, scenario_id: str, deployment_id: str) -> int:
        """The suspension epoch of an active deployment; anything else is a refusal."""
        state = self._state(scope, scenario_id)
        if state is None or deployment_id not in state.epochs:
            raise DeploymentRefused(
                "sfx.suspension.state_unknown", f"no state is recorded for {deployment_id}; deploy it first"
            )
        if deployment_id in state.suspended:
            raise DeploymentRefused(
                "sfx.suspension.suspended",
                f"{deployment_id} is suspended by {state.suspended[deployment_id]}; a person resumes it",
            )
        return state.epochs[deployment_id]

    # The write path port (``execution.write_stop.WriteStop``).

    def begin_write(self, scope: SfxScope, scenario_id: str, *, key: str) -> str:
        partition = suspension_partition(scope, scenario_id)
        try:
            ticket = self.journal.open_write(partition, key)
            state = self._state(scope, scenario_id)
        except DeploymentRefused as exc:
            raise ActionRefused(exc.code, "nothing was written; " + str(exc)) from exc
        if state is None:
            self.journal.close_write(partition, ticket, WriteEnd.REFUSED)
            raise ActionRefused(
                "sfx.suspension.state_unknown", f"no deployment state of {scenario_id} is recorded; deploy it first"
            )
        if state.suspended:
            incident_id = sorted(state.suspended.values())[0]
            self.journal.close_write(partition, ticket, WriteEnd.REFUSED, refused_by=incident_id)
            raise ActionRefused("sfx.suspension.suspended", f"writes of {scenario_id} are stopped by {incident_id}")
        return ticket

    def end_write(self, scope: SfxScope, scenario_id: str, ticket: str, end: WriteEnd) -> None:
        self.journal.close_write(suspension_partition(scope, scenario_id), ticket, end)

    # Internals.

    def _state(self, scope: SfxScope, scenario_id: str) -> BoardState | None:
        partition = suspension_partition(scope, scenario_id)

        def read() -> BoardState | None:
            row = self._store.get(partition, _STATE_ROW)
            return None if row is None else BoardState.model_validate(dict(row.data))

        return readable(read)

    def _change(
        self, scope: SfxScope, scenario_id: str, change: Callable[[BoardState], BoardState], *, create: bool
    ) -> BoardState:
        partition = suspension_partition(scope, scenario_id)
        for _ in range(_CAS_ATTEMPTS):
            current = readable(lambda: self._store.get(partition, _STATE_ROW))
            if current is None:
                if not create:
                    raise DeploymentRefused("sfx.suspension.state_unknown", f"{scenario_id} has no suspension state")
                state = change(BoardState(suspended={}, epochs={}))
            else:
                stored = dict(current.data)
                state = change(readable(lambda: BoardState.model_validate(stored)))
                if state.model_dump() == stored:
                    return state
            replacement = DocumentRecord(partition_key=partition, row_key=_STATE_ROW, data=state.model_dump())
            if current is None:
                if readable(lambda: self._store.put_if_absent(replacement)):
                    return state
            else:
                expected: DocumentRecord = current
                if readable(lambda: self._store.replace_if_match(expected=expected, replacement=replacement)):
                    return state
        raise DeploymentRefused("sfx.suspension.contention", "the suspension state kept changing; run the call again")
