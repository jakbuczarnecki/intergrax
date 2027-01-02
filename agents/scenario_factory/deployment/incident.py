# © Artur Czarnecki. All rights reserved.

"""Suspension, its incident record and the resume decision (SFP-S11-05).

Anyone may suspend, also an automatic actor; only a person resumes. The stop is stored first and
the record after it, so a failure to write the record leaves the deployment suspended.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from datetime import datetime
from uuid import uuid4

from pydantic import ValidationError

from ..contracts import PrincipalRef
from ..persistence.artifacts import SfxArtifactStore
from ..persistence.scope import INCIDENT_RECORD_KIND, SfxScope, sfx_artifact_id
from .errors import DeploymentRefused
from .incident_contracts import AffectedRun, AffectedWrite, IncidentEvidence, IncidentRecord, Resumption
from .journal import IN_PROGRESS, RunState
from .partitions import suspension_partition
from .service import read_deployment
from .suspension import SUSPENSION_LIMIT_SECONDS, SuspensionBoard

_UNSETTLED_RUNS = (RunState.STARTED.value, RunState.OUTCOME_UNKNOWN.value)
_UNSETTLED_WRITES = (IN_PROGRESS, "OUTCOME_UNKNOWN")


class IncidentService:
    def __init__(
        self,
        *,
        records: SfxArtifactStore,
        board: SuspensionBoard,
        clock: Callable[[], datetime],
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._records = records
        self._board = board
        self._clock = clock
        self._monotonic = monotonic

    def suspend(
        self,
        scope: SfxScope,
        scenario_id: str,
        deployment_id: str,
        *,
        cause_code: str,
        suspended_by: PrincipalRef,
        evidence: Sequence[IncidentEvidence] = (),
        accepted_dependents: tuple[str, ...] = (),
    ) -> IncidentRecord:
        """Stop first, then record. A suspension that already holds keeps its incident.

        A person who suspends a scenario that others use names exactly these dependents (SFP-S16-02).
        """
        deployment = read_deployment(self._records, scope, scenario_id, deployment_id)
        if suspended_by.actor_kind == "HUMAN":
            self._require_accepted(scope, scenario_id, deployment_id, accepted_dependents)
        asked = self._monotonic()
        candidate = f"inc-{uuid4().hex}"
        incident_id = self._board.suspend(scope, scenario_id, deployment_id, candidate)
        measured: int | None = None
        if incident_id == candidate:
            if self._board.holder(scope, scenario_id, deployment_id) != incident_id:
                raise DeploymentRefused("sfx.suspension.not_in_force", "the stored state does not show the stop; retry")
            measured = round((self._monotonic() - asked) * 1000)
        existing = self._find(scope, scenario_id, incident_id)
        if existing is not None:
            return existing
        runs, writes = self._affected(scope, scenario_id, deployment_id, incident_id, ())
        running = IncidentEvidence(evidence_id="deployment-record", digest=deployment.canonical_digest)
        return self._publish(
            scope,
            version=1,
            author=suspended_by,
            work_item_id=deployment.work_item_id,
            scenario_id=scenario_id,
            incident_id=incident_id,
            deployment_id=deployment_id,
            package=deployment.package,
            cause_code=cause_code,
            suspended_at=self._clock().isoformat(),
            suspended_by=suspended_by,
            confirmed_after_ms=measured,
            limit_ms=round(SUSPENSION_LIMIT_SECONDS * 1000),
            runs=runs,
            writes=writes,
            evidence=(running, *evidence),
            resumption=None,
        )

    def _require_accepted(
        self, scope: SfxScope, scenario_id: str, deployment_id: str, accepted: tuple[str, ...]
    ) -> None:
        # The links read the register, which reads deployments: imported here to break that cycle.
        from ..links.dependents import dependents_of
        from ..links.errors import LinkRefused

        try:
            affected = dependents_of(self._records, scope, scenario_id)
        except LinkRefused:
            return  # stopping is the safe direction: an unreadable declaration never delays the kill switch
        if not affected or tuple(sorted(set(accepted))) == affected:
            return
        if self._board.holder(scope, scenario_id, deployment_id) is not None:
            return  # the stop already holds
        raise DeploymentRefused(
            "sfx.suspension.dependents",
            f"suspending {scenario_id} affects {', '.join(affected)}; name exactly these scenarios and ask again",
        )

    def assess(
        self,
        scope: SfxScope,
        scenario_id: str,
        incident_id: str,
        *,
        assessed_by: PrincipalRef,
        evidence: Sequence[IncidentEvidence] = (),
    ) -> IncidentRecord:
        """A new version with what became of the affected runs and writes, and any further evidence."""
        current = self.current(scope, scenario_id, incident_id)
        known = {item.run_key for item in current.runs} | {item.attempt_id for item in current.writes}
        runs, writes = self._affected(scope, scenario_id, current.deployment_id, incident_id, known)
        held = {item.evidence_id: item for item in current.evidence}
        for item in evidence:
            if held.setdefault(item.evidence_id, item) != item:
                raise DeploymentRefused(
                    "sfx.incident.evidence_changed",
                    f"evidence {item.evidence_id} already has another digest; use another id",
                )
        return self._next(scope, current, assessed_by, runs=runs, writes=writes, evidence=tuple(held.values()))

    def resume(
        self,
        scope: SfxScope,
        scenario_id: str,
        deployment_id: str,
        *,
        resumed_by: PrincipalRef,
        reason_code: str,
    ) -> IncidentRecord:
        if resumed_by.actor_kind != "HUMAN":
            raise DeploymentRefused("sfx.deployment.not_a_person", "only a person resumes a suspended deployment")
        incident_id = self._board.holder(scope, scenario_id, deployment_id)
        if incident_id is None:
            raise DeploymentRefused("sfx.suspension.not_suspended", f"{deployment_id} is not suspended")
        current = self.current(scope, scenario_id, incident_id)
        decision = Resumption(resumed_by=resumed_by, resumed_at=self._clock().isoformat(), reason_code=reason_code)
        record = self._next(scope, current, resumed_by, resumption=decision)
        self._board.lift(scope, scenario_id, deployment_id, incident_id)
        return record

    def current(self, scope: SfxScope, scenario_id: str, incident_id: str) -> IncidentRecord:
        record = self._find(scope, scenario_id, incident_id)
        if record is None:
            raise DeploymentRefused(
                "sfx.incident.missing", f"{incident_id} has no record; call suspend again to record it"
            )
        return record

    # Internals.

    def _find(self, scope: SfxScope, scenario_id: str, incident_id: str) -> IncidentRecord | None:
        artifact_id = sfx_artifact_id(scenario_id, INCIDENT_RECORD_KIND, incident_id)
        return self._records.current(scope, artifact_id, IncidentRecord)

    def _affected(
        self,
        scope: SfxScope,
        scenario_id: str,
        deployment_id: str,
        incident_id: str,
        known: set[str] | tuple[()],
    ) -> tuple[tuple[AffectedRun, ...], tuple[AffectedWrite, ...]]:
        """Unfinished at this moment, refused by this incident, or listed before."""
        journal = self._board.journal
        partition = suspension_partition(scope, scenario_id)
        rows = journal.run_rows(partition)
        runs = [
            AffectedRun(run_key=str(row["start"]), deployment_id=deployment_id, state=row["state"])
            for row in rows.values()
            if row["deployment_id"] == deployment_id
            and (row["state"] in _UNSETTLED_RUNS or row.get("refused_by") == incident_id or row["start"] in known)
        ]
        for key, row in journal.accepted_rows(partition).items():
            if row["deployment_id"] == deployment_id and key.replace("accepted:", "run:", 1) not in rows:
                runs.append(AffectedRun(run_key=str(row["start"]), deployment_id=deployment_id, state="QUEUED"))
        writes = [
            AffectedWrite(attempt_id=ticket, idempotency_key=str(row["key"]), state=row["state"])
            for ticket, row in journal.write_rows(partition).items()
            if row["state"] in _UNSETTLED_WRITES or row.get("refused_by") == incident_id or ticket in known
        ]
        return tuple(runs), tuple(writes)

    def _next(
        self, scope: SfxScope, current: IncidentRecord, author: PrincipalRef, **changes: object
    ) -> IncidentRecord:
        stamp = {"schema_version", "canonical_digest", "artifact_id", "version", "created_at", "created_by"}
        kept = {name: value for name, value in current if name not in stamp | {"tenant_id", "workspace_id"}}
        return self._publish(scope, version=current.version + 1, author=author, **{**kept, **changes})

    def _publish(self, scope: SfxScope, *, version: int, author: PrincipalRef, **fields: object) -> IncidentRecord:
        incident_id, scenario_id = str(fields["incident_id"]), str(fields["scenario_id"])
        try:
            record = IncidentRecord.sealed(
                tenant_id=scope.tenant_id,
                workspace_id=scope.workspace_id,
                artifact_id=sfx_artifact_id(scenario_id, INCIDENT_RECORD_KIND, incident_id),
                version=version,
                created_at=self._clock().isoformat(),
                created_by=author,
                **fields,
            )
        except ValidationError as error:
            first = error.errors()[0]
            where = "/".join(str(part) for part in first["loc"]) or "record"
            raise DeploymentRefused(
                "sfx.incident.invalid", f"{where}: {first['msg']}; the deployment stays suspended, correct and retry"
            ) from error
        self._records.append_envelope(scope, record)
        return record
