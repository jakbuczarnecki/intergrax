# © Artur Czarnecki. All rights reserved.

"""Reads of what a deployment did and whether it may run (SFP-S13-01, S13-02).

A run is what the journal and the start ledger of the deployment hold; nothing is derived beyond that.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, Literal

from pydantic import model_validator

from ..contracts import Identifier
from ..contracts.base import ArrayOf, ArtifactVersionRef, PrincipalRef, SfxContractModel, Timestamp, bounded
from ..customer_map.contracts import RediagnosisRequest
from ..deployment.contracts import DeploymentRecord
from ..deployment.errors import DeploymentRefused
from ..deployment.incident_contracts import IncidentRecord
from ..deployment.partitions import suspension_partition
from ..deployment.service import read_deployment
from ..deployment.starter import start_partition
from ..deployment.suspension import SuspensionBoard
from ..persistence import SfxArtifactStore, SfxScope, sfx_artifact_id
from ..persistence.scope import DEPLOYMENT_RECORD_KIND, INCIDENT_RECORD_KIND, REDIAGNOSIS_REQUEST_KIND
from ..register.membership import scenario_artifacts
from . import commands as c
from .layer import SfxResult
from .policy import SfxRequestContext
from .ports import SfxPorts, bound
from .reads import DEFAULT_PAGE, PageLimit
from .support import Operation, command_operation, scope_of, view_result

RunListState = Literal[
    "QUEUED", "STARTED", "DONE", "FAILED", "REFUSED", "STOPPED_BY_INCIDENT", "NOT_RUN", "OUTCOME_UNKNOWN"
]
StartKey = Annotated[str, bounded(500)]


class ListRunsCommand(c.ScenarioCommand):
    """Without ``deployment_id`` the runs of every deployment of the scenario; the cursor is the last row."""

    deployment_id: Identifier | None = None
    after_deployment_id: Identifier | None = None
    after_start_key: StartKey | None = None
    limit: PageLimit = DEFAULT_PAGE

    @model_validator(mode="after")
    def _whole_cursor(self) -> ListRunsCommand:
        if (self.after_deployment_id is None) != (self.after_start_key is None):
            raise ValueError("name both halves of the cursor or neither")
        return self


class ReadDeploymentCommand(c.ScenarioCommand):
    deployment_id: Identifier


class RepeatedDiagnosis(SfxContractModel):
    """One attempt of a requested repeated diagnosis that this start carries."""

    effect_scenario_id: Identifier
    effect_ref: ArtifactVersionRef
    attempt: int
    refused_run_id: Identifier | None
    refused_reason: str | None


class RunSummary(SfxContractModel):
    deployment_id: Identifier
    start_key: StartKey
    state: RunListState
    #: Why it failed or was refused, as the run or the start recorded it; ``None``: nothing was recorded.
    code: str | None
    #: The incident that stopped it.
    stopped_by: Identifier | None
    run_id: str | None
    run_digest: str | None
    #: Whether its record was taken into the portfolio: ``PENDING``, ``ADMITTED`` or ``REFUSED``.
    admission: str | None
    admission_code: str | None
    repeated_diagnosis: RepeatedDiagnosis | None


class RunListView(SfxContractModel):
    schema_version: Literal["sfx.run_list.v1"] = "sfx.run_list.v1"
    scenario_id: Identifier
    runs: ArrayOf[RunSummary]
    next_after_deployment_id: Identifier | None
    next_after_start_key: StartKey | None


class Suspension(SfxContractModel):
    """Who stopped the deployment, when and why; ``None`` fields: its incident record cannot be found."""

    incident_id: Identifier
    suspended_by: PrincipalRef | None
    suspended_at: Timestamp | None
    cause_code: Identifier | None


class DeploymentView(SfxContractModel):
    schema_version: Literal["sfx.deployment_view.v1"] = "sfx.deployment_view.v1"
    deployment: DeploymentRecord
    #: ``NOT_RECORDED``: no state is recorded, so nothing starts; it is not reported as active.
    state: Literal["ACTIVE", "SUSPENDED", "NOT_RECORDED"]
    suspension: Suspension | None
    #: ``sfx.deployment_resume`` has something to lift: suspended, and its incident record is there.
    resume_possible: bool


def _read_deployment(ports: SfxPorts, command: ReadDeploymentCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    records = bound(ports.records, "records")
    board = bound(ports.suspensions, "suspension board")
    record = read_deployment(records, scope, command.scenario_id, command.deployment_id)
    state, suspension = _state(records, board, scope, record)
    view = DeploymentView(
        deployment=record,
        state=state,
        suspension=suspension,
        resume_possible=suspension is not None and suspension.suspended_by is not None,
    )
    return view_result("sfx.read_deployment", view.schema_version, view)


def _state(
    records: SfxArtifactStore, board: SuspensionBoard, scope: SfxScope, record: DeploymentRecord
) -> tuple[Literal["ACTIVE", "SUSPENDED", "NOT_RECORDED"], Suspension | None]:
    try:
        board.require_active(scope, record.scenario_id, record.deployment_id)
    except DeploymentRefused as exc:
        if exc.code == "sfx.suspension.state_unknown":
            return "NOT_RECORDED", None
        if exc.code != "sfx.suspension.suspended":
            raise
    else:
        return "ACTIVE", None
    incident_id = board.holder(scope, record.scenario_id, record.deployment_id)
    if incident_id is None:
        return "ACTIVE", None
    artifact_id = sfx_artifact_id(record.scenario_id, INCIDENT_RECORD_KIND, incident_id)
    incident = records.current(scope, artifact_id, IncidentRecord)
    return "SUSPENDED", Suspension(
        incident_id=incident_id,
        suspended_by=None if incident is None else incident.suspended_by,
        suspended_at=None if incident is None else incident.suspended_at,
        cause_code=None if incident is None else incident.cause_code,
    )


def _list_runs(ports: SfxPorts, command: ListRunsCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    records = bound(ports.records, "records")
    board = bound(ports.suspensions, "suspension board")
    artifacts = scenario_artifacts(records, scope).get(command.scenario_id, [])
    if command.deployment_id is not None:
        deployments = [read_deployment(records, scope, command.scenario_id, command.deployment_id)]
    else:
        found = [
            records.current(scope, key, DeploymentRecord) for kind, key in artifacts if kind == DEPLOYMENT_RECORD_KIND
        ]
        deployments = [item for item in found if item is not None]
    requested = _requested(records, scope, [key for kind, key in artifacts if kind == REDIAGNOSIS_REQUEST_KIND])
    runs = _runs(board, scope, command.scenario_id, deployments, requested)
    after = (command.after_deployment_id or "", command.after_start_key or "")
    rest = [runs[key] for key in sorted(runs) if key > after]
    page = tuple(rest[: command.limit])
    more = len(rest) > len(page)
    view = RunListView(
        scenario_id=command.scenario_id,
        runs=page,
        next_after_deployment_id=page[-1].deployment_id if more else None,
        next_after_start_key=page[-1].start_key if more else None,
    )
    return view_result("sfx.list_runs", view.schema_version, view)


def _requested(
    records: SfxArtifactStore, scope: SfxScope, artifact_ids: list[str]
) -> dict[tuple[str, str], RepeatedDiagnosis]:
    """Every attempt of every request, by the start it asked for; the latest version of an attempt wins."""
    found: dict[tuple[str, str], RepeatedDiagnosis] = {}
    for artifact_id in artifact_ids:
        for request in records.history(scope, artifact_id, RediagnosisRequest):
            found[(request.deployment_id, request.start_key)] = RepeatedDiagnosis(
                effect_scenario_id=request.effect_scenario_id,
                effect_ref=request.effect_ref,
                attempt=request.attempt,
                refused_run_id=request.refused_run_id,
                refused_reason=request.refused_reason,
            )
    return found


def _runs(
    board: SuspensionBoard,
    scope: SfxScope,
    scenario_id: str,
    deployments: list[DeploymentRecord],
    requested: Mapping[tuple[str, str], RepeatedDiagnosis],
) -> dict[tuple[str, str], RunSummary]:
    wanted = {record.deployment_id for record in deployments}
    found: dict[tuple[str, str], RunSummary] = {}

    def note(deployment_id: str, start: str, state: str, row: Mapping[str, Any]) -> None:
        key = (deployment_id, start)
        stopped = row.get("refused_by")
        found[key] = RunSummary.model_validate(
            {
                "deployment_id": deployment_id,
                "start_key": start,
                "state": "STOPPED_BY_INCIDENT" if stopped else state,
                "code": row.get("code"),
                "stopped_by": stopped,
                "run_id": row.get("run_id"),
                "run_digest": row.get("run_digest"),
                "admission": row.get("admission"),
                "admission_code": row.get("admission_code"),
                "repeated_diagnosis": requested.get(key),
            }
        )

    # Refused before they were queued: the latest refusal of a start, replaced below if it was accepted later.
    for record in deployments:
        for anomaly in board.ledger.anomalies(start_partition(scope, record)):
            if anomaly["kind"] == "REFUSED_START":
                note(record.deployment_id, str(anomaly["key"]), "REFUSED", {"code": anomaly["detail"]})
    partition = suspension_partition(scope, scenario_id)
    for row in board.journal.accepted_rows(partition).values():
        if row["deployment_id"] in wanted:
            note(str(row["deployment_id"]), str(row["start"]), "QUEUED", {})
    for row in board.journal.run_rows(partition).values():
        if row["deployment_id"] in wanted:
            note(str(row["deployment_id"]), str(row["start"]), str(row["state"]), row)
    return found


RUN_OPERATIONS: tuple[Operation, ...] = (
    command_operation("sfx.list_runs", "L0", ListRunsCommand, _list_runs, writes=False),
    command_operation("sfx.read_deployment", "L0", ReadDeploymentCommand, _read_deployment, writes=False),
)
