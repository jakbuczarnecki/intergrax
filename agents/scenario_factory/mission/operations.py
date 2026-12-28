# © Artur Czarnecki. All rights reserved.

"""Mission control operations for the operation catalog (R2-W3-05).

``MISSION_OPERATIONS`` is added with ``OperationCatalog.extended``; ``mission_handlers``
binds the handlers to one authenticated request.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Annotated, ClassVar, Final, Literal

from intergrax.contracts.collaborative_work import CollaborativePrincipal
from intergrax.contracts.human_approver import HumanApproverEvidence
from pydantic import SerializerFunctionWrapHandler, model_serializer

from ..canonical import parse_json_strict
from ..contracts import ArrayOf, Identifier, PrincipalRef, SfxRecord
from ..contracts.base import bounded
from ..persistence import SfxPersistenceError, SfxScope
from ..services.catalog import SfxOperation
from ..services.errors import SfxError
from ..services.layer import OperationHandler, SfxResult
from .control import MissionAddress, MissionControlService
from .interventions import MissionIntervention
from .state import MissionStatus
from .stops import MissionState


class MissionCommand(SfxRecord):
    """Payload of every mission operation. It carries no identity of the caller."""

    SCHEMA_ID: ClassVar[str] = "sfx.mission_command.v1"

    schema_version: Literal["sfx.mission_command.v1"]
    tenant_id: Identifier
    scenario_id: Identifier
    mission_id: Identifier
    work_item_id: Identifier
    reason: Annotated[str, bounded(500)]


class MissionStatusView(SfxRecord):
    """Derived view; not an authority and never persisted."""

    SCHEMA_ID: ClassVar[str] = "sfx.mission_status.v1"

    schema_version: Literal["sfx.mission_status.v1"]
    tenant_id: Identifier
    scenario_id: Identifier
    mission_id: Identifier
    state: MissionState
    stop_code: str | None
    reason: str | None
    #: Every pause, stop and escalation so far; only the status read states them.
    interventions: ArrayOf[MissionIntervention] = ()

    # No return annotation: it would replace the published JSON schema of the model.
    @model_serializer(mode="wrap")
    def _omit_no_interventions(self, handler: SerializerFunctionWrapHandler):
        data = handler(self)
        if not self.interventions:
            data.pop("interventions", None)
        return data


def _operation(operation_id: str, *, writes: bool = True) -> SfxOperation:
    return SfxOperation(
        operation_id=operation_id,
        level="L2" if writes else "L0",
        modes=("ASSISTED", "MANUAL"),
        offline=False,
        writes_shared_state=writes,
    )


MISSION_PAUSE: Final = _operation("sfx.mission_pause")
MISSION_RESUME: Final = _operation("sfx.mission_resume")
MISSION_REVOKE: Final = _operation("sfx.mission_revoke_grant")
MISSION_STATUS: Final = _operation("sfx.mission_status", writes=False)
MISSION_STOP: Final = _operation("sfx.mission_stop")
MISSION_OPERATIONS: Final = (MISSION_PAUSE, MISSION_RESUME, MISSION_REVOKE, MISSION_STATUS, MISSION_STOP)


def load_mission_command(content: bytes) -> MissionCommand:
    try:
        return MissionCommand.model_validate(parse_json_strict(content)).verify_digest()
    except ValueError as error:
        raise SfxError("sfx.mission.payload", f"not a valid {MissionCommand.SCHEMA_ID}") from error


def _handler(
    operation: SfxOperation,
    tenant_id: str,
    run: Callable[[MissionCommand, MissionAddress], MissionStatus],
    interventions: Callable[[MissionAddress], tuple[MissionIntervention, ...]] | None = None,
) -> OperationHandler:
    def handle(payload: SfxRecord) -> SfxResult:
        if not isinstance(payload, MissionCommand):
            raise SfxError("sfx.mission.payload", f"not a {MissionCommand.SCHEMA_ID}")
        if payload.tenant_id != tenant_id:
            raise SfxError("sfx.mission.tenant", "the payload belongs to another tenant", pointer="/tenant_id")
        address = MissionAddress(payload.scenario_id, payload.mission_id, payload.work_item_id)
        try:
            status = run(payload, address)
            history = () if interventions is None else interventions(address)
        except SfxPersistenceError as error:
            raise SfxError(error.code, "the mission store refused the request") from error
        view = MissionStatusView.sealed(
            tenant_id=tenant_id,
            scenario_id=payload.scenario_id,
            mission_id=payload.mission_id,
            state=status.state,
            stop_code=status.code,
            reason=status.reason,
            interventions=history,
        )
        return SfxResult(
            operation.operation_id,
            view.SCHEMA_ID,
            view.canonical_digest,
            record=view.model_dump(mode="json", by_alias=True),
        )

    return OperationHandler(load_mission_command, handle)


def mission_handlers(
    service: MissionControlService,
    *,
    scope: SfxScope,
    human: Callable[[], tuple[HumanApproverEvidence, CollaborativePrincipal]],
    actor: PrincipalRef,
) -> Mapping[str, OperationHandler]:
    """Handlers of one authenticated request; identity and scope never come from a payload."""

    def pause(command: MissionCommand, address: MissionAddress) -> MissionStatus:
        human()  # H10: a key, service or agent does not pause a mission
        return service.pause(scope, address, reason=command.reason, by=actor)

    def resume(command: MissionCommand, address: MissionAddress) -> MissionStatus:
        approver, principal = human()
        return service.resume(scope, address, reason=command.reason, approver=approver, principal=principal)

    def revoke(command: MissionCommand, address: MissionAddress) -> MissionStatus:
        approver, principal = human()
        return service.revoke(scope, address, reason=command.reason, approver=approver, principal=principal)

    def status(command: MissionCommand, address: MissionAddress) -> MissionStatus:
        return service.status(scope, address)

    def stop(command: MissionCommand, address: MissionAddress) -> MissionStatus:
        approver, principal = human()
        return service.stop(scope, address, reason=command.reason, approver=approver, principal=principal)

    tenant = scope.tenant_id
    return {
        MISSION_PAUSE.operation_id: _handler(MISSION_PAUSE, tenant, pause),
        MISSION_RESUME.operation_id: _handler(MISSION_RESUME, tenant, resume),
        MISSION_REVOKE.operation_id: _handler(MISSION_REVOKE, tenant, revoke),
        MISSION_STATUS.operation_id: _handler(
            MISSION_STATUS, tenant, status, lambda address: service.interventions(scope, address)
        ),
        MISSION_STOP.operation_id: _handler(MISSION_STOP, tenant, stop),
    }
