# © Artur Czarnecki. All rights reserved.

"""Envelope operations for the operation catalog (R2-W3-05).

``AUTONOMY_OPERATIONS`` is added with ``OperationCatalog.extended``. ``autonomy_handlers``
binds the handlers to one authenticated request, because a handler receives only the payload.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Final

from intergrax.contracts.collaborative_work import CollaborativePrincipal
from intergrax.contracts.human_approver import HumanApproverEvidence

from ..canonical import parse_json_strict
from ..contracts import PrincipalRef, SfxRecord
from ..persistence import SfxPersistenceError, SfxScope
from ..services.catalog import SfxOperation
from ..services.errors import SfxError
from ..services.layer import OperationHandler, SfxResult
from .contracts import GrantQuery, GrantRequest, GrantRevocation
from .service import AutonomyGrantService

GRANT_RECORD: Final = SfxOperation(
    operation_id="sfx.autonomy_record",
    level="L2",
    modes=("ASSISTED", "MANUAL"),
    offline=False,
    writes_shared_state=True,
)
GRANT_READ: Final = SfxOperation(
    operation_id="sfx.autonomy_read",
    level="L0",
    modes=("ASSISTED", "MANUAL"),
    offline=False,
    writes_shared_state=False,
)
GRANT_REVOKE: Final = SfxOperation(
    operation_id="sfx.autonomy_revoke",
    level="L2",
    modes=("ASSISTED", "MANUAL"),
    offline=False,
    writes_shared_state=True,
)
GRANT_STATUS: Final = SfxOperation(
    operation_id="sfx.autonomy_status",
    level="L0",
    modes=("ASSISTED", "MANUAL"),
    offline=False,
    writes_shared_state=False,
)
AUTONOMY_OPERATIONS: Final = (GRANT_READ, GRANT_RECORD, GRANT_REVOKE, GRANT_STATUS)

Human = Callable[[], tuple[HumanApproverEvidence, CollaborativePrincipal]]
"""The approval evidence of the caller; it refuses a caller that is not an authenticated human."""
Contributors = Callable[[GrantRequest], tuple[PrincipalRef, ...]]


def _loader[RecordT: SfxRecord](record_type: type[RecordT]) -> Callable[[bytes], RecordT]:
    def load(content: bytes) -> RecordT:
        try:
            return record_type.model_validate(parse_json_strict(content)).verify_digest()
        except ValueError as error:
            raise SfxError("sfx.autonomy.payload", f"not a valid {record_type.SCHEMA_ID}") from error

    return load


#: Payload type and strict loader of every operation, for the composed catalog.
AUTONOMY_INPUTS: Final[Mapping[str, type[SfxRecord]]] = {
    GRANT_READ.operation_id: GrantQuery,
    GRANT_RECORD.operation_id: GrantRequest,
    GRANT_REVOKE.operation_id: GrantRevocation,
    GRANT_STATUS.operation_id: GrantQuery,
}


def autonomy_loader(operation_id: str) -> Callable[[bytes], SfxRecord]:
    return _loader(AUTONOMY_INPUTS[operation_id])


def _result(operation: SfxOperation, record: SfxRecord) -> SfxResult:
    return SfxResult(
        operation.operation_id,
        record.SCHEMA_ID,
        record.canonical_digest,
        record=record.model_dump(mode="json", by_alias=True),
    )


def _handler[RecordT: SfxRecord](
    operation: SfxOperation,
    record_type: type[RecordT],
    tenant_id: str,
    run: Callable[[RecordT], SfxRecord],
) -> OperationHandler:
    def handle(payload: SfxRecord) -> SfxResult:
        if not isinstance(payload, record_type):
            raise SfxError("sfx.autonomy.payload", f"not a {record_type.SCHEMA_ID}")
        if payload.model_dump(mode="json").get("tenant_id") != tenant_id:
            raise SfxError("sfx.autonomy.tenant", "the payload belongs to another tenant", pointer="/tenant_id")
        try:
            return _result(operation, run(payload))
        except SfxPersistenceError as error:
            raise SfxError(error.code, "the grant store refused the request") from error

    return OperationHandler(_loader(record_type), handle)


def autonomy_handlers(
    service: AutonomyGrantService,
    *,
    scope: SfxScope,
    human: Human,
    contributors: Contributors,
) -> Mapping[str, OperationHandler]:
    """Handlers of one authenticated request; identity and scope never come from a payload."""

    def record(payload: GrantRequest) -> SfxRecord:
        approver, principal = human()
        return service.record(
            scope, payload, approver=approver, principal=principal, contributors=contributors(payload)
        )

    def read(payload: GrantQuery) -> SfxRecord:
        return service.read(scope, payload.scenario_id, payload.mission_id)

    def status(payload: GrantQuery) -> SfxRecord:
        return service.status(scope, payload.scenario_id, payload.mission_id)

    def revoke(payload: GrantRevocation) -> SfxRecord:
        approver, principal = human()
        return service.revoke(
            scope,
            payload.scenario_id,
            payload.mission_id,
            reason=payload.reason,
            approver=approver,
            principal=principal,
        )

    tenant = scope.tenant_id
    return {
        GRANT_RECORD.operation_id: _handler(GRANT_RECORD, GrantRequest, tenant, record),
        GRANT_READ.operation_id: _handler(GRANT_READ, GrantQuery, tenant, read),
        GRANT_STATUS.operation_id: _handler(GRANT_STATUS, GrantQuery, tenant, status),
        GRANT_REVOKE.operation_id: _handler(GRANT_REVOKE, GrantRevocation, tenant, revoke),
    }
