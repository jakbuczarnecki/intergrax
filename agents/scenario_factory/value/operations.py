# © Artur Czarnecki. All rights reserved.

"""Value operations for the operation catalog.

``VALUE_OPERATIONS`` is added with ``OperationCatalog.extended``. ``value_handlers`` binds the
handlers to one authenticated request; scope and author never come from a payload.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Final

from ..canonical import parse_json_strict
from ..contracts import PrincipalRef, SfxRecord
from ..persistence import SfxPersistenceError, SfxScope
from ..services.catalog import SfxOperation
from ..services.errors import SfxError
from ..services.layer import OperationHandler, SfxResult
from .contracts import HandoffRequest, ValueRequest
from .service import ScenarioValueService

VALUE_ESTIMATE: Final = SfxOperation(
    operation_id="sfx.value_estimate",
    level="L2",
    modes=("ASSISTED", "MANUAL"),
    offline=False,
    writes_shared_state=True,
)
VALUE_HANDOFF: Final = SfxOperation(
    operation_id="sfx.value_handoff",
    level="L0",
    modes=("ASSISTED", "MANUAL"),
    offline=False,
    writes_shared_state=False,
)
VALUE_OPERATIONS: Final = (VALUE_ESTIMATE, VALUE_HANDOFF)

VALUE_INPUTS: Final[Mapping[str, type[SfxRecord]]] = {
    VALUE_ESTIMATE.operation_id: ValueRequest,
    VALUE_HANDOFF.operation_id: HandoffRequest,
}


def value_loader(operation_id: str) -> Callable[[bytes], SfxRecord]:
    """Strict bytes to the payload of ``operation_id``."""
    record_type = VALUE_INPUTS[operation_id]

    def load(content: bytes) -> SfxRecord:
        try:
            return record_type.model_validate(parse_json_strict(content)).verify_digest()
        except ValueError as error:
            raise SfxError("sfx.value.payload", f"not a valid {record_type.SCHEMA_ID}") from error

    return load


def _handler[RecordT: (ValueRequest, HandoffRequest)](
    operation: SfxOperation,
    record_type: type[RecordT],
    scope: SfxScope,
    run: Callable[[RecordT], SfxResult],
) -> OperationHandler:
    def handle(payload: SfxRecord) -> SfxResult:
        if not isinstance(payload, record_type):
            raise SfxError("sfx.value.payload", f"{operation.operation_id} needs {record_type.SCHEMA_ID}")
        if payload.tenant_id != scope.tenant_id:
            raise SfxError("sfx.value.tenant", "the payload belongs to another tenant", pointer="/tenant_id")
        try:
            return run(payload)
        except SfxPersistenceError as error:
            raise SfxError(error.code, "the record store refused the request") from error

    return OperationHandler(value_loader(operation.operation_id), handle)


def value_handlers(
    service: ScenarioValueService, *, scope: SfxScope, principal: PrincipalRef, clock: Callable[[], datetime]
) -> Mapping[str, OperationHandler]:
    """Handlers of one authenticated request."""

    def estimate(payload: ValueRequest) -> SfxResult:
        outcome = service.estimate(scope, payload, created_by=principal, created_at=clock())
        if outcome.report is None:
            raise SfxError("sfx.value.no_estimate", "; ".join(outcome.reasons))
        return SfxResult(
            VALUE_ESTIMATE.operation_id,
            outcome.report.SCHEMA_ID,
            outcome.report.canonical_digest,
            record=outcome.report.model_dump(mode="json", by_alias=True),
        )

    def handoff(payload: HandoffRequest) -> SfxResult:
        briefing = service.handoff(scope, payload)
        return SfxResult(
            VALUE_HANDOFF.operation_id,
            briefing.SCHEMA_ID,
            briefing.canonical_digest,
            record=briefing.model_dump(mode="json", by_alias=True),
        )

    return {
        VALUE_ESTIMATE.operation_id: _handler(VALUE_ESTIMATE, ValueRequest, scope, estimate),
        VALUE_HANDOFF.operation_id: _handler(VALUE_HANDOFF, HandoffRequest, scope, handoff),
    }
