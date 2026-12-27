# © Artur Czarnecki. All rights reserved.

"""Dossier operations for ``OperationCatalog.extended`` and their service handlers.

Approving is not an operation: it needs the authenticated approver evidence of a door and
goes through ``DossierExportService.approve_export``. Export verifies the binding itself.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import ClassVar, Final, Literal

from ..blueprint import ApprovalError
from ..catalog.operations import ActorSource, Clock, request_handler, result
from ..contracts import ArtifactVersionRef, Identifier, ScenarioApprovalRef, SfxRecord
from ..persistence import SfxScope
from ..services import OperationHandler, SfxError, SfxOperation, SfxResult
from .assembler import DossierAssembler
from .errors import DossierError
from .export import DossierExportService
from .models import DossierRequest


class DossierExportRequest(SfxRecord):
    SCHEMA_ID: ClassVar[str] = "sfx.dossier_export_request.v1"

    schema_version: Literal["sfx.dossier_export_request.v1"]
    tenant_id: Identifier
    workspace_id: Identifier
    scenario_id: Identifier
    dossier_ref: ArtifactVersionRef
    approval: ScenarioApprovalRef


DOSSIER_ASSEMBLE: Final = SfxOperation(
    operation_id="sfx.dossier_assemble",
    level="L1",
    modes=("ASSISTED", "MANUAL"),
    offline=False,
    writes_shared_state=True,
)
DOSSIER_EXPORT: Final = SfxOperation(
    operation_id="sfx.dossier_export",
    level="L1",
    modes=("ASSISTED", "MANUAL"),
    offline=False,
    writes_shared_state=False,
)
DOSSIER_OPERATIONS: Final = (DOSSIER_ASSEMBLE, DOSSIER_EXPORT)


def _refusing[R: SfxRecord](run: Callable[[R], SfxResult]) -> Callable[[R], SfxResult]:
    def _run(request: R) -> SfxResult:
        try:
            return run(request)
        except DossierError as error:
            raise SfxError(error.code, error.message) from error
        except ApprovalError as error:
            raise SfxError(error.code, str(error)) from error

    return _run


def dossier_handlers(
    assembler: DossierAssembler, exports: DossierExportService, *, actor: ActorSource, clock: Clock
) -> Mapping[str, OperationHandler]:
    def _assemble(request: DossierRequest) -> SfxResult:
        assembly = assembler.assemble(request, actor=actor(), at=clock())
        return result(DOSSIER_ASSEMBLE, request, assembly.model_dump(mode="json"))

    def _export(request: DossierExportRequest) -> SfxResult:
        export = exports.export(
            SfxScope(request.tenant_id, request.workspace_id),
            scenario_id=request.scenario_id,
            dossier_ref=request.dossier_ref,
            approval=request.approval,
        )
        return SfxResult(
            DOSSIER_EXPORT.operation_id,
            export.dossier.SCHEMA_ID,
            export.dossier.canonical_digest,
            canonical_bytes=export.content,
        )

    return {
        DOSSIER_ASSEMBLE.operation_id: request_handler(DossierRequest, _refusing(_assemble)),
        DOSSIER_EXPORT.operation_id: request_handler(DossierExportRequest, _refusing(_export)),
    }
