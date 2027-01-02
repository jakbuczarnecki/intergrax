# © Artur Czarnecki. All rights reserved.

"""The doors of the data plane holdings (SFP-S13-01, SFP-S7-02): read, delete on request, verify.

Only digests and store names leave; no content does. Registering a processing record, taking data in and
the retention job have no door here.
"""

from __future__ import annotations

from functools import partial
from typing import Final

from ..contracts.base import Identifier
from ..persistence import SfxScope
from ..persistence.scope import DATA_HOLDING_KIND
from ..services import commands as c
from ..services.errors import SfxError
from ..services.layer import SfxResult
from ..services.policy import SfxRequestContext
from ..services.ports import SfxPorts, bound
from ..services.support import actor_of, command_operation, human_approver, record_result, scope_of
from .dataplane import CustomerDataPlane
from .processing_contracts import CustomerDataProcessingRecord, DataHoldingRecord
from .processing_ref import ProcessingRef
from .service import SourceIntakeService


class DataProcessingCommand(c.ScenarioCommand):
    processing_id: Identifier


def _ref(ports: SfxPorts, scope: SfxScope, command: DataProcessingCommand) -> ProcessingRef:
    """The work item comes from the stored processing record, never from the caller."""
    ref = partial(ProcessingRef, scope, scenario_id=command.scenario_id, processing_id=command.processing_id)
    artifact_id = ref(work_item_id="").artifact_id()
    record = bound(ports.records, "records").current(scope, artifact_id, CustomerDataProcessingRecord)
    if record is None:
        raise SfxError("sfx.persistence.not_found", "no data processing record with this id for this scenario")
    return ref(work_item_id=record.work_item_id)


def _plane(ports: SfxPorts) -> CustomerDataPlane:
    return CustomerDataPlane(
        records=bound(ports.records, "records"),
        intake=SourceIntakeService(
            content_store=bound(ports.content_store, "artifact content store"), scanner=ports.malware_scanner
        ),
        eraser=bound(ports.content_eraser, "content eraser"),
        clock=ports.clock,
    )


def _read(ports: SfxPorts, command: DataProcessingCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    ref = _ref(ports, scope, command)
    held = bound(ports.records, "records").current(scope, ref.artifact_id(DATA_HOLDING_KIND), DataHoldingRecord)
    if held is None:
        raise SfxError("sfx.persistence.not_found", "this processing holds nothing; no data was released under it")
    return record_result("sfx.data_holding_read", held)


def _delete(ports: SfxPorts, command: DataProcessingCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    # Erasing cannot be undone: a person asks for it.
    human_approver(context, scope.tenant_id)
    proof = _plane(ports).delete(_ref(ports, scope, command), principal=actor_of(context))
    return record_result("sfx.data_processing_delete", proof)


def _verify(ports: SfxPorts, command: DataProcessingCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    proof = _plane(ports).verify_deletion(_ref(ports, scope, command))
    return record_result("sfx.data_deletion_verify", proof)


DATA_PLANE_OPERATIONS: Final = (
    command_operation("sfx.data_holding_read", "L0", DataProcessingCommand, _read, writes=False),
    command_operation("sfx.data_processing_delete", "L2", DataProcessingCommand, _delete),
    command_operation("sfx.data_deletion_verify", "L0", DataProcessingCommand, _verify, writes=False),
)
