# © Artur Czarnecki. All rights reserved.

"""The doors of the takeover of a described scenario (SFP-S13-01, SFP-S15-02): take over, read.

The documents pass source intake; the intake manifest is stored with the scenario, so that what was
released stays findable for retention and deletion. Only the upload entrance has a door.
"""

from __future__ import annotations

import base64
import binascii
from typing import Annotated, Final

from pydantic import StringConstraints

from ..contracts.base import ArrayOf, Identifier, Slug
from ..intake import IntakeScope, SourceIntakeManifest, SourceIntakeService
from ..persistence import sfx_artifact_id
from ..persistence.scope import TAKEOVER_KIND
from ..services import commands as c
from ..services.errors import SfxError
from ..services.layer import SfxResult
from ..services.policy import SfxRequestContext
from ..services.ports import SfxPorts, bound
from ..services.product import INTAKE_KIND, current_problem
from ..services.support import actor_of, command_operation, principal_of, record_result, scope_of
from .records import ScenarioTakeoverRecord
from .service import Description, take_over_upload

#: Base64 of the one MiB a document may have.
MAX_DOCUMENT_BASE64: Final = 1_400_000


class DescriptionUpload(c.SfxContractModel):
    source_id: Identifier
    origin: Annotated[str, StringConstraints(min_length=1, max_length=512)]
    content_base64: Annotated[str, StringConstraints(max_length=MAX_DOCUMENT_BASE64)]


class TakeOverCommand(c.ScenarioCommand):
    mission_id: Identifier
    scenario_name: Slug
    documents: ArrayOf[DescriptionUpload]


class TakeoverQuery(c.ScenarioCommand):
    pass


def _description(item: DescriptionUpload) -> Description:
    try:
        content = base64.b64decode(item.content_base64, validate=True)
    except binascii.Error as error:
        raise SfxError("sfx.validation.failed", f"document {item.source_id}: send the content as base64") from error
    return Description(source_id=item.source_id, origin=item.origin, content=content)


def _take(ports: SfxPorts, command: TakeOverCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    records = bound(ports.records, "records")
    work_item_id = current_problem(ports, scope, command.scenario_id).work_item_id
    documents = [_description(item) for item in command.documents]
    intake = SourceIntakeService(
        content_store=bound(ports.content_store, "artifact content store"), scanner=ports.malware_scanner
    )
    authorized = IntakeScope(scope.tenant_id, scope.workspace_id, command.mission_id)

    def keep[KeptT: (SourceIntakeManifest, ScenarioTakeoverRecord)](artifact_id: str, record: KeptT) -> KeptT:
        stored = records.current(scope, artifact_id, type(record))
        if stored is not None and stored.canonical_digest == record.canonical_digest:
            return stored
        records.publish(
            scope,
            record,
            work_item_id=work_item_id,
            artifact_id=artifact_id,
            version=records.current_version_number(scope, artifact_id) + 1,
            at=ports.clock(),
            principal_id=principal_of(context),
        )
        return record

    manifest_id = sfx_artifact_id(command.scenario_id, INTAKE_KIND, command.mission_id)

    def keep_manifest(manifest: SourceIntakeManifest) -> None:
        keep(manifest_id, manifest)

    record = take_over_upload(
        intake=intake,
        authorized=authorized,
        requested=authorized,
        scenario_name=command.scenario_name,
        given_by=actor_of(context),
        documents=documents,
        keep_manifest=keep_manifest,
    )
    kept = keep(sfx_artifact_id(command.scenario_id, TAKEOVER_KIND), record)
    return record_result("sfx.takeover_take", kept)


def _read(ports: SfxPorts, command: TakeoverQuery, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    artifact_id = sfx_artifact_id(command.scenario_id, TAKEOVER_KIND)
    record = bound(ports.records, "records").current(scope, artifact_id, ScenarioTakeoverRecord)
    if record is None:
        raise SfxError("sfx.persistence.not_found", "no takeover is stored for this scenario; take it over first")
    return record_result("sfx.takeover_read", record)


TAKEOVER_OPERATIONS: Final = (
    command_operation("sfx.takeover_take", "L1", TakeOverCommand, _take),
    command_operation("sfx.takeover_read", "L0", TakeoverQuery, _read, writes=False),
)
