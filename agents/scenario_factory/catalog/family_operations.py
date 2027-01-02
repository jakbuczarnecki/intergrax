# © Artur Czarnecki. All rights reserved.

"""The doors of a catalog family (SFP-S13-01, SFP-S12-03): start a scenario from it, measure, read.

Only assets that the family catalog may offer to the named customer are taken, and the reuse is counted
against the approval of the new scenario's own blueprint. Registering an asset and granting a reuse
right have no door here.
"""

from __future__ import annotations

import base64
import binascii
from typing import Annotated, Final

from pydantic import StringConstraints

from ..canonical import CanonicalizationError
from ..contracts import ArtifactVersionRef, ScenarioApprovalRef, SemVer
from ..contracts.base import ArrayOf, Identifier
from ..services import commands as c
from ..services.errors import SfxError
from ..services.layer import SfxResult
from ..services.policy import SfxRequestContext
from ..services.ports import SfxPorts, bound
from ..services.support import actor_of, command_operation, record_result, scope_of
from .family_assets import FamilyAssetCatalog
from .family_records import AssetKind
from .instantiation import FamilyInstantiationService, FamilyOrder
from .instantiation_counting import AssetUse
from .service import ScenarioCatalog

#: Base64 of the one MiB an asset may have.
MAX_ASSET_BASE64: Final = 1_400_000


class FamilyInstantiateCommand(c.ScenarioCommand):
    family_id: Identifier
    customer_ref: Identifier
    #: The listed package of a scenario of the family that the new scenario is cloned from.
    package_id: Identifier
    package_version: SemVer
    work_item_id: Identifier


class FamilyUse(c.SfxContractModel):
    asset_kind: AssetKind
    asset_id: Identifier
    content_base64: Annotated[str, StringConstraints(max_length=MAX_ASSET_BASE64)]
    reason: Annotated[str, StringConstraints(max_length=2000)] | None = None


class FamilyReuseMeasureCommand(c.ScenarioCommand):
    blueprint_ref: ArtifactVersionRef
    approval: ScenarioApprovalRef
    uses: ArrayOf[FamilyUse]


class FamilyReuseQuery(c.ScenarioCommand):
    pass


def _use(item: FamilyUse) -> AssetUse:
    try:
        content = base64.b64decode(item.content_base64, validate=True)
    except binascii.Error as error:
        raise SfxError("sfx.validation.failed", f"asset {item.asset_id}: send the content as base64") from error
    return AssetUse(item.asset_kind, item.asset_id, content, item.reason)


def _service(ports: SfxPorts) -> FamilyInstantiationService:
    records = bound(ports.records, "records")
    return FamilyInstantiationService(
        records=records,
        catalog=ScenarioCatalog(records),
        assets=FamilyAssetCatalog(records),
        approvals=bound(ports.approvals, "approvals"),
    )


def _instantiate(ports: SfxPorts, command: FamilyInstantiateCommand, context: SfxRequestContext) -> SfxResult:
    order = FamilyOrder(
        family_id=command.family_id,
        customer_ref=command.customer_ref,
        package_id=command.package_id,
        package_version=command.package_version,
        scenario_id=command.scenario_id,
        work_item_id=command.work_item_id,
        door=context.door,
    )
    scope = scope_of(context, command.workspace_id)
    record = _service(ports).instantiate(scope, order, actor=actor_of(context), at=ports.clock())
    return record_result("sfx.family_instantiate", record)


def _measure(ports: SfxPorts, command: FamilyReuseMeasureCommand, context: SfxRequestContext) -> SfxResult:
    try:
        command.approval.verify_digest()
    except CanonicalizationError as error:
        raise SfxError(error.code, "the approval was altered; send the one the approval returned") from error
    record = _service(ports).measure(
        scope_of(context, command.workspace_id),
        scenario_id=command.scenario_id,
        blueprint_ref=command.blueprint_ref,
        approval=command.approval,
        uses=[_use(item) for item in command.uses],
        measured_by=actor_of(context),
        at=ports.clock(),
    )
    return record_result("sfx.family_reuse_measure", record)


def _read(ports: SfxPorts, command: FamilyReuseQuery, context: SfxRequestContext) -> SfxResult:
    record = _service(ports).read(scope_of(context, command.workspace_id), command.scenario_id)
    return record_result("sfx.family_reuse_read", record)


FAMILY_OPERATIONS: Final = (
    command_operation("sfx.family_instantiate", "L1", FamilyInstantiateCommand, _instantiate),
    command_operation("sfx.family_reuse_measure", "L1", FamilyReuseMeasureCommand, _measure),
    command_operation("sfx.family_reuse_read", "L0", FamilyReuseQuery, _read, writes=False),
)
