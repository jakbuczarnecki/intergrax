# © Artur Czarnecki. All rights reserved.

"""The doors of the regeneration comparison (SFP-S13-01, SFP-S15-03): freeze, read, judge.

The generating run is opened and closed by the host that generates, so those two steps have no door. The
author and the judge are the signed-in person; the scenario list is the one of the composing host.
"""

from __future__ import annotations

import base64
import binascii
from typing import Annotated, Final

from pydantic import StringConstraints

from ..contracts import PrincipalRef
from ..contracts.base import ArrayOf, Identifier
from ..evaluation.contracts import CriterionVerdict
from ..services import commands as c
from ..services.errors import SfxError
from ..services.layer import SfxResult
from ..services.policy import SfxRequestContext
from ..services.ports import SfxPorts, bound
from ..services.support import command_operation, human_approver, record_result, scope_of
from .records import FrozenCriterion, FrozenMeasure, Measurement
from .service import FreezeRequest, RegenerationComparisons

MAX_DATA_BASE64: Final = 2 * 1024 * 1024


class FrozenDataUpload(c.SfxContractModel):
    data_id: Identifier
    #: Synthetic data of the scenario; only its digest is kept.
    content_base64: Annotated[str, StringConstraints(max_length=MAX_DATA_BASE64)]


class FreezeExpectationsCommand(c.ScenarioCommand):
    work_item_id: Identifier
    scenario_path: Annotated[str, StringConstraints(min_length=1, max_length=1000)]
    criteria: ArrayOf[FrozenCriterion]
    data: ArrayOf[FrozenDataUpload]
    measures: ArrayOf[FrozenMeasure]
    hand_built: ArrayOf[Measurement]
    hand_built_by: ArrayOf[Identifier]
    further_hidden_paths: ArrayOf[str] = ()


class JudgeRunCommand(c.ScenarioCommand):
    run_id: Identifier
    results: ArrayOf[CriterionVerdict]


class ReadExpectationsQuery(c.ScenarioCommand):
    pass


def _service(ports: SfxPorts) -> RegenerationComparisons:
    return RegenerationComparisons(bound(ports.records, "records"))


def _person(context: SfxRequestContext, tenant_id: str) -> PrincipalRef:
    _, principal = human_approver(context, tenant_id)
    return PrincipalRef(principal_id=principal.principal_id, actor_kind="HUMAN")


def _bytes(item: FrozenDataUpload) -> bytes:
    try:
        return base64.b64decode(item.content_base64, validate=True)
    except binascii.Error as error:
        raise SfxError("sfx.command.invalid", f"data {item.data_id}: send the content as base64") from error


def _freeze(ports: SfxPorts, command: FreezeExpectationsCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    author = _person(context, scope.tenant_id)
    data = {item.data_id: _bytes(item) for item in command.data}
    if len(data) != len(command.data):
        raise SfxError("sfx.command.invalid", "data: give every data set once")
    request = FreezeRequest(
        scenario_id=command.scenario_id,
        work_item_id=command.work_item_id,
        scenario_path=command.scenario_path,
        criteria=command.criteria,
        data=data,
        measures=command.measures,
        hand_built=command.hand_built,
        hand_built_by=command.hand_built_by,
        further_hidden_paths=command.further_hidden_paths,
    )
    listed = bound(ports.scenario_list, "scenario list")
    record = _service(ports).freeze(scope, request, listed=listed, author=author, at=ports.clock())
    return record_result("sfx.regeneration_freeze", record)


def _read(ports: SfxPorts, command: ReadExpectationsQuery, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    reader = _person(context, scope.tenant_id)
    record = _service(ports).read_by(scope, command.scenario_id, reader)
    return record_result("sfx.regeneration_read", record)


def _judge(ports: SfxPorts, command: JudgeRunCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    record = _service(ports).judge_run(
        scope,
        command.scenario_id,
        run_id=command.run_id,
        results=command.results,
        judge=_person(context, scope.tenant_id),
        at=ports.clock(),
    )
    return record_result("sfx.regeneration_judge", record)


REGENERATION_OPERATIONS: Final = (
    command_operation("sfx.regeneration_freeze", "L2", FreezeExpectationsCommand, _freeze),
    command_operation("sfx.regeneration_read", "L2", ReadExpectationsQuery, _read, writes=False),
    command_operation("sfx.regeneration_judge", "L2", JudgeRunCommand, _judge),
)
