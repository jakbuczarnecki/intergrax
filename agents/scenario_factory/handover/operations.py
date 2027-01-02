# © Artur Czarnecki. All rights reserved.

"""The doors of results handed between scenarios (SFP-S16-04): publish, withdraw, read.

Delivering a result to a receiver, taking it into a step and recording an effect belong to a run of
the platform; no door offers them. The content of a result is stored, never answered.
"""

from __future__ import annotations

import base64
import binascii
from typing import Annotated, Final, Literal

from ..contracts import SfxContractModel
from ..contracts.base import ArrayOf, ArtifactVersionRef, Identifier, bounded
from ..persistence import SfxArtifactStore
from ..proof_level import ProofLevel
from ..services import commands as c
from ..services.errors import SfxError
from ..services.layer import SfxResult
from ..services.policy import SfxRequestContext
from ..services.ports import SfxPorts, bound
from ..services.reads import DEFAULT_PAGE, PageLimit, page_of
from ..services.support import actor_of, command_operation, record_result, scope_of, view_result
from .contracts import ResultReceipt, ScenarioResult
from .store import all_receipts, read_result


class PublishResultCommand(c.ScenarioCommand):
    """``scenario_id`` is the source of the result."""

    output_id: Identifier
    result_key: Identifier
    content_base64: str
    media_type: Annotated[str, bounded(200)]
    data_origin: Literal["SYNTHETIC", "CUSTOMER"]
    simulated: bool
    run_id: Identifier | None = None
    evidence: ArrayOf[ArtifactVersionRef] = ()
    proof_level: ProofLevel | None = None
    replaces_version: int | None = None


class ResultQuery(c.ScenarioCommand):
    output_id: Identifier
    result_key: Identifier


class WithdrawResultCommand(ResultQuery):
    reason: c.Reason


class ReceiptsQuery(c.ScenarioCommand):
    """Receipts in which the scenario is the source or the receiver."""

    after_artifact_id: Identifier | None = None
    limit: PageLimit = DEFAULT_PAGE


class StepReached(SfxContractModel):
    run_id: Identifier
    step_id: Identifier


class ReachedScenario(SfxContractModel):
    scenario_id: Identifier
    steps: ArrayOf[StepReached]
    #: Finished effects are shown, never undone here.
    recorded_effects: ArrayOf[str]


class WithdrawalView(SfxContractModel):
    scenario_id: Identifier
    output_id: Identifier
    result_key: Identifier
    dependents: ArrayOf[ReachedScenario]


class ReceiptPageView(SfxContractModel):
    scenario_id: Identifier
    receipts: ArrayOf[ResultReceipt]
    next_after_artifact_id: Identifier | None


def _records(ports: SfxPorts) -> SfxArtifactStore:
    return bound(ports.records, "records")


def _publish(ports: SfxPorts, command: PublishResultCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    try:
        body = base64.b64decode(command.content_base64, validate=True)
    except (binascii.Error, ValueError) as error:
        raise SfxError("sfx.handover.content", "content_base64 is not base64; encode the result and repeat") from error
    record = bound(ports.result_publisher, "result publisher").publish(
        scope,
        command.scenario_id,
        command.output_id,
        command.result_key,
        body=body,
        media_type=command.media_type,
        data_origin=command.data_origin,
        simulated=command.simulated,
        published_by=actor_of(context),
        run_id=command.run_id,
        evidence=tuple(command.evidence),
        proof_level=command.proof_level,
        replaces_version=command.replaces_version,
    )
    return record_result("sfx.handover_publish", record)


def _withdraw(ports: SfxPorts, command: WithdrawResultCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    dependents = bound(ports.result_publisher, "result publisher").withdraw(
        scope,
        command.scenario_id,
        command.output_id,
        command.result_key,
        reason=command.reason,
        withdrawn_by=actor_of(context),
    )
    view = WithdrawalView(
        scenario_id=command.scenario_id,
        output_id=command.output_id,
        result_key=command.result_key,
        dependents=tuple(
            ReachedScenario(
                scenario_id=item.scenario_id,
                steps=tuple(StepReached(run_id=run_id, step_id=step_id) for run_id, step_id in item.steps),
                recorded_effects=item.recorded_effects,
            )
            for item in dependents
        ),
    )
    return view_result("sfx.handover_withdraw", "sfx.result_withdrawal_view.v1", view)


def _read(ports: SfxPorts, command: ResultQuery, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    record: ScenarioResult | None = read_result(
        _records(ports), scope, command.scenario_id, command.output_id, command.result_key
    )
    if record is None:
        raise SfxError("sfx.persistence.not_found", "no such result is published; publish it first")
    return record_result("sfx.handover_read_result", record)


def _receipts(ports: SfxPorts, command: ReceiptsQuery, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    after = command.after_artifact_id or ""
    mine = {
        item.artifact_id: item
        for item in all_receipts(_records(ports), scope)
        if command.scenario_id in (item.scenario_id, item.source_scenario_id)
    }
    page, last = page_of(sorted(key for key in mine if key > after), command.limit)
    view = ReceiptPageView(
        scenario_id=command.scenario_id,
        receipts=tuple(mine[key] for key in page),
        next_after_artifact_id=last,
    )
    return view_result("sfx.handover_receipts", "sfx.result_receipt_page_view.v1", view)


HANDOVER_OPERATIONS: Final = (
    command_operation("sfx.handover_publish", "L1", PublishResultCommand, _publish),
    command_operation("sfx.handover_withdraw", "L2", WithdrawResultCommand, _withdraw),
    command_operation("sfx.handover_read_result", "L0", ResultQuery, _read, writes=False),
    command_operation("sfx.handover_receipts", "L0", ReceiptsQuery, _receipts, writes=False),
)
