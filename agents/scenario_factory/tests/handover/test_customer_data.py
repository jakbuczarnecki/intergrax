# © Artur Czarnecki. All rights reserved.

"""SFP-S16-04: a result of a processing stays in its scope; deleting the source is reflected at the receiver."""

from __future__ import annotations

from typing import Any

import pytest
from intergrax.collaborative_work.content_storage import ObjectStorageArtifactContentStore

from agents.scenario_factory.handover import HandoverRefused, ResultPublisher, ResultReceiver
from agents.scenario_factory.intake.dataplane import CustomerDataPlane
from agents.scenario_factory.intake.erasure import ObjectStorageContentEraser
from agents.scenario_factory.intake.processing_contracts import CustomerDataProcessingRecord
from agents.scenario_factory.intake.processing_ref import ProcessingRef
from agents.scenario_factory.intake.service import SourceIntakeService
from agents.scenario_factory.tests.handover.support import Handover, linked
from agents.scenario_factory.tests.intake.support import MarkerScannerDouble
from agents.scenario_factory.tests.register.support import AUTHOR, SCOPE, World

pytestmark = pytest.mark.unit

_REF = ProcessingRef(SCOPE, "wi-1", "scn-a", "processing-1")
_BODY = b"synthetic invoice of a processing"


def _with_plane(world: World) -> tuple[Handover, CustomerDataPlane]:
    handover = linked(world, "scn-a", "scn-b", "scn-c")
    plane = CustomerDataPlane(
        records=world.records,
        intake=SourceIntakeService(
            content_store=ObjectStorageArtifactContentStore(world.content), scanner=MarkerScannerDouble()
        ),
        eraser=ObjectStorageContentEraser(world.content),
        clock=handover.clock,
    )
    handover.publisher = ResultPublisher(
        records=world.records, content=handover.content, clock=handover.clock, plane=plane
    )
    handover.receiver = ResultReceiver(
        records=world.records, content=handover.content, clock=handover.clock, plane=plane
    )
    plane.register(
        _REF,
        CustomerDataProcessingRecord.sealed(
            tenant_id=SCOPE.tenant_id,
            workspace_id=SCOPE.workspace_id,
            work_item_id=_REF.work_item_id,
            scenario_id=_REF.scenario_id,
            artifact_id=_REF.artifact_id(),
            version=1,
            created_at=handover.now,
            created_by=AUTHOR,
            processing_id=_REF.processing_id,
            mission_id="mission-1",
            data_origin="SYNTHETIC",
            legal_basis="contract DPA-1",
            purpose="invoice reconciliation",
            environment_classes=("CUSTOMER_SANDBOX",),
            source_origins=("synthetic generator",),
            retention_until=handover.now.replace(year=2028),
            sub_processors=(),
        ),
    )
    return handover, plane


def _copies(world: World) -> int:
    return sum(_BODY in item.body for item in world.content.objects.values())


def test_deleting_the_source_is_reflected_in_the_receiver_and_what_was_made_from_it(world: World) -> None:
    handover, plane = _with_plane(world)
    handover.publish(body=_BODY, processing=_REF)
    assert _copies(world) == 1
    handover.take()
    handover.publish("scn-b", body=b"derived", run_id="run-1", processing=_REF)
    handover.take("scn-c", "scn-b")

    plane.delete(_REF, principal=AUTHOR)

    assert _copies(world) == 0
    for arguments in ({}, {"receiver": "scn-c", "source": "scn-b", "step": "next"}):
        with pytest.raises(HandoverRefused) as refused:
            handover.take(**arguments)  # type: ignore[arg-type]
        assert refused.value.code == "sfx.handover.source_deleted"
    with pytest.raises(HandoverRefused):
        handover.receiver.require_step(SCOPE, "scn-c", run_id="run-1")


def test_a_result_made_from_a_processing_stays_in_that_processing(world: World) -> None:
    handover, _ = _with_plane(world)
    handover.publish(body=_BODY, processing=_REF)
    handover.take()

    with pytest.raises(HandoverRefused) as refused:
        handover.publish("scn-b", run_id="run-1")

    assert refused.value.code == "sfx.handover.processing"


def test_customer_origin_without_a_processing_is_refused(world: World) -> None:
    handover = linked(world)
    options: dict[str, Any] = {"data_origin": "CUSTOMER", "simulated": False}

    with pytest.raises(ValueError, match="name it"):
        handover.publish(**options)
