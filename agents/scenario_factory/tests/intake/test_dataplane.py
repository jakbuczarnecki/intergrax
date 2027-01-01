# © Artur Czarnecki. All rights reserved.

"""SFP-S7-02: no intake without a valid processing record; no readable copy after deletion or expiry."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from intergrax.collaborative_work.content_storage import (
    ObjectStorageArtifactContentStore,
    StoreArtifactContentRequest,
)

from agents.scenario_factory import contracts as c
from agents.scenario_factory.intake import (
    CustomerDataPlane,
    CustomerDataProcessingRecord,
    ExportSource,
    IntakeRefusalCode,
    IntakeRefused,
    IntakeScope,
    ObjectStorageContentEraser,
    ProcessingRef,
    SourceIntakeService,
)
from agents.scenario_factory.intake.environment import DecisionReference
from agents.scenario_factory.intake.stores import DATA_STORES
from agents.scenario_factory.persistence import SfxScope, SfxScopeViolation
from agents.scenario_factory.tests.persistence import support as stores

from .support import MarkerScannerDouble, upload

pytestmark = pytest.mark.unit

_MARKER = "Zofia-Testowa-7731"
_BODY = f"customer,amount\n{_MARKER},10\n".encode()
_HUMAN = c.PrincipalRef(principal_id="user-1", actor_kind="HUMAN")
_REF = ProcessingRef(stores.SCOPE, stores.WORK_ITEM, stores.SCENARIO, "processing:1")
_MISSION = "mission-ref-1"
_REQUESTED = IntakeScope(stores.SCOPE.tenant_id, stores.SCOPE.workspace_id, _MISSION)
_EXPIRY = 100


class _World:
    def __init__(self, root: Path, kind: str = "in_memory") -> None:
        self.backend = stores.Platform(kind, root).open()
        stores.open_scenario(self.backend.records)
        self.minute = 1
        self.plane = self.with_eraser(ObjectStorageContentEraser(self.backend.content))

    def with_eraser(self, eraser: Any) -> CustomerDataPlane:
        return CustomerDataPlane(
            records=self.backend.records,
            intake=SourceIntakeService(
                content_store=ObjectStorageArtifactContentStore(self.backend.content), scanner=MarkerScannerDouble()
            ),
            eraser=eraser,
            clock=self.now,
        )

    def now(self) -> datetime:
        return stores.at(self.minute)

    def copies(self) -> int:
        return sum(_MARKER.encode() in item.body for item in self.backend.content.objects.values())

    def take_in(self, **options: Any) -> None:
        arguments: dict[str, Any] = {
            "environment_class": "CUSTOMER_SANDBOX",
            "requested": _REQUESTED,
            "uploads": [_upload()],
            "principal": _HUMAN,
        }
        arguments.update(options)
        self.plane.intake(arguments.pop("ref", _REF), **arguments)


@pytest.fixture(params=["in_memory", "sqlite"])
def world(request: pytest.FixtureRequest, tmp_path: Path) -> _World:
    return _World(tmp_path, request.param)


def _upload(**overrides: object) -> Any:
    return upload(_BODY, **overrides)


def _record(ref: ProcessingRef = _REF, **overrides: Any) -> CustomerDataProcessingRecord:
    fields: dict[str, Any] = {
        "tenant_id": ref.scope.tenant_id,
        "workspace_id": ref.scope.workspace_id,
        "work_item_id": ref.work_item_id,
        "scenario_id": ref.scenario_id,
        "artifact_id": ref.artifact_id(),
        "version": 1,
        "created_at": stores.at(1),
        "created_by": _HUMAN,
        "processing_id": ref.processing_id,
        "mission_id": _MISSION,
        "data_origin": "SYNTHETIC",
        "legal_basis": "contract DPA-1",
        "purpose": "invoice reconciliation",
        "environment_classes": ("CUSTOMER_SANDBOX",),
        "source_origins": ("REF-1 synthetic generator",),
        "retention_until": stores.at(_EXPIRY),
        "sub_processors": (),
    }
    fields.update(overrides)
    return CustomerDataProcessingRecord.sealed(**fields)


def _refused(world: _World, code: IntakeRefusalCode, **options: Any) -> None:
    with pytest.raises(IntakeRefused) as refused:
        world.take_in(**options)
    assert refused.value.code == code
    assert world.copies() == 0


def test_intake_without_a_record_is_refused(world: _World) -> None:
    _refused(world, IntakeRefusalCode.PROCESSING_MISSING)


@pytest.mark.parametrize(
    ("options", "code"),
    [
        ({"environment_class": "SHADOW"}, IntakeRefusalCode.PROCESSING_SCOPE),
        ({"uploads": [_upload(origin="another system")]}, IntakeRefusalCode.PROCESSING_SCOPE),
        ({"uploads": [_upload(allowed_use_scope="FIXTURE_ONLY")]}, IntakeRefusalCode.PROCESSING_SCOPE),
        (
            {"requested": IntakeScope(stores.SCOPE.tenant_id, stores.SCOPE.workspace_id, "mission-2")},
            IntakeRefusalCode.PROCESSING_SCOPE,
        ),
        (
            {"requested": IntakeScope("tenant-b", stores.SCOPE.workspace_id, _MISSION)},
            IntakeRefusalCode.TENANT_MISMATCH,
        ),
    ],
    ids=["class", "origin", "fixture", "mission", "tenant"],
)
def test_intake_outside_the_record_is_refused(world: _World, options: dict[str, Any], code: IntakeRefusalCode) -> None:
    world.plane.register(_REF, _record())

    _refused(world, code, **options)


def test_the_record_of_another_tenant_or_work_item_permits_nothing(world: _World) -> None:
    world.plane.register(_REF, _record())

    for scope in (stores.OTHER_TENANT, stores.OTHER_WORKSPACE):
        _refused(world, IntakeRefusalCode.PROCESSING_MISSING, ref=_moved(scope=scope))
    _refused(world, IntakeRefusalCode.PROCESSING_SCOPE, ref=_moved(work_item_id="work-item-2"))


def _moved(scope: SfxScope = stores.SCOPE, work_item_id: str = stores.WORK_ITEM) -> ProcessingRef:
    return ProcessingRef(scope, work_item_id, stores.SCENARIO, _REF.processing_id)


def test_an_expired_record_takes_nothing_in(world: _World) -> None:
    world.plane.register(_REF, _record())
    world.minute = _EXPIRY

    _refused(world, IntakeRefusalCode.PROCESSING_EXPIRED)


def test_customer_data_is_refused_even_with_every_decision(world: _World) -> None:
    with pytest.raises(ValueError, match="OD-P-01, OD-P-02, OD-P-03"):
        _record(data_origin="CUSTOMER")
    decisions = tuple(
        DecisionReference(decision_id=item, reference=f"decisions/{item}", signed_by="operator-1")
        for item in ("OD-P-01", "OD-P-02", "OD-P-03")
    )
    world.plane.register(_REF, _record(data_origin="CUSTOMER", decisions=decisions))

    _refused(world, IntakeRefusalCode.CUSTOMER_INTAKE_UNAVAILABLE)


def test_only_a_person_registers_and_no_other_door_writes_the_record(world: _World) -> None:
    agent = c.PrincipalRef(principal_id="agent-1", actor_kind="AGENT")
    with pytest.raises(IntakeRefused):
        world.plane.register(_REF, _record(created_by=agent))
    with pytest.raises(IntakeRefused):
        world.plane.register(_REF, _record(ref=_moved(work_item_id="work-item-2")))
    with pytest.raises(SfxScopeViolation):
        world.backend.records.append(stores.SCOPE, _record())
    _refused(world, IntakeRefusalCode.PROCESSING_MISSING)


def _proven(world: _World, caplog: pytest.LogCaptureFixture) -> None:
    proof = world.plane.verify_deletion(_REF)
    text = proof.model_dump_json()

    assert world.copies() == 0
    assert _MARKER not in text and _MARKER not in caplog.text
    assert proof.outcome == "OWNED_STORES_ERASED"
    assert len(proof.content_digests) == 1
    status = {entry.store_id: entry.status for entry in proof.stores}
    assert set(status) == {store.store_id for store in DATA_STORES}
    assert status["sfx.source_content"] == "ERASED_VERIFIED"
    for unowned in ("platform.logs", "platform.backups", "platform.event_store", "external.sub_processors"):
        assert status[unowned] == "NOT_PROVEN"
    assert all(entry.owner for entry in proof.stores)
    assert any("E-6" in item for item in proof.missing_platform)


def test_deletion_on_request_leaves_no_readable_copy(world: _World, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    world.plane.register(_REF, _record())
    world.take_in()
    assert world.copies() == 1

    world.minute = 2
    proof = world.plane.delete(_REF, principal=_HUMAN)

    assert proof.trigger == "REQUEST"
    _proven(world, caplog)
    _refused(world, IntakeRefusalCode.PROCESSING_CLOSED)
    with pytest.raises(IntakeRefused) as closed:
        world.plane.register(_REF, _record(version=2, created_at=stores.at(3)))
    assert closed.value.code == IntakeRefusalCode.PROCESSING_CLOSED


def test_the_retention_job_deletes_at_expiry_and_not_before(world: _World, caplog: pytest.LogCaptureFixture) -> None:
    world.plane.register(_REF, _record())
    world.take_in()
    job = (stores.SCOPE, stores.WORK_ITEM)

    assert world.plane.purge_expired(*job, principal=_HUMAN) == ()
    assert world.copies() == 1

    world.minute = _EXPIRY
    (proof,) = world.plane.purge_expired(*job, principal=_HUMAN)

    assert proof.trigger == "EXPIRY"
    _proven(world, caplog)
    assert world.plane.purge_expired(*job, principal=_HUMAN) == ()


def test_an_export_import_is_held_and_deleted(world: _World) -> None:
    world.plane.register(_REF, _record())
    source = ExportSource(label="orders", format="CSV", upload=_upload(source_kind="TEXT"))

    result = world.plane.import_exports(
        _REF, environment_class="CUSTOMER_SANDBOX", requested=_REQUESTED, sources=[source], principal=_HUMAN
    )
    assert result.data.tables and world.copies() == 1
    masker = world.plane.masker(_REF, result)
    assert masker.mask(_MARKER, "MODEL_CALL") == "[MASKED]"
    assert {item.field_class for item in result.classification.fields} == {"UNCLASSIFIED"}

    world.minute = 2
    world.plane.delete(_REF, principal=_HUMAN)

    assert world.copies() == 0
    with pytest.raises(IntakeRefused) as closed:
        world.plane.masker(_REF, result)
    assert closed.value.code == IntakeRefusalCode.PROCESSING_CLOSED


class _DeafEraser(ObjectStorageContentEraser):
    """Test double: reports success and removes nothing."""

    def erase(self, *, tenant_id: str, workspace_id: str, content_digest: str) -> None:
        return None


def test_a_proof_does_not_verify_while_content_is_readable(world: _World) -> None:
    world.plane.register(_REF, _record())
    world.take_in()
    with pytest.raises(IntakeRefused) as absent:
        world.plane.verify_deletion(_REF)

    world.minute = 2
    proof = world.with_eraser(_DeafEraser(world.backend.content)).delete(_REF, principal=_HUMAN)
    with pytest.raises(IntakeRefused) as failed:
        world.plane.verify_deletion(_REF)

    assert proof.outcome == "NOT_ERASED"
    assert (absent.value.code, failed.value.code) == (IntakeRefusalCode.DELETION_UNPROVEN,) * 2

    world.minute = 3
    world.plane.delete(_REF, principal=_HUMAN)
    world.plane.verify_deletion(_REF)
    ObjectStorageArtifactContentStore(world.backend.content).put(_stored())
    with pytest.raises(IntakeRefused):
        world.plane.verify_deletion(_REF)


def _stored() -> StoreArtifactContentRequest:
    return StoreArtifactContentRequest(
        tenant_id=stores.SCOPE.tenant_id,
        workspace_id=stores.SCOPE.workspace_id,
        body=_BODY,
        media_type="text/plain",
    )
