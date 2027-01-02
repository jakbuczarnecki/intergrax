# © Artur Czarnecki. All rights reserved.

"""An installation over real stores in a data directory, for the operator's commands."""

from __future__ import annotations

import gc
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agents.scenario_factory import contracts as c
from agents.scenario_factory.intake import (
    CustomerDataPlane,
    CustomerDataProcessingRecord,
    ObjectStorageContentEraser,
    ProcessingRef,
    SourceIntakeService,
)
from agents.scenario_factory.persistence import SfxArtifactStore
from agents.scenario_factory.tests.intake.support import MarkerScannerDouble, upload
from agents.scenario_factory.tests.persistence import support as stores
from intergrax.applications._shared.integration_wiring import bootstrap_application_integration_catalog
from intergrax.collaborative_work.content_storage import ObjectStorageArtifactContentStore
from intergrax.integrations.providers.object_storage.filesystem.bundle import create_filesystem_object_storage

from scenario_studio_application.host.composition import compose_ports
from scenario_studio_application.host.factory import build_scenario_studio_manifest
from scenario_studio_application.host.resources import OBJECT_STORAGE_DIR, build_host_resources, long_path
from scenario_studio_application.host.settings import ScenarioStudioApplicationSettings
from scenario_studio_application.operation.store_access import open_data_dir

MARKER_TEXT = b"Zofia-Testowa-7731"
_HUMAN = c.PrincipalRef(principal_id="user-1", actor_kind="HUMAN")
_MISSION = "mission-ref-1"


@dataclass
class Installation:
    data: Path
    records: SfxArtifactStore
    plane: CustomerDataPlane

    def open_customer_data(self, processing: str) -> ProcessingRef:
        """Registers a processing and takes one source holding ``MARKER_TEXT`` into it."""
        ref = ProcessingRef(stores.SCOPE, stores.WORK_ITEM, stores.SCENARIO, processing)
        self.plane.register(ref, _record(ref))
        self.plane.intake(
            ref,
            environment_class="CUSTOMER_SANDBOX",
            requested=_requested(),
            uploads=[upload(b"customer,amount\n" + MARKER_TEXT + processing.encode() + b",10\n")],
            principal=_HUMAN,
        )
        return ref

    def delete_customer_data(self, ref: ProcessingRef) -> None:
        self.plane.delete(ref, principal=_HUMAN)


def _requested() -> Any:
    from agents.scenario_factory.intake import IntakeScope

    return IntakeScope(stores.SCOPE.tenant_id, stores.SCOPE.workspace_id, _MISSION)


def _record(ref: ProcessingRef) -> CustomerDataProcessingRecord:
    return CustomerDataProcessingRecord.sealed(
        tenant_id=ref.scope.tenant_id,
        workspace_id=ref.scope.workspace_id,
        work_item_id=ref.work_item_id,
        scenario_id=ref.scenario_id,
        artifact_id=ref.artifact_id(),
        version=1,
        created_at=stores.at(1),
        created_by=_HUMAN,
        processing_id=ref.processing_id,
        mission_id=_MISSION,
        data_origin="SYNTHETIC",
        legal_basis="contract DPA-1",
        purpose="invoice reconciliation",
        environment_classes=("CUSTOMER_SANDBOX",),
        source_origins=("REF-1 synthetic generator",),
        retention_until=stores.at(100),
        sub_processors=(),
    )


@contextmanager
def installation(data: Path) -> Iterator[Installation]:
    """A running host over ``data``: it holds the directory until the block ends."""
    bootstrap_application_integration_catalog()
    release = open_data_dir(str(data))
    environment = build_scenario_studio_manifest().environment
    assert environment is not None
    host = build_host_resources(ScenarioStudioApplicationSettings(data_dir=str(data)), environment)
    try:
        ports = compose_ports(host.resources, workspace_root=None, job_worker_principal_id=None)
        records = ports.records
        assert records is not None
        storage = create_filesystem_object_storage(root_dir=str(long_path(data) / OBJECT_STORAGE_DIR), prefix="")
        plane = CustomerDataPlane(
            records=records,
            intake=SourceIntakeService(
                content_store=ObjectStorageArtifactContentStore(storage), scanner=MarkerScannerDouble()
            ),
            eraser=ObjectStorageContentEraser(storage),
            clock=lambda: stores.at(1),
        )
        yield Installation(long_path(data), records, plane)
    finally:
        host.close()
        release()
        # A platform store leaves its connection to the collector; a real host's ends with its process.
        gc.collect()


def holds_marker(data: Path) -> int:
    """How many files below ``data`` hold the customer's marker."""
    return sum(MARKER_TEXT in path.read_bytes() for path in long_path(data).rglob("*") if path.is_file())
