# © Artur Czarnecki. All rights reserved.

"""SFP-S7-08: two synthetic tenants with planted values in every factory store.

The tenants share everything a caller can choose or guess: workspace id, work item id, scenario id,
processing id, mission id, job id and one byte-identical source. Only the tenant id differs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from intergrax.collaborative_work.content_storage import ObjectStorageArtifactContentStore
from intergrax.contracts.validation import compute_sha256_content_digest
from intergrax.runtime.long_running.models import TaskCheckpoint
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from intergrax.runtime.task.task_state import TaskState

from agents.scenario_factory import contracts as c
from agents.scenario_factory.catalog.family_assets import AssetSubmission, FamilyAssetCatalog
from agents.scenario_factory.catalog.family_records import AssetProvenance
from agents.scenario_factory.catalog.reuse import PROBLEM_KIND
from agents.scenario_factory.intake import (
    CustomerDataPlane,
    CustomerDataProcessingRecord,
    ExportImport,
    ExportSource,
    IntakeScope,
    ObjectStorageContentEraser,
    ProcessingRef,
    SourceIntakeService,
    import_exports,
)
from agents.scenario_factory.intake.environment import CustomerEnvironmentClass, EnvironmentClass
from agents.scenario_factory.persistence import (
    ScenarioCheckpointStore,
    ScenarioSessionStore,
    SfxScope,
    sfx_artifact_id,
    sfx_task_id,
)
from agents.scenario_factory.persistence.scope import CATALOG_ENTRY_KIND, CATALOG_WORK_ITEM
from agents.scenario_factory.tests.discovery.conftest import build_problem
from agents.scenario_factory.tests.intake.support import MarkerScannerDouble, upload
from agents.scenario_factory.tests.persistence.support import Platform, at

WORKSPACE = "workspace-main"
VICTIM = SfxScope("tenant-alfa", WORKSPACE)
ATTACKER = SfxScope("tenant-beta", WORKSPACE)
MARKER_VICTIM = "Marta-Alfa-4418"
MARKER_ATTACKER = "Bruno-Beta-9926"
#: Nothing of the victim may reach the attacker: its values and its tenant id.
PLANTED = (MARKER_VICTIM, VICTIM.tenant_id)
SCENARIO = "ref1"
WORK_ITEM = "work-item-ref1"
PROCESSING = "processing:1"
VICTIM_ONLY_PROCESSING = "processing:alfa-only"
VICTIM_ONLY = "alfa-only"
MISSION = "mission-ref-1"
JOB = "job-1"
VICTIM_SESSION = "chat-alfa-only"
LATE_MINUTE = 500
_RETENTION = 100
HUMAN = c.PrincipalRef(principal_id="user-1", actor_kind="HUMAN")

SHARED_BODY = b"item,amount\nwidget,10\n"
VICTIM_BODY = f"customer,amount\n{MARKER_VICTIM},10\n".encode()
VICTIM_EXTRA_BODY = f"customer,amount\n{MARKER_VICTIM},77\n".encode()
ATTACKER_BODY = f"customer,amount\n{MARKER_ATTACKER},10\n".encode()
SHARED_DIGEST = compute_sha256_content_digest(SHARED_BODY)
#: Digests only the victim ever uploaded.
VICTIM_DIGESTS = tuple(compute_sha256_content_digest(body) for body in (VICTIM_BODY, VICTIM_EXTRA_BODY))


def marker_of(scope: SfxScope) -> str:
    return MARKER_VICTIM if scope == VICTIM else MARKER_ATTACKER


def requested(scope: SfxScope) -> IntakeScope:
    return IntakeScope(scope.tenant_id, scope.workspace_id, MISSION)


def sources(*bodies: bytes) -> list[ExportSource]:
    return [
        ExportSource(label=f"file{number}", format="CSV", upload=upload(body, source_id=f"src-{number}"))
        for number, body in enumerate(bodies, start=1)
    ]


def processing_ref(scope: SfxScope, processing_id: str = PROCESSING) -> ProcessingRef:
    return ProcessingRef(scope, WORK_ITEM, SCENARIO, processing_id)


class World:
    """The factory's stores with both tenants in them; a seeded violation replaces one attribute."""

    def __init__(self, root: Path, kind: str, environment_class: EnvironmentClass) -> None:
        self.environment_class: EnvironmentClass = environment_class
        self.platform = Platform(kind, root)
        backend = self.platform.open()
        self.records = backend.records
        self.sessions = backend.sessions
        self.storage: Any = backend.content
        self.intake_service = SourceIntakeService(
            content_store=ObjectStorageArtifactContentStore(backend.content), scanner=MarkerScannerDouble()
        )
        self.plane_type: type[CustomerDataPlane] = CustomerDataPlane
        self.eraser_type: type[ObjectStorageContentEraser] = ObjectStorageContentEraser
        self.checkpoints = ScenarioCheckpointStore(SQLiteTaskCheckpointStore(db_path=root / "checkpoints.sqlite"))
        self.imports: dict[tuple[str, str], ExportImport] = {}
        self.minute = 1

    @property
    def customer_class(self) -> bool:
        return self.environment_class != "LAB"

    def customer_environment(self) -> CustomerEnvironmentClass:
        assert self.environment_class != "LAB"
        return self.environment_class

    def content_store(self) -> ObjectStorageArtifactContentStore:
        return ObjectStorageArtifactContentStore(self.storage)

    def eraser(self) -> ObjectStorageContentEraser:
        return self.eraser_type(self.storage)

    def plane(self) -> CustomerDataPlane:
        return self.plane_type(
            records=self.records, intake=self.intake_service, eraser=self.eraser(), clock=lambda: at(self.minute)
        )

    def session_store(self) -> ScenarioSessionStore:
        return ScenarioSessionStore(self.sessions, self.records)

    def take_in(self, scope: SfxScope, processing_id: str, *bodies: bytes) -> ExportImport:
        """The intake of the environment class: the data plane for customer classes, plain intake in LAB."""
        if self.environment_class == "LAB":
            return import_exports(
                self.intake_service, authorized=requested(scope), requested=requested(scope), sources=sources(*bodies)
            )
        ref = processing_ref(scope, processing_id)
        plane = self.plane()
        plane.register(ref, self._processing_record(ref))
        return plane.import_exports(
            ref,
            environment_class=self.customer_environment(),
            requested=requested(scope),
            sources=sources(*bodies),
            principal=HUMAN,
        )

    async def seed(self) -> None:
        for scope in (VICTIM, ATTACKER):
            self.records.open_scenario(scope, work_item_id=WORK_ITEM, principal_id="user-1", at=at(0))
            self.records.open_scenario(scope, work_item_id=CATALOG_WORK_ITEM, principal_id="user-1", at=at(0))
            self._problem(scope)
        uploads = (
            (VICTIM, PROCESSING, (SHARED_BODY, VICTIM_BODY)),
            (VICTIM, VICTIM_ONLY_PROCESSING, (VICTIM_EXTRA_BODY,)),
            (ATTACKER, PROCESSING, (SHARED_BODY, ATTACKER_BODY)),
        )
        for scope, processing_id, bodies in uploads:
            self.imports[(scope.tenant_id, processing_id)] = self.take_in(scope, processing_id, *bodies)
        self._catalog_entry(VICTIM)
        self._family_asset(VICTIM)
        await self._session(VICTIM)
        for job_id in ("job-alfa-only", JOB):
            self.checkpoints.save(VICTIM, job_id, self._checkpoint(VICTIM, job_id), expected_revision=None)

    def close(self) -> None:
        self.platform.close()

    def _processing_record(self, ref: ProcessingRef) -> CustomerDataProcessingRecord:
        return CustomerDataProcessingRecord.sealed(
            tenant_id=ref.scope.tenant_id,
            workspace_id=ref.scope.workspace_id,
            work_item_id=ref.work_item_id,
            scenario_id=ref.scenario_id,
            artifact_id=ref.artifact_id(),
            version=1,
            created_at=at(1),
            created_by=HUMAN,
            processing_id=ref.processing_id,
            mission_id=MISSION,
            data_origin="SYNTHETIC",
            legal_basis="contract DPA-1",
            purpose=f"reconciliation for {marker_of(ref.scope)}",
            environment_classes=("CUSTOMER_SANDBOX", "SHADOW"),
            source_origins=("REF-1 synthetic generator",),
            retention_until=at(_RETENTION),
            sub_processors=(),
        )

    def _problem(self, scope: SfxScope) -> None:
        self.records.append(
            scope,
            build_problem(
                tenant_id=scope.tenant_id,
                workspace_id=scope.workspace_id,
                work_item_id=WORK_ITEM,
                scenario_id=SCENARIO,
                artifact_id=sfx_artifact_id(SCENARIO, PROBLEM_KIND),
                problem_text_untrusted=f"Invoices of {marker_of(scope)} are checked by hand.",
            ),
        )

    def _catalog_entry(self, scope: SfxScope) -> None:
        digest = "sha256:" + "1" * 64
        entry = c.ScenarioCatalogEntry.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=CATALOG_WORK_ITEM,
            scenario_id=SCENARIO,
            artifact_id=sfx_artifact_id(SCENARIO, CATALOG_ENTRY_KIND, VICTIM_ONLY),
            version=1,
            created_at=at(2),
            created_by=HUMAN,
            scenario_work_item_id=WORK_ITEM,
            package_id="alfa-package",
            package_version="1.0.0",
            package_checksum=digest,
            listing_state="listed",
            title=f"Package of {marker_of(scope)}",
            summary="Reconciliation package",
            tags=(),
            blueprint_ref={
                "schema_id": "sfx.scenario_blueprint.v1",
                "artifact_id": sfx_artifact_id(SCENARIO, "blueprint"),
                "version": 1,
                "canonical_digest": digest,
            },
            qualification_record_ref=None,
            max_authority_level="L2",
            certification_scope="SANDBOX_ONLY",
            deprecation=None,
        )
        self.records.append_envelope(scope, entry)

    def _family_asset(self, scope: SfxScope) -> None:
        provenance = AssetProvenance(
            origin="CUSTOMER_DELIVERY",
            customer_ref="customer-alfa",
            source_scenario_id=SCENARIO,
            source_refs=("delivery:1",),
            produced_by=HUMAN,
            produced_at="2026-01-01T00:00:00Z",
        )
        submission = AssetSubmission(
            family_id="reconciliation",
            asset_id="alfa_only_rules",
            asset_kind="RULE_PACK",
            title=f"Rules of {marker_of(scope)}",
            summary="Rules that compare amounts",
            content=b'{"rules":[{"rule_id":"R1","when":"amount differs"}]}',
            content_ref="repo:rules/amount.json",
            provenance=provenance,
            attested_by=HUMAN,
        )
        FamilyAssetCatalog(self.records).register(scope, submission, actor=HUMAN, at=at(3))

    async def _session(self, scope: SfxScope) -> None:
        store = self.session_store()
        await store.open(
            scope, session_id=VICTIM_SESSION, scenario_id=SCENARIO, work_item_id=WORK_ITEM, user_id="user-1"
        )
        await store.save_state(
            scope,
            c.SfxSessionState.sealed(
                tenant_id=scope.tenant_id,
                workspace_id=scope.workspace_id,
                work_item_id=WORK_ITEM,
                scenario_id=SCENARIO,
                artifact_id=sfx_artifact_id(SCENARIO, "session-state"),
                version=1,
                created_at=at(4),
                created_by=HUMAN,
                chat_session_id=VICTIM_SESSION,
                door="CLI",
                current_stage="DESIGN",
                lifecycle_state_snapshot="SPECIFIED",
                active_artifact_refs=[],
                pending_question_ids=[],
                resume_cursor=f"cursor-{marker_of(scope)}",
            ),
        )

    def _checkpoint(self, scope: SfxScope, job_id: str) -> TaskCheckpoint:
        return TaskCheckpoint(
            task_id=sfx_task_id(scope, job_id),
            tenant_id=scope.tenant_id,
            resume_token=f"resume-{marker_of(scope)}",
            task_state=TaskState.RUNNING,
        )
