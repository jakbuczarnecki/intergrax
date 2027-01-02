# © Artur Czarnecki. All rights reserved.

"""Customer data plane (SFP-S7-02): intake only under a valid processing record, retention and deletion.

This is the only intake of the customer classes. No scheduler is wired: the retention job is
:meth:`CustomerDataPlane.purge_expired`, to be called by whoever schedules it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime
from typing import TypeVar

from intergrax.contracts.validation import compute_sha256_content_digest

from agents.scenario_factory.contracts import PrincipalRef
from agents.scenario_factory.contracts.base import SfxArtifactRecord
from agents.scenario_factory.persistence import SfxArtifactStore, SfxScope
from agents.scenario_factory.persistence.scope import (
    DATA_HOLDING_KIND,
    DELETION_PROOF_KIND,
    PROCESSING_RECORD_KIND,
)

from .classification import FieldDeclaration
from .environment import CustomerEnvironmentClass
from .erasure import ContentEraser
from .errors import IntakeRefusalCode, IntakeRefused
from .exports import ExportControls, ExportImport, ExportSource, import_exports
from .holding_content import HeldContent, holding_workspace
from .masking import Masker
from .processing_contracts import (
    CustomerDataProcessingRecord,
    DataDeletionProof,
    DataHoldingRecord,
    DeletionTrigger,
    StoreProof,
)
from .processing_ref import ProcessingRef
from .replica import Replica, make_replica
from .service import IntakeOutcome, IntakeScope, SourceIntakeService, SourceUpload
from .stores import DATA_STORES, MISSING_PLATFORM, DataStore
from .tabular import ExportLimits

_Record = TypeVar("_Record", bound=SfxArtifactRecord)
_ResultT = TypeVar("_ResultT")


class CustomerDataPlane:
    def __init__(
        self,
        *,
        records: SfxArtifactStore,
        intake: SourceIntakeService,
        eraser: ContentEraser,
        clock: Callable[[], datetime],
    ) -> None:
        self._records = records
        self._intake = intake
        self._held = HeldContent(records, intake.content_store, eraser)
        self._clock = clock

    def register(self, ref: ProcessingRef, record: CustomerDataProcessingRecord) -> None:
        """Store a processing record, or a new version of it; a person states it."""
        named = (record.work_item_id, record.scenario_id, record.processing_id, record.artifact_id)
        if named != (ref.work_item_id, ref.scenario_id, ref.processing_id, ref.artifact_id()):
            raise IntakeRefused(IntakeRefusalCode.PROCESSING_INVALID, "the record does not belong to this processing")
        if record.created_by.actor_kind != "HUMAN":
            raise IntakeRefused(IntakeRefusalCode.PROCESSING_INVALID, "a processing record is registered by a person")
        if self._current(ref, DataHoldingRecord, DATA_HOLDING_KIND, closed_only=True) is not None:
            raise IntakeRefused(
                IntakeRefusalCode.PROCESSING_CLOSED, "its data was deleted; register a new processing id"
            )
        self._records.append_envelope(ref.scope, record)

    def intake(
        self,
        ref: ProcessingRef,
        *,
        environment_class: CustomerEnvironmentClass,
        requested: IntakeScope,
        uploads: Sequence[SourceUpload],
        principal: PrincipalRef,
    ) -> IntakeOutcome:
        record = self._require_valid(ref, environment_class, requested, uploads)
        authorized = IntakeScope(ref.scope.tenant_id, ref.scope.workspace_id, record.mission_id)
        intake = self._intake.releasing_into(holding_workspace(ref))
        return self._released(
            ref,
            uploads,
            principal,
            lambda: intake.intake(authorized=authorized, requested=requested, uploads=uploads),
        )

    def import_exports(
        self,
        ref: ProcessingRef,
        *,
        environment_class: CustomerEnvironmentClass,
        requested: IntakeScope,
        sources: Sequence[ExportSource],
        principal: PrincipalRef,
        controls: ExportControls | None = None,
        limits: ExportLimits | None = None,
        declared: Sequence[FieldDeclaration] = (),
    ) -> ExportImport:
        uploads = [source.upload for source in sources]
        record = self._require_valid(ref, environment_class, requested, uploads)
        authorized = IntakeScope(ref.scope.tenant_id, ref.scope.workspace_id, record.mission_id)
        intake = self._intake.releasing_into(holding_workspace(ref))
        return self._released(
            ref,
            uploads,
            principal,
            lambda: import_exports(
                intake,
                authorized=authorized,
                requested=requested,
                sources=sources,
                controls=controls or ExportControls(),
                limits=limits or ExportLimits(),
                declared=declared,
            ),
        )

    def masker(self, ref: ProcessingRef, imported: ExportImport) -> Masker:
        """The masker of an import; only a still valid processing record lifts the masking of a field."""
        record = self.require_record(ref)
        data = imported.data
        if (data.tenant_id, data.workspace_id, data.mission_id) != (
            ref.scope.tenant_id,
            ref.scope.workspace_id,
            record.mission_id,
        ):
            raise IntakeRefused(IntakeRefusalCode.PROCESSING_SCOPE, "the data set belongs to another processing")
        return Masker.from_data(data, imported.classification, record.unmasked_fields)

    def replica(self, ref: ProcessingRef, imported: ExportImport, *, seed: int) -> Replica:
        """A synthetic replica of an import, for LAB; the processing record must still permit processing."""
        self.masker(ref, imported)  # the same conditions: a valid record and data of this processing
        return make_replica(imported.data, imported.classification, seed=seed)

    def require_record(self, ref: ProcessingRef) -> CustomerDataProcessingRecord:
        """The current record, if it still permits processing now."""
        record = self._current(ref, CustomerDataProcessingRecord, PROCESSING_RECORD_KIND)
        if record is None:
            raise IntakeRefused(
                IntakeRefusalCode.PROCESSING_MISSING, "no data processing record in this scope; register one first"
            )
        if self._current(ref, DataHoldingRecord, DATA_HOLDING_KIND, closed_only=True) is not None:
            raise IntakeRefused(IntakeRefusalCode.PROCESSING_CLOSED, "deletion was requested for this processing")
        if self._expired(record):
            raise IntakeRefused(
                IntakeRefusalCode.PROCESSING_EXPIRED,
                f"retention ended at {record.retention_until}; the data is due for deletion",
            )
        return record

    def content(self, ref: ProcessingRef, content_digest: str) -> bytes:
        """Released bytes that this processing holds, while its record still permits processing."""
        self.require_record(ref)
        holding = self._current(ref, DataHoldingRecord, DATA_HOLDING_KIND)
        held = holding is not None and content_digest in holding.content_digests
        body = self._held.read(ref, content_digest) if held else None
        if body is None:
            raise IntakeRefused(
                IntakeRefusalCode.NOT_RELEASED, "this processing holds no released content with this digest"
            )
        return body

    def hold_result(self, ref: ProcessingRef, body: bytes, *, media_type: str, principal: PrincipalRef) -> str:
        """Hold a result made from the data of this processing; deleting the processing erases it too."""
        if self.require_record(ref).data_origin == "CUSTOMER":
            raise IntakeRefused(
                IntakeRefusalCode.CUSTOMER_INTAKE_UNAVAILABLE, "customer data is not taken in; results neither"
            )
        digest = compute_sha256_content_digest(body)
        # Held first, as for an intake: a write that fails half way still leaves the digest to erase.
        self._hold(ref, "OPEN", (digest,), principal)
        self._held.write(ref, body, media_type)
        if self._current(ref, DataHoldingRecord, DATA_HOLDING_KIND, closed_only=True) is not None:
            self._held.erase_own(ref, (digest,))
            raise IntakeRefused(IntakeRefusalCode.PROCESSING_CLOSED, "deletion was requested during this write")
        return digest

    def delete(self, ref: ProcessingRef, *, principal: PrincipalRef) -> DataDeletionProof:
        """Deletion on request; may be repeated."""
        return self._delete(ref, "REQUEST", principal)

    def purge_expired(
        self, scope: SfxScope, work_item_id: str, *, principal: PrincipalRef
    ) -> tuple[DataDeletionProof, ...]:
        """The retention job: delete the data of every expired record of the work item."""
        proofs: list[DataDeletionProof] = []
        for artifact_id in self._records.artifact_ids(scope, work_item_id):
            segments = artifact_id.split(":")
            if len(segments) < 3 or segments[2] != PROCESSING_RECORD_KIND:
                continue
            record = self._records.current(scope, artifact_id, CustomerDataProcessingRecord)
            if record is None or not self._expired(record):
                continue
            ref = ProcessingRef(scope, work_item_id, record.scenario_id, record.processing_id)
            proof = self._current(ref, DataDeletionProof, DELETION_PROOF_KIND)
            if proof is None or proof.outcome != "OWNED_STORES_ERASED":
                proofs.append(self._delete(ref, "EXPIRY", principal))
        return tuple(proofs)

    def verify_deletion(self, ref: ProcessingRef) -> DataDeletionProof:
        """Check the stored proof against the inventory and against the stores as they are now."""
        proof = self._current(ref, DataDeletionProof, DELETION_PROOF_KIND)
        holding = self._current(ref, DataHoldingRecord, DATA_HOLDING_KIND, closed_only=True)
        if proof is None or holding is None:
            raise IntakeRefused(IntakeRefusalCode.DELETION_UNPROVEN, "there is no deletion proof; request deletion")
        if proof.outcome != "OWNED_STORES_ERASED" or proof.content_digests != holding.content_digests:
            raise IntakeRefused(IntakeRefusalCode.DELETION_UNPROVEN, "the proof does not cover the held content")
        if {entry.store_id for entry in proof.stores} != {store.store_id for store in DATA_STORES}:
            raise IntakeRefused(
                IntakeRefusalCode.DELETION_UNPROVEN, "the proof does not cover every store; delete again"
            )
        if self._held.readable(ref, proof.content_digests):
            raise IntakeRefused(
                IntakeRefusalCode.DELETION_UNPROVEN, "content of this processing is readable again; delete again"
            )
        return proof

    def _require_valid(
        self,
        ref: ProcessingRef,
        environment_class: CustomerEnvironmentClass,
        requested: IntakeScope,
        uploads: Sequence[SourceUpload],
    ) -> CustomerDataProcessingRecord:
        record = self.require_record(ref)
        if record.data_origin == "CUSTOMER":
            raise IntakeRefused(
                IntakeRefusalCode.CUSTOMER_INTAKE_UNAVAILABLE,
                "the intake manifest v1 takes synthetic sources only; customer data is not taken in",
            )
        if environment_class not in record.environment_classes:
            raise IntakeRefused(
                IntakeRefusalCode.PROCESSING_SCOPE, f"the record does not cover the class {environment_class}"
            )
        if requested.mission_id != record.mission_id:
            raise IntakeRefused(IntakeRefusalCode.PROCESSING_SCOPE, "the record covers another mission")
        for position, upload in enumerate(uploads, start=1):
            if upload.origin not in record.source_origins:
                raise IntakeRefused(
                    IntakeRefusalCode.PROCESSING_SCOPE, f"the origin of upload {position} is not in the record"
                )
            if upload.allowed_use_scope == "FIXTURE_ONLY":
                raise IntakeRefused(
                    IntakeRefusalCode.PROCESSING_SCOPE, f"upload {position}: customer data is never a test fixture"
                )
        return record

    def _released(
        self,
        ref: ProcessingRef,
        uploads: Sequence[SourceUpload],
        principal: PrincipalRef,
        release: Callable[[], _ResultT],
    ) -> _ResultT:
        # Held first: a release that fails half way still leaves the digests to erase.
        digests = tuple(compute_sha256_content_digest(upload.content) for upload in uploads)
        self._hold(ref, "OPEN", digests, principal)
        result = release()
        if self._current(ref, DataHoldingRecord, DATA_HOLDING_KIND, closed_only=True) is not None:
            self._held.erase_own(ref, digests)
            raise IntakeRefused(IntakeRefusalCode.PROCESSING_CLOSED, "deletion was requested during this intake")
        return result

    def _delete(self, ref: ProcessingRef, trigger: DeletionTrigger, principal: PrincipalRef) -> DataDeletionProof:
        record = self._current(ref, CustomerDataProcessingRecord, PROCESSING_RECORD_KIND)
        if record is None:
            raise IntakeRefused(IntakeRefusalCode.PROCESSING_MISSING, "no data processing record in this scope")
        holding = self._hold(ref, "DELETION_REQUESTED", (), principal)
        self._held.separate_others(ref, holding.content_digests)
        self._held.erase(ref, holding.content_digests)
        left = self._held.readable(ref, holding.content_digests)
        proof = DataDeletionProof.sealed(
            **self._envelope(ref, DELETION_PROOF_KIND, principal),
            processing_id=ref.processing_id,
            processing_ref=record.artifact_ref(),
            trigger=trigger,
            outcome="NOT_ERASED" if left else "OWNED_STORES_ERASED",
            content_digests=holding.content_digests,
            stores=tuple(self._store_proof(store, len(holding.content_digests), left) for store in DATA_STORES),
            missing_platform=MISSING_PLATFORM,
        )
        self._records.append_envelope(ref.scope, proof)
        return proof

    @staticmethod
    def _store_proof(store: DataStore, held: int, left: int) -> StoreProof:
        status = store.disposition
        detail = store.detail
        if status == "ERASE":
            status = "NOT_ERASED" if left else "ERASED_VERIFIED"
            detail = f"{held - left} of {held} held contents are no longer readable as held by this processing"
        return StoreProof(store_id=store.store_id, owner=store.owner, status=status, detail=detail)

    def _hold(
        self, ref: ProcessingRef, state: str, digests: Sequence[str], principal: PrincipalRef
    ) -> DataHoldingRecord:
        held = self._current(ref, DataHoldingRecord, DATA_HOLDING_KIND)
        known = held.content_digests if held is not None else ()
        holding = DataHoldingRecord.sealed(
            **self._envelope(ref, DATA_HOLDING_KIND, principal),
            processing_id=ref.processing_id,
            state=state,
            content_digests=tuple({*known, *digests}),
        )
        # A concurrent writer makes this fail with a conflict, so no digest is lost.
        self._records.append_envelope(ref.scope, holding)
        return holding

    def _envelope(self, ref: ProcessingRef, kind: str, principal: PrincipalRef) -> dict[str, object]:
        artifact_id = ref.artifact_id(kind)
        return {
            "tenant_id": ref.scope.tenant_id,
            "workspace_id": ref.scope.workspace_id,
            "work_item_id": ref.work_item_id,
            "scenario_id": ref.scenario_id,
            "artifact_id": artifact_id,
            "version": self._records.current_version_number(ref.scope, artifact_id) + 1,
            "created_at": self._clock(),
            "created_by": principal,
        }

    def _current(
        self, ref: ProcessingRef, record_type: type[_Record], kind: str, *, closed_only: bool = False
    ) -> _Record | None:
        record = self._records.current(ref.scope, ref.artifact_id(kind), record_type)
        if record is not None and record.work_item_id != ref.work_item_id:
            raise IntakeRefused(IntakeRefusalCode.PROCESSING_SCOPE, "the processing belongs to another work item")
        if closed_only and isinstance(record, DataHoldingRecord) and record.state != "DELETION_REQUESTED":
            return None
        return record

    def _expired(self, record: CustomerDataProcessingRecord) -> bool:
        return self._clock() >= datetime.fromisoformat(record.retention_until)
