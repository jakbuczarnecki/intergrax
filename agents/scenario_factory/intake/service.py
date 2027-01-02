# © Artur Czarnecki. All rights reserved.

"""Source intake: declaration checks, screening, malware verdict, release and manifest.

Bytes are released only to the Collaborative Work content store (``ArtifactContentStore``) and
only after every check passed. Quarantined or failed uploads are recorded by digest and their
bytes are not persisted anywhere. The manifest is returned to the caller; its persistence
belongs to the SFX persistence package.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from intergrax.collaborative_work.content_storage import (
    ArtifactContentStore,
    StoreArtifactContentRequest,
)
from intergrax.contracts.validation import compute_sha256_content_digest
from pydantic import TypeAdapter, ValidationError

from agents.scenario_factory.contracts import Identifier

from .errors import IntakeRefusalCode, IntakeRefused
from .holding_content import ScopedContentStore
from .manifest import (
    SYNTHETIC_CLASSIFICATION,
    SourceIntakeManifest,
    SourceRecord,
)
from .scanner import MalwareScanner, MalwareScanResult, MalwareVerdict
from .screening import ScreeningLimits, ScreeningReason, ScreeningResult, screen_upload
from .secrets import holds_secret_value

_IDENTIFIER: TypeAdapter[str] = TypeAdapter(Identifier)


@dataclass(frozen=True, slots=True)
class IntakeScope:
    """Scope of one intake; the caller's instance comes from its authenticated context."""

    tenant_id: str
    workspace_id: str
    mission_id: str


@dataclass(frozen=True, slots=True)
class SourceUpload:
    """One submitted source with its declared provenance, classification and rights."""

    source_id: str
    source_kind: str
    origin: str
    data_classification: str
    allowed_use_scope: str
    content: bytes = field(repr=False)
    retention_policy_ref: str | None = None


@dataclass(frozen=True, slots=True)
class IntakeOutcome:
    manifest: SourceIntakeManifest
    findings: Mapping[str, tuple[ScreeningReason, ...]]


class SourceIntakeService:
    def __init__(
        self,
        *,
        content_store: ArtifactContentStore,
        scanner: MalwareScanner | None,
        limits: ScreeningLimits | None = None,
    ) -> None:
        self._content_store = content_store
        self._scanner = scanner
        self._limits = limits or ScreeningLimits()

    @property
    def content_store(self) -> ArtifactContentStore:
        return self._content_store

    def releasing_into(self, content_workspace: str) -> SourceIntakeService:
        """The same intake, releasing into ``content_workspace`` instead of the caller's workspace."""
        scoped = copy.copy(self)
        scoped._content_store = ScopedContentStore(self._content_store, content_workspace)
        return scoped

    def intake(
        self,
        *,
        authorized: IntakeScope,
        requested: IntakeScope,
        uploads: Sequence[SourceUpload],
    ) -> IntakeOutcome:
        """Screen ``uploads``. A refused declaration stops the whole request before screening."""
        if authorized != requested:
            raise IntakeRefused(IntakeRefusalCode.TENANT_MISMATCH, "requested scope is not the caller's")
        # Every declaration is valid before anything is screened or stored.
        records = self._declared_records(requested, uploads)

        findings: dict[str, tuple[ScreeningReason, ...]] = {}
        for index, (upload, declared) in enumerate(zip(uploads, records, strict=True)):
            result = self._screen(upload.content, declared)
            findings[declared.source_id] = result.reasons
            artifact_ref = None
            if result.status == "SCAN_PASS" and result.media_type is not None:
                artifact_ref = self._release(requested, upload.content, declared.content_digest, result.media_type)
            records[index] = SourceRecord.model_validate(
                {**declared.model_dump(), "validation_status": result.status, "artifact_ref": artifact_ref}
            )

        manifest = SourceIntakeManifest.sealed(
            tenant_id=requested.tenant_id,
            workspace_id=requested.workspace_id,
            mission_id=requested.mission_id,
            sources=tuple(records),
        )
        return IntakeOutcome(manifest=manifest, findings=findings)

    def _declared_records(self, scope: IntakeScope, uploads: Sequence[SourceUpload]) -> list[SourceRecord]:
        """Validate the request and return one ``PENDING`` record per upload."""
        if not uploads or len(uploads) > self._limits.max_sources:
            raise IntakeRefused(IntakeRefusalCode.INVALID_SOURCE, "source count is outside the accepted range")
        if len({upload.source_id for upload in uploads}) != len(uploads):
            raise IntakeRefused(IntakeRefusalCode.INVALID_SOURCE, "source identifiers must be unique")
        declared = [("tenant_id", scope.tenant_id), ("workspace_id", scope.workspace_id)]
        declared.append(("mission_id", scope.mission_id))
        for position, upload in enumerate(uploads, start=1):
            if upload.data_classification != SYNTHETIC_CLASSIFICATION:
                raise IntakeRefused(IntakeRefusalCode.NOT_SYNTHETIC, "only declared synthetic sources are accepted")
            if len(upload.content) > self._limits.max_upload_bytes:
                raise IntakeRefused(
                    IntakeRefusalCode.SIZE_LIMIT, f"upload {position} exceeds the size limit; split the file"
                )
            declared.append(("source_id", upload.source_id))
            declared.append(("origin", upload.origin))
            declared.append(("retention_policy_ref", upload.retention_policy_ref or ""))
        for name, value in declared:
            if holds_secret_value(value, field_name=name):
                raise IntakeRefused(IntakeRefusalCode.SECRET_VALUE, f"field {name!r} holds a secret value")
        try:
            for value in (scope.tenant_id, scope.workspace_id, scope.mission_id):
                _IDENTIFIER.validate_python(value)
            return [
                SourceRecord.model_validate(
                    {
                        "source_id": upload.source_id,
                        "source_kind": upload.source_kind,
                        "origin": upload.origin,
                        "data_classification": upload.data_classification,
                        "allowed_use_scope": upload.allowed_use_scope,
                        "content_digest": compute_sha256_content_digest(upload.content),
                        "validation_status": "PENDING",
                        "retention_policy_ref": upload.retention_policy_ref,
                    }
                )
                for upload in uploads
            ]
        except ValidationError as exc:
            raise IntakeRefused(IntakeRefusalCode.INVALID_SOURCE, "source declaration is not valid") from exc

    def _screen(self, content: bytes, declared: SourceRecord) -> ScreeningResult:
        result = screen_upload(content, kind=declared.source_kind, limits=self._limits)
        if result.status != "SCAN_PASS":
            return result
        reason = self._malware_reason(content, declared.content_digest)
        if reason is None:
            return result
        return ScreeningResult("QUARANTINED", (reason,))

    def _malware_reason(self, content: bytes, digest: str) -> ScreeningReason | None:
        """``None`` only for a clean verdict on exactly these bytes."""
        if self._scanner is None:
            return ScreeningReason.SCANNER_ABSENT
        try:
            result = self._scanner.scan(content=content, content_digest=digest)
        except Exception:  # any scanner failure means quarantine
            return ScreeningReason.SCANNER_FAILED
        if not isinstance(result, MalwareScanResult) or result.content_digest != digest:
            return ScreeningReason.SCANNER_UNCERTAIN
        if result.verdict is MalwareVerdict.MALICIOUS:
            return ScreeningReason.MALWARE_DETECTED
        if result.verdict is not MalwareVerdict.CLEAN:
            return ScreeningReason.SCANNER_UNCERTAIN
        return None

    def _release(self, scope: IntakeScope, content: bytes, digest: str, media_type: str) -> str:
        stored = self._content_store.put(
            StoreArtifactContentRequest(
                tenant_id=scope.tenant_id,
                workspace_id=scope.workspace_id,
                body=content,
                media_type=media_type,
            )
        )
        if stored.integrity_digest != digest:
            raise IntakeRefused(IntakeRefusalCode.STORAGE_INTEGRITY, "stored content does not match the upload")
        return stored.content_ref
