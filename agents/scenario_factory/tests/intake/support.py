# © Artur Czarnecki. All rights reserved.

"""Test-only helpers: scanner doubles and archives built in memory at run time."""

from __future__ import annotations

import io
import zipfile

from intergrax.collaborative_work.content_storage import (
    GetArtifactContentRequest,
    StoreArtifactContentRequest,
    StoredArtifactContent,
)
from intergrax.contracts.collaborative_work import ArtifactContentRef
from intergrax.contracts.validation import compute_sha256_content_digest

from agents.scenario_factory.intake import (
    IntakeOutcome,
    IntakeScope,
    MalwareScanResult,
    MalwareVerdict,
    SourceIntakeService,
    SourceUpload,
)

SCOPE = IntakeScope(tenant_id="tenant-a", workspace_id="ws-1", mission_id="mission-ref-1")


def eicar_marker() -> bytes:
    """The standard harmless antivirus test string, assembled in memory only."""
    parts = ("X5O!P%@AP[4\\PZX54(P^)7CC)7}$", "EICAR-STANDARD-", "ANTIVIRUS-TEST-FILE!$H+H*")
    return "".join(parts).encode("ascii")


class MarkerScannerDouble:
    """Test double, not malware detection: flags only the EICAR test string."""

    def __init__(self) -> None:
        self.calls = 0

    def scan(self, *, content: bytes, content_digest: str) -> MalwareScanResult:
        self.calls += 1
        found = eicar_marker() in content
        verdict = MalwareVerdict.MALICIOUS if found else MalwareVerdict.CLEAN
        return MalwareScanResult(verdict=verdict, content_digest=content_digest)


class FailingScannerDouble:
    """Test double: the engine is unavailable."""

    def scan(self, *, content: bytes, content_digest: str) -> MalwareScanResult:
        raise ConnectionError("scanner unavailable")


class FixedScannerDouble:
    """Test double: always answers the same verdict, optionally about other bytes."""

    def __init__(self, verdict: MalwareVerdict, *, digest: str | None = None) -> None:
        self._verdict = verdict
        self._digest = digest

    def scan(self, *, content: bytes, content_digest: str) -> MalwareScanResult:
        return MalwareScanResult(verdict=self._verdict, content_digest=self._digest or content_digest)


def zip_bytes(entries: dict[str, bytes], *, compression: int = zipfile.ZIP_DEFLATED) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=compression) as archive:
        for name, body in entries.items():
            archive.writestr(name, body)
    return buffer.getvalue()


def upload(content: bytes = b"synthetic invoice 1\n", **overrides: object) -> SourceUpload:
    fields: dict[str, object] = {
        "source_id": "src-1",
        "source_kind": "TEXT",
        "origin": "REF-1 synthetic generator",
        "data_classification": "SYNTHETIC_LAB",
        "allowed_use_scope": "DISCOVERY_ONLY",
        "content": content,
    }
    fields.update(overrides)
    return SourceUpload(**fields)  # type: ignore[arg-type]


class MemoryContentStoreDouble:
    """Test double of ``ArtifactContentStore``: keeps what was released, per scope."""

    def __init__(self) -> None:
        self.stored: dict[tuple[str, str, str], bytes] = {}

    def put(self, request: StoreArtifactContentRequest) -> ArtifactContentRef:
        digest = compute_sha256_content_digest(request.body)
        self.stored[(request.tenant_id, request.workspace_id, digest)] = request.body
        return ArtifactContentRef(
            content_ref="artifact-content://sha256/" + digest.removeprefix("sha256:"),
            media_type=request.media_type,
            integrity_digest=digest,
            size_bytes=len(request.body),
        )

    def get(self, request: GetArtifactContentRequest) -> StoredArtifactContent | None:
        body = self.stored.get((request.tenant_id, request.workspace_id, request.content_ref.integrity_digest))
        return None if body is None else StoredArtifactContent(content_ref=request.content_ref, body=body)


def content_store() -> MemoryContentStoreDouble:
    return MemoryContentStoreDouble()


def run_intake(*uploads: SourceUpload, scanner: object = "marker", store: object = None) -> IntakeOutcome:
    service = SourceIntakeService(
        content_store=store or content_store(),  # type: ignore[arg-type]
        scanner=MarkerScannerDouble() if scanner == "marker" else scanner,  # type: ignore[arg-type]
    )
    return service.intake(authorized=SCOPE, requested=SCOPE, uploads=uploads)
