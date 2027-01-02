# © Artur Czarnecki. All rights reserved.

"""Released content of one processing (SFP-S7-02): an object of its own per holding.

The content store addresses bytes by tenant, workspace and digest. Each processing therefore
releases into a content scope of its own, so equal bytes of two processings are two objects and
deleting one never touches the other. Data released before this layout lies in the workspace
scope, shared by everyone who sent equal bytes; before that object is erased, every other open
holding that names it gets a copy of its own.
"""

from __future__ import annotations

from collections.abc import Sequence

from intergrax.collaborative_work.content_storage import (
    ArtifactContentIntegrityError,
    ArtifactContentStore,
    GetArtifactContentRequest,
    StoreArtifactContentRequest,
    StoredArtifactContent,
)
from intergrax.contracts.collaborative_work import ArtifactContentRef

from agents.scenario_factory.persistence import SfxArtifactStore, SfxScope
from agents.scenario_factory.persistence.scope import DATA_HOLDING_KIND

from .erasure import ContentEraser
from .processing_contracts import DataHoldingRecord
from .processing_ref import ProcessingRef

# A control character: no workspace identifier of a caller looks like a holding scope.
_SEPARATOR = "\x1f"
_ANY_MEDIA_TYPE = "application/octet-stream"


def _holding_scope(workspace_id: str, holding_artifact_id: str) -> str:
    return _SEPARATOR.join((workspace_id, "sfx-holding", holding_artifact_id))


def holding_workspace(ref: ProcessingRef) -> str:
    """The content scope that only this processing releases into."""
    return _holding_scope(ref.scope.workspace_id, ref.artifact_id(DATA_HOLDING_KIND))


def _content_ref(digest: str) -> ArtifactContentRef:
    return ArtifactContentRef(
        content_ref="artifact-content://sha256/" + digest.removeprefix("sha256:"),
        media_type=_ANY_MEDIA_TYPE,
        integrity_digest=digest,
    )


class ScopedContentStore:
    """The content store with every request moved into one holding scope."""

    def __init__(self, inner: ArtifactContentStore, workspace_id: str) -> None:
        self._inner = inner
        self._workspace_id = workspace_id

    def put(self, request: StoreArtifactContentRequest) -> ArtifactContentRef:
        return self._inner.put(request.model_copy(update={"workspace_id": self._workspace_id}))

    def get(self, request: GetArtifactContentRequest) -> StoredArtifactContent | None:
        return self._inner.get(request.model_copy(update={"workspace_id": self._workspace_id}))


class HeldContent:
    """Reading, separating and erasing what processings hold."""

    def __init__(self, records: SfxArtifactStore, content: ArtifactContentStore, eraser: ContentEraser) -> None:
        self._records = records
        self._content = content
        self._eraser = eraser

    def read(self, ref: ProcessingRef, digest: str) -> bytes | None:
        """The processing's own object; data of the old layout is still in the workspace scope."""
        for workspace_id in (holding_workspace(ref), ref.scope.workspace_id):
            found = self._content.get(
                GetArtifactContentRequest(
                    tenant_id=ref.scope.tenant_id, workspace_id=workspace_id, content_ref=_content_ref(digest)
                )
            )
            if found is not None:
                return found.body
        return None

    def write(self, ref: ProcessingRef, body: bytes, media_type: str) -> None:
        """Put bytes into this processing's own scope."""
        self._content.put(
            StoreArtifactContentRequest(
                tenant_id=ref.scope.tenant_id,
                workspace_id=holding_workspace(ref),
                body=body,
                media_type=media_type,
            )
        )

    def separate_others(self, ref: ProcessingRef, digests: Sequence[str]) -> None:
        """Give every other open holding of an old-layout object a copy of its own."""
        own = ref.artifact_id(DATA_HOLDING_KIND)
        for artifact_id in self._records.workspace_artifact_ids(ref.scope):
            segments = artifact_id.split(":")
            if artifact_id == own or len(segments) < 3 or segments[2] != DATA_HOLDING_KIND:
                continue
            holding = self._open_holding(ref.scope, artifact_id)
            if holding is None:
                continue
            for digest in sorted(set(digests) & set(holding.content_digests)):
                self._separate(ref.scope, artifact_id, digest)

    def erase(self, ref: ProcessingRef, digests: Sequence[str]) -> None:
        """The processing's own objects and the old-layout objects of the same digests."""
        for digest in digests:
            for workspace_id in (holding_workspace(ref), ref.scope.workspace_id):
                self._eraser.erase(tenant_id=ref.scope.tenant_id, workspace_id=workspace_id, content_digest=digest)

    def erase_own(self, ref: ProcessingRef, digests: Sequence[str]) -> None:
        """Only what this processing released into its own scope."""
        for digest in digests:
            self._eraser.erase(
                tenant_id=ref.scope.tenant_id, workspace_id=holding_workspace(ref), content_digest=digest
            )

    def readable(self, ref: ProcessingRef, digests: Sequence[str]) -> int:
        """How many digests are still readable, in the own scope or in the workspace scope."""
        workspaces = (holding_workspace(ref), ref.scope.workspace_id)
        return sum(
            any(self._is_readable(ref.scope, workspace_id, digest) for workspace_id in workspaces) for digest in digests
        )

    def _open_holding(self, scope: SfxScope, artifact_id: str) -> DataHoldingRecord | None:
        holding = self._records.current(scope, artifact_id, DataHoldingRecord)
        return None if holding is None or holding.state != "OPEN" else holding

    def _is_readable(self, scope: SfxScope, workspace_id: str, digest: str) -> bool:
        return self._eraser.is_readable(tenant_id=scope.tenant_id, workspace_id=workspace_id, content_digest=digest)

    def _separate(self, scope: SfxScope, holder: str, digest: str) -> None:
        target = _holding_scope(scope.workspace_id, holder)
        if self._is_readable(scope, target, digest):
            return
        try:
            shared = self._content.get(
                GetArtifactContentRequest(
                    tenant_id=scope.tenant_id, workspace_id=scope.workspace_id, content_ref=_content_ref(digest)
                )
            )
        except ArtifactContentIntegrityError:
            return  # damaged bytes are nobody's readable data; the deletion goes on
        if shared is None:
            return
        self._content.put(
            StoreArtifactContentRequest(
                tenant_id=scope.tenant_id, workspace_id=target, body=shared.body, media_type=_ANY_MEDIA_TYPE
            )
        )
        # A deletion of the holder may have run meanwhile; it marks itself before it erases.
        if self._open_holding(scope, holder) is None:
            self._eraser.erase(tenant_id=scope.tenant_id, workspace_id=target, content_digest=digest)
