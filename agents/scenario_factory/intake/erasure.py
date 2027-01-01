# © Artur Czarnecki. All rights reserved.

"""Erasure of released source bytes; the content store port itself cannot delete."""

from __future__ import annotations

from typing import Protocol

from intergrax.collaborative_work.content_storage import artifact_content_object_key
from intergrax.contracts.collaborative_work import ArtifactContentRef
from intergrax.integrations.contracts.object_storage import ObjectStorage


class ContentEraser(Protocol):
    def erase(self, *, tenant_id: str, workspace_id: str, content_digest: str) -> None:
        """Remove the scoped content with this digest; no error when it is absent."""
        ...

    def is_readable(self, *, tenant_id: str, workspace_id: str, content_digest: str) -> bool:
        """Whether any bytes are still readable under this digest."""
        ...


def _key(tenant_id: str, workspace_id: str, content_digest: str) -> str:
    # The key depends on the scope and the digest; the media type does not take part.
    ref = ArtifactContentRef(
        content_ref="artifact-content://sha256/" + content_digest.removeprefix("sha256:"),
        media_type="application/octet-stream",
        integrity_digest=content_digest,
    )
    return artifact_content_object_key(tenant_id, workspace_id, ref)


class ObjectStorageContentEraser:
    """Over the object storage that backs ``ObjectStorageArtifactContentStore``."""

    def __init__(self, storage: ObjectStorage) -> None:
        self._storage = storage

    def erase(self, *, tenant_id: str, workspace_id: str, content_digest: str) -> None:
        self._storage.delete(_key(tenant_id, workspace_id, content_digest))

    def is_readable(self, *, tenant_id: str, workspace_id: str, content_digest: str) -> bool:
        return self._storage.get(_key(tenant_id, workspace_id, content_digest)) is not None
