# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Filesystem object storage integration (INTEGRATIONS-2D · INTEGRATIONS-2E runtime cutover)."""

from __future__ import annotations

from collections.abc import Mapping

from pydantic import PrivateAttr

from intergrax.integrations.contracts.base import IntegrationConfigurationError
from intergrax.integrations.contracts.object_storage import (
    ConditionalObjectStorage,
    ObjectStorage,
    PresignedUrlMethod,
    StoredObject,
)
from intergrax.runtime.integrations.categories._base import CategoryIntegrationConfig
from intergrax.runtime.integrations.categories.storage import ObjectStorageIntegrationContract

FILESYSTEM_OBJECT_STORAGE_PROVIDER_ID = "filesystem"


class FilesystemObjectStorageIntegrationConfig(CategoryIntegrationConfig):
    """Typed config for Filesystem object storage integration."""

    pass


FilesystemObjectStorageClient = ObjectStorage


class FilesystemObjectStorageIntegration(ObjectStorageIntegrationContract):
    """
    Single public Filesystem object storage entrypoint.

    Legacy catalog factory (create_filesystem_object_storage) owns catalog behavior; legacy factories use from_client().
    """

    config: FilesystemObjectStorageIntegrationConfig = FilesystemObjectStorageIntegrationConfig()
    _client: FilesystemObjectStorageClient | None = PrivateAttr(default=None)

    def put(
        self,
        key: str,
        body: bytes,
        *,
        content_type: str = "application/octet-stream",
        metadata: Mapping[str, str] | None = None,
    ) -> None:
        self._require_client().put(key, body, content_type=content_type, metadata=metadata)

    def put_if_absent(
        self,
        key: str,
        body: bytes,
        *,
        content_type: str = "application/octet-stream",
        metadata: Mapping[str, str] | None = None,
    ) -> bool:
        client = self._require_client()
        if not isinstance(client, ConditionalObjectStorage):
            raise IntegrationConfigurationError(f"{type(self).__name__}: client cannot create atomically")
        return client.put_if_absent(key, body, content_type=content_type, metadata=metadata)

    def get(self, key: str) -> StoredObject | None:
        return self._require_client().get(key)

    def delete(self, key: str) -> None:
        self._require_client().delete(key)

    def presigned_url(
        self,
        key: str,
        *,
        expires_in_seconds: int = 3600,
        method: PresignedUrlMethod = "GET",
    ) -> str:
        return self._require_client().presigned_url(
            key,
            expires_in_seconds=expires_in_seconds,
            method=method,
        )

    def close(self) -> None:
        self._require_client().close()

    def _require_client(self) -> ObjectStorage:
        if self._client is None:
            raise IntegrationConfigurationError(
                f"{type(self).__name__} requires a catalog client for operations",
            )
        return self._client

    @classmethod
    def from_client(
        cls,
        client: FilesystemObjectStorageClient,
        *,
        enabled: bool = False,
    ) -> FilesystemObjectStorageIntegration:
        integration = cls.for_provider(
            provider_id=FILESYSTEM_OBJECT_STORAGE_PROVIDER_ID,
            display_name="Filesystem",
            config=FilesystemObjectStorageIntegrationConfig(enabled=enabled),
        )
        integration._client = client
        return integration

    @property
    def client(self) -> FilesystemObjectStorageClient | None:
        return self._client


ObjectStorage.register(FilesystemObjectStorageIntegration)
