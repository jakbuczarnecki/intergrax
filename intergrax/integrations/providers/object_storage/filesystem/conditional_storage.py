# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Atomic create for the filesystem backend; the shared catalog storage does not claim it."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol, runtime_checkable

from intergrax.integrations._shared.catalog_object_storage import CatalogObjectStorage, ObjectKeyConfig
from intergrax.integrations.contracts.base import IntegrationConfigurationError
from intergrax.integrations.contracts.object_storage import StoredObject


@runtime_checkable
class ConditionalBlobClient(Protocol):
    """Blob client that can create an object atomically."""

    def put_object_if_absent(
        self,
        *,
        Key: str,
        Body: bytes,
        ContentType: str,
        Metadata: Mapping[str, str] | None = None,
    ) -> bool: ...


class FilesystemCatalogObjectStorage(CatalogObjectStorage):
    """Catalog storage of the filesystem provider: adds atomic create, a missing key reads as ``None``."""

    def __init__(self, config: ObjectKeyConfig, client: object) -> None:
        super().__init__(config, client, factory_name="create_filesystem_object_storage")

    def get(self, key: str) -> StoredObject | None:
        try:
            return super().get(key)
        except FileNotFoundError:
            return None

    def put_if_absent(
        self,
        key: str,
        body: bytes,
        *,
        content_type: str = "application/octet-stream",
        metadata: Mapping[str, str] | None = None,
    ) -> bool:
        self._require_open()
        client = self._client
        if not isinstance(client, ConditionalBlobClient):
            raise IntegrationConfigurationError(f"{self._factory_name}: blob client cannot create atomically")
        return client.put_object_if_absent(
            Key=self._config.object_key(key),
            Body=body,
            ContentType=content_type,
            Metadata=metadata,
        )
