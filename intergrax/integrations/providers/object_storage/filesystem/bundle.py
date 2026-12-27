# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from pathlib import Path

from intergrax.integrations._shared.p3.clients import FilesystemBlobClient
from intergrax.integrations._shared.p3.configs import FilesystemIntegrationConfig
from intergrax.integrations._shared.p3.factories import (
    create_filesystem_object_storage as _legacy_create_filesystem_object_storage,
)
from intergrax.integrations.contracts.base import IntegrationConfigurationError
from intergrax.integrations.providers.object_storage.filesystem.conditional_storage import (
    FilesystemCatalogObjectStorage,
)
from intergrax.integrations.providers.object_storage.filesystem.integration import (
    FILESYSTEM_OBJECT_STORAGE_PROVIDER_ID,
    FilesystemObjectStorageClient,
    FilesystemObjectStorageIntegration,
    FilesystemObjectStorageIntegrationConfig,
)

__all__ = [
    "create_filesystem_object_storage",
    "create_filesystem_object_storage_integration",
]


def create_filesystem_object_storage_integration(
    *,
    client: FilesystemObjectStorageClient | None = None,
    enabled: bool = False,
) -> FilesystemObjectStorageIntegration:
    """
    Build a contract-based Filesystem object storage integration.

    The legacy facade (create_filesystem_object_storage) is unchanged.
    Client must be injected explicitly when enabled=True; disabled by default.
    """
    if enabled and client is None:
        raise IntegrationConfigurationError(
            "Filesystem object storage integration requires an injected client when enabled=True",
        )
    if client is not None:
        return FilesystemObjectStorageIntegration.from_client(client, enabled=enabled)
    return FilesystemObjectStorageIntegration.for_provider(
        provider_id=FILESYSTEM_OBJECT_STORAGE_PROVIDER_ID,
        display_name="Filesystem",
        config=FilesystemObjectStorageIntegrationConfig(enabled=enabled),
    )


def create_filesystem_object_storage(**kwargs: object) -> FilesystemObjectStorageIntegration:
    """Compatibility shim — constructs FilesystemObjectStorageIntegration from legacy runtime."""
    if not kwargs:
        return create_filesystem_object_storage_integration(enabled=False)
    runtime = (
        _catalog_storage(**kwargs)
        if kwargs.get("object_storage") is None
        else _legacy_create_filesystem_object_storage(**kwargs)
    )
    if isinstance(runtime, FilesystemObjectStorageIntegration):
        return runtime
    return FilesystemObjectStorageIntegration.from_client(runtime)


def _catalog_storage(**kwargs: object) -> FilesystemCatalogObjectStorage:
    kwargs.pop("object_storage", None)
    client = kwargs.pop("client", None)
    client_factory = kwargs.pop("client_factory", None)
    config = FilesystemIntegrationConfig.from_env(**kwargs)
    if client is None and callable(client_factory):
        client = client_factory()
    if client is None:
        client = FilesystemBlobClient(Path(config.require_root()))
    return FilesystemCatalogObjectStorage(config, client)
