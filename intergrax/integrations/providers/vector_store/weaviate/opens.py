# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Low-level Weaviate openers — vendor SDK imports stay in this module and ``rag_store.py``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from intergrax.integrations._shared.p2.configs import HttpIntegrationConfig
from intergrax.integrations.contracts.base import IntegrationConfigurationError
from intergrax.integrations.contracts.vector_store import VectorStore
from intergrax.integrations.providers.vector_store.weaviate.integration import WeaviateVectorStoreIntegration


def _import_weaviate() -> Any:
    try:
        import weaviate
    except ImportError as exc:
        raise IntegrationConfigurationError("Weaviate requires weaviate-client") from exc
    return weaviate


def open_weaviate_client(config: HttpIntegrationConfig) -> Any:
    weaviate = _import_weaviate()
    url = config.require_url()
    if config.api_key:
        return weaviate.connect_to_weaviate_cloud(
            cluster_url=url,
            auth_credentials=weaviate.auth.AuthApiKey(config.api_key),
        )
    host = url.replace("http://", "").replace("https://", "")
    return weaviate.connect_to_local(host=host)


def open_weaviate_rag_store(
    config: HttpIntegrationConfig,
    *,
    client: Any | None = None,
    client_factory: Callable[[], Any] | None = None,
) -> Any:
    from intergrax.integrations.providers.vector_store.weaviate.rag_store import WeaviateConfig, WeaviateVectorStore

    resolved_client = client
    if resolved_client is None:
        resolved_client = client_factory() if client_factory else open_weaviate_client(config)
    rag_cfg = WeaviateConfig(collection_name=config.collection, tenant_id=config.tenant_id)
    return WeaviateVectorStore(rag_cfg, client=resolved_client)


def open_weaviate_vector_store(
    config: HttpIntegrationConfig,
    *,
    implementation: VectorStore | None = None,
    store: VectorStore | None = None,
    store_factory: Callable[[], VectorStore] | None = None,
    client: Any | None = None,
    client_factory: Callable[[], Any] | None = None,
) -> VectorStore:
    injected = implementation is not None or store is not None or store_factory is not None
    if injected and (client is not None or client_factory is not None):
        raise IntegrationConfigurationError("Weaviate client open cannot yield an injected vector store")
    if implementation is not None:
        return implementation
    if store is not None:
        inner = store
    elif store_factory is not None:
        inner = store_factory()
    else:
        inner = open_weaviate_rag_store(config, client=client, client_factory=client_factory)
    return WeaviateVectorStoreIntegration.from_store(config, inner)
