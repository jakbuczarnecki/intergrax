# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Low-level Milvus openers — vendor SDK imports stay in this module and ``rag_store.py``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from intergrax.integrations._shared.p2.configs import HttpIntegrationConfig
from intergrax.integrations.contracts.base import IntegrationConfigurationError
from intergrax.integrations.contracts.vector_store import VectorStore
from intergrax.integrations.providers.vector_store.milvus.integration import MilvusVectorStoreIntegration


def _import_milvus_client() -> Any:
    try:
        from pymilvus import MilvusClient
    except ImportError as exc:
        raise IntegrationConfigurationError("Milvus requires pymilvus") from exc
    return MilvusClient


def open_milvus_client(config: HttpIntegrationConfig) -> Any:
    MilvusClient = _import_milvus_client()
    return MilvusClient(uri=config.require_url(), token=config.api_key or None)


def open_milvus_rag_store(
    config: HttpIntegrationConfig,
    *,
    client: Any | None = None,
    client_factory: Callable[[], Any] | None = None,
) -> Any:
    from intergrax.integrations.providers.vector_store.milvus.rag_store import MilvusConfig, MilvusVectorStore

    resolved_client = client
    if resolved_client is None:
        resolved_client = client_factory() if client_factory else open_milvus_client(config)
    rag_cfg = MilvusConfig(collection_name=config.collection, tenant_id=config.tenant_id)
    return MilvusVectorStore(rag_cfg, client=resolved_client)


def open_milvus_vector_store(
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
        raise IntegrationConfigurationError("Milvus client open cannot yield an injected vector store")
    if implementation is not None:
        return implementation
    if store is not None:
        inner = store
    elif store_factory is not None:
        inner = store_factory()
    else:
        inner = open_milvus_rag_store(config, client=client, client_factory=client_factory)
    return MilvusVectorStoreIntegration.from_store(config, inner)
