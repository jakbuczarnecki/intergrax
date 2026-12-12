# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
"""Qdrant as the legal/research product default (qdrant-client local mode, no server)."""

from __future__ import annotations

import pytest
from intergrax.integrations.contracts.base import (
    IntegrationConfigurationError,
    IntegrationDependencyError,
)
from intergrax.integrations.contracts.integration_profile import IntegrationProfile
from intergrax.integrations.providers.vector_store.qdrant import rag_store
from intergrax.integrations.providers.vector_store.qdrant.config import QdrantIntegrationConfig
from intergrax.integrations.providers.vector_store.qdrant.integration import (
    QdrantVectorStoreIntegration,
)
from intergrax.integrations.providers.vector_store.qdrant.opens import _build_rag_config
from intergrax.knowledge.contracts import KnowledgeDocument
from intergrax.rag.vectorstore.bootstrap.integration_vectorstore import (
    create_vectorstore_from_integration,
)
from intergrax.rag.vectorstore.contracts.native_vectorstore import (
    VectorStoreRecord,
    VectorStoreScope,
)

qdrant_client = pytest.importorskip("qdrant_client")

pytestmark = pytest.mark.unit

_PRESETS = (IntegrationProfile.legal_product, IntegrationProfile.research_product)


@pytest.fixture(autouse=True)
def _no_ambient_qdrant_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("URL", "HOST", "PORT", "TENANT_ID", "COLLECTION", "API_KEY"):
        monkeypatch.delenv(f"INTERGRAX_QDRANT_{name}", raising=False)


def _strict_store(profile: IntegrationProfile, tenant_id: str):
    return create_vectorstore_from_integration(
        profile=profile,
        tenant_id=tenant_id,
        composition_fails_closed=True,
    )


def _record(tenant_id: str) -> VectorStoreRecord:
    document = KnowledgeDocument.model_validate(
        {
            "schema_version": 1,
            "identity": {"document_id": "d1", "root_document_id": "d1"},
            "scope": {"tenant_id": tenant_id},
            "content": f"clause of {tenant_id}",
            "metadata": {},
            "provenance": {"source_kind": "test", "source_id": "s1"},
        }
    )
    return VectorStoreRecord(document=document, embedding=[0.1, 0.2, 0.3], vector_id="d1")


def _local_mode_client():
    """Embedded Qdrant that reports a missing collection the way a server does (HTTP 404)."""
    import httpx
    from qdrant_client.http.exceptions import UnexpectedResponse

    class _LocalModeClient(qdrant_client.QdrantClient):
        def get_collection(self, collection_name: str):
            if not self.collection_exists(collection_name):
                raise UnexpectedResponse(404, "Not Found", b"", httpx.Headers())
            return super().get_collection(collection_name)

    return _LocalModeClient(":memory:")


@pytest.mark.parametrize("preset", _PRESETS)
def test_product_preset_isolates_tenants_on_one_qdrant(preset, monkeypatch: pytest.MonkeyPatch) -> None:
    shared = _local_mode_client()
    monkeypatch.setattr(rag_store, "QdrantClient", lambda **_: shared)
    store_a = _strict_store(preset(), "tenant-a")
    store_b = _strict_store(preset(), "tenant-b")
    scope_a = VectorStoreScope(tenant_id="tenant-a")
    scope_b = VectorStoreScope(tenant_id="tenant-b")

    assert isinstance(store_a, QdrantVectorStoreIntegration)
    store_a.add_records([_record("tenant-a")], scope=scope_a)

    hits = store_a.query([0.1, 0.2, 0.3], scope=scope_a, top_k=5)
    assert [hit.document.content for hit in hits] == ["clause of tenant-a"]
    assert list(store_b.query([0.1, 0.2, 0.3], scope=scope_b, top_k=5)) == []
    with pytest.raises(ValueError):
        store_b.query([0.1, 0.2, 0.3], scope=scope_a, top_k=5)
    with pytest.raises(ValueError):
        store_b.add_records([_record("tenant-a")], scope=scope_b)


@pytest.mark.parametrize("preset", _PRESETS)
def test_product_preset_without_tenant_is_refused(preset) -> None:
    with pytest.raises(IntegrationConfigurationError, match="INTERGRAX_QDRANT_TENANT_ID"):
        create_vectorstore_from_integration(profile=preset(), composition_fails_closed=True)


@pytest.mark.parametrize("preset", _PRESETS)
def test_unreachable_qdrant_fails_without_in_memory_fallback(preset, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INTERGRAX_QDRANT_URL", "http://127.0.0.1:1")
    store = _strict_store(preset(), "tenant-a")
    scope = VectorStoreScope(tenant_id="tenant-a")

    assert isinstance(store, QdrantVectorStoreIntegration)
    with pytest.raises(IntegrationDependencyError):
        store.add_records([_record("tenant-a")], scope=scope)
    with pytest.raises(IntegrationDependencyError):
        store.query([0.1, 0.2, 0.3], scope=scope, top_k=1)


def test_host_and_port_settings_reach_the_store() -> None:
    config = QdrantIntegrationConfig(tenant_id="tenant-a", host="qdrant.internal", port=7000)

    assert _build_rag_config(config).qdrant_url == "http://qdrant.internal:7000"
