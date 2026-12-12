# © Artur Czarnecki. All rights reserved.

"""Session attachment search passes tenant isolation as vector-store scope."""

from __future__ import annotations

import pytest
from intergrax.rag.vectorstore.contracts.native_vectorstore import VectorStoreScope
from intergrax.runtime.nexus.ingestion.ingestion_service import AttachmentIngestionService

pytestmark = pytest.mark.unit


class _Embedding:
    def embed_one(self, text: str) -> list[float]:
        return [0.0]


class _Vectorstore:
    def __init__(self) -> None:
        self.received: dict[str, object] = {}

    def query(self, **kwargs: object) -> list[object]:
        self.received = kwargs
        return []


@pytest.mark.asyncio
async def test_session_attachment_search_uses_native_scope() -> None:
    vectorstore = _Vectorstore()
    service = AttachmentIngestionService(
        resolver=object(),
        embedding_manager=_Embedding(),
        vectorstore_manager=vectorstore,
        loader=object(),
        splitter=object(),
    )

    await service.search_session_attachments(
        query="hello",
        session_id="sess-1",
        user_id="user-1",
        tenant_id="tenant.test",
        workspace_id="workspace-1",
    )

    assert vectorstore.received["scope"] == VectorStoreScope(tenant_id="tenant.test", namespace="workspace-1")
    conditions = vectorstore.received["metadata_filter"].conditions
    assert dict(conditions) == {"session_id": "sess-1", "user_id": "user-1"}
