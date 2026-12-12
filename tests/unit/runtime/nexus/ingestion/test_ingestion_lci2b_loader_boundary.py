# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.integrations.contracts.document_parser import ParsedDocumentFragment
from intergrax.knowledge.contracts import KnowledgeDocument
from intergrax.knowledge.contracts.document import RESERVED_METADATA_KEYS
from intergrax.llm.messages import AttachmentRef
from intergrax.rag.document_loaders.contracts.base_document_parser import BaseDocumentParser
from intergrax.rag.document_loaders.contracts.metadata_contract import build_loader_metadata
from intergrax.rag.document_loaders.documents_loader import DocumentsLoader
from intergrax.rag.document_loaders.pipeline.document_handler_loading import PipelineDocumentHandler
from intergrax.rag.document_loaders.pipeline.metadata_pipeline import MetadataPipeline
from intergrax.rag.document_loaders.pipeline.normalizer_pipeline import NormalizerPipeline
from intergrax.rag.document_loaders.registry.document_handler_registry import DocumentHandlerRegistry
from intergrax.runtime.nexus.ingestion.attachments import AttachmentResolver
from intergrax.runtime.nexus.ingestion.ingestion_service import AttachmentIngestionService


class _Resolver(AttachmentResolver):
    def __init__(self, path: Path) -> None:
        self._path = path

    async def resolve_to_path(self, attachment: AttachmentRef) -> Path:
        return self._path


class _PassthroughParser(BaseDocumentParser):
    @classmethod
    def parser_id(cls) -> str:
        return "tests.passthrough"

    def is_available(self) -> bool:
        return True

    def load(self, source: str):
        return [
            ParsedDocumentFragment(
                text="hello",
                metadata=build_loader_metadata(
                    source=source,
                    parser=self.parser_id(),
                    position=0,
                ),
            )
        ]


class _PassthroughHandler(PipelineDocumentHandler):
    def supports(self, source: str) -> bool:
        return True

    def confidence(self, source: str) -> float:
        return 1.0

    def build_parsers(self):
        return [_PassthroughParser()]


class _NativeSplitter:
    def __init__(self) -> None:
        self.received: list[KnowledgeDocument] | None = None

    def split_documents(self, docs):
        self.received = list(docs)
        return docs


class _NoopEmbedding:
    def embed_texts(self, texts):
        return [[0.0] for _ in texts]

    def embed_documents(self, docs):
        raise AssertionError("attachment ingest must not call embed_documents")


class _AsyncEmbedding:
    async def embed_texts(self, texts):
        return [[0.0] for _ in texts]

    def embed_documents(self, docs):
        raise AssertionError("attachment ingest must not call embed_documents")


class _NoopVectorstore:
    def __init__(self) -> None:
        self.received: dict[str, object] | None = None

    def add_documents(self, **kwargs: object) -> list[str]:
        self.received = kwargs
        return ["vec-0"]


@pytest.mark.asyncio
@pytest.mark.parametrize("embedding", [_NoopEmbedding(), _AsyncEmbedding()])
async def test_attachment_ingestion_uses_real_loader_callback_and_scope(
    tmp_path: Path,
    embedding: object,
) -> None:
    attachment_path = tmp_path / "note.txt"
    attachment_path.write_text("hello", encoding="utf-8")

    registry = DocumentHandlerRegistry()
    registry.register(_PassthroughHandler())

    loader = DocumentsLoader(
        registry=registry,
        normalizer_pipeline=NormalizerPipeline(normalizers=[]),
        metadata_pipeline=MetadataPipeline(providers=[]),
    )
    splitter = _NativeSplitter()
    vectorstore = _NoopVectorstore()

    service = AttachmentIngestionService(
        resolver=_Resolver(attachment_path),
        embedding_manager=embedding,
        vectorstore_manager=vectorstore,
        loader=loader,
        splitter=splitter,
    )

    attachment = AttachmentRef(
        id="att-1",
        type="file",
        uri=f"file://{attachment_path}",
        metadata={
            "custom_label": "retained",
            "attachment_id": "spoofed-attachment",
            "attachment_type": "spoofed-type",
            "session_id": "spoofed-session",
            "user_id": "spoofed-user",
            "workspace_id": "spoofed-workspace",
            "tenant_id": "spoofed-tenant",
            "namespace": "spoofed-namespace",
        },
    )

    result = await service.ingest_attachments_for_session(
        [attachment],
        session_id="sess-1",
        user_id="user-1",
        tenant_id="tenant.test",
        workspace_id="workspace-1",
    )

    assert result[0].num_chunks == 1
    assert result[0].metadata.get("reason") != "ingestion_failed"
    assert splitter.received is not None
    assert isinstance(splitter.received[0], KnowledgeDocument)
    assert splitter.received[0].content == "hello"
    assert RESERVED_METADATA_KEYS.isdisjoint(splitter.received[0].metadata)
    native_metadata = splitter.received[0].metadata
    assert native_metadata["custom_label"] == "retained"
    assert native_metadata["attachment_id"] == "att-1"
    assert native_metadata["attachment_type"] == "file"
    assert native_metadata["session_id"] == "sess-1"
    assert native_metadata["user_id"] == "user-1"
    assert "workspace_id" not in native_metadata
    assert "tenant_id" not in native_metadata
    assert "namespace" not in native_metadata
    assert splitter.received[0].scope.tenant_id == "tenant.test"
    assert splitter.received[0].scope.namespace == "workspace-1"
    assert vectorstore.received is not None
    assert "base_metadata" not in vectorstore.received
    stored_doc = vectorstore.received["documents"][0]
    assert isinstance(stored_doc, KnowledgeDocument)
    assert stored_doc.scope.tenant_id == "tenant.test"
    assert stored_doc.scope.namespace == "workspace-1"
    stored_metadata = stored_doc.metadata
    assert stored_metadata["custom_label"] == "retained"
    assert stored_metadata["attachment_id"] == "att-1"
    assert stored_metadata["attachment_type"] == "file"
    assert stored_metadata["session_id"] == "sess-1"
    assert stored_metadata["user_id"] == "user-1"
    assert "workspace_id" not in stored_metadata
    assert "tenant_id" not in stored_metadata
    assert "namespace" not in stored_metadata

    loaded = loader.load_document(
        str(attachment_path),
        tenant_id="tenant.test",
        namespace="workspace-1",
        use_default_metadata=False,
        call_custom_metadata=lambda doc, source: {
            "attachment_id": attachment.id,
            "session_id": "sess-1",
            "user_id": "user-1",
        },
    )
    assert loaded[0].scope.tenant_id == "tenant.test"
    assert loaded[0].scope.namespace == "workspace-1"
    assert "tenant_id" not in loaded[0].metadata
