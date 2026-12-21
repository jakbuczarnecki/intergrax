# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.


import pytest

pytest.importorskip(
    "langchain_core", reason="requires the 'dev-ci-rag' extra (langchain-core); executed by the rag-guard CI profile"
)
import numpy as np
import requests
from intergrax.knowledge.contracts import KnowledgeDocument
from intergrax.rag.embedding.embedding_manager import EmbeddingManager
from intergrax.rag.embedding.engine.embedding_engine import EmbeddingEngine
from intergrax.rag.embedding.pipeline.embedding_pipeline import EmbeddingPipeline
from intergrax.rag.embedding.providers.ollama_embedding_provider import OllamaEmbeddingProvider

pytestmark = pytest.mark.integration


def _knowledge_document(document_id: str, content: str) -> KnowledgeDocument:
    return KnowledgeDocument(
        schema_version=1,
        identity={"document_id": document_id, "root_document_id": document_id},
        scope={"tenant_id": "test-tenant", "namespace": "embedding"},
        content=content,
        metadata={},
        provenance={"source_kind": "test", "source_id": document_id},
    )


def ollama_available() -> bool:
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=1)
        return r.status_code == 200
    except Exception:
        return False


@pytest.mark.integration
@pytest.mark.skipif(not ollama_available(), reason="Ollama server not available")
def test_ollama_embedding_documents() -> None:

    provider = OllamaEmbeddingProvider()
    engine = EmbeddingEngine(provider=provider)
    pipeline = EmbeddingPipeline(engine=engine)
    manager = EmbeddingManager(pipeline=pipeline)

    docs = [
        _knowledge_document("1", "Embeddings enable semantic search."),
        _knowledge_document("2", "Vector similarity powers RAG systems."),
    ]

    result = manager.embed_documents(docs)

    assert len(result.embeddings) == 2

    vector_0 = result.embeddings[0]
    vector_1 = result.embeddings[1]

    assert isinstance(vector_0, np.ndarray)
    assert isinstance(vector_1, np.ndarray)

    assert vector_0.ndim == 1
    assert vector_1.ndim == 1

    assert vector_0.shape[0] > 0
    assert vector_1.shape[0] > 0

    assert result.documents[0].content == docs[0].content
    assert result.documents[1].content == docs[1].content
