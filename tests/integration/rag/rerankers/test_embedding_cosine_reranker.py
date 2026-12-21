# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

import pytest

pytest.importorskip("sentence_transformers", reason="requires the 'rag-local-embeddings' extra (sentence-transformers)")

from intergrax.integrations.contracts.base import LabSelectorOptIn
from intergrax.rag.embedding.bootstrap.default_embedding_engine import create_default_embedding_pipeline
from intergrax.rag.embedding.embedding_manager import EmbeddingManager
from intergrax.rag.embedding.registry.provider_authority import lab_embedding_provider_slug
from intergrax.rag.rerankers.contracts.reranker_types import (
    RerankerResult,
)
from intergrax.rag.rerankers.providers.embedding_cosine_reranker import (
    EmbeddingCosineReranker,
)
from tests.integration.rag.rerankers._datasets import candidates

pytestmark = pytest.mark.integration

_LAB_EMBEDDING_OPT_IN = LabSelectorOptIn(
    selector=lab_embedding_provider_slug(),
    reason="embedding cosine reranker integration: laboratory embedding provider",
)


def test_embedding_cosine_reranker_basic() -> None:

    embed_manager = EmbeddingManager(
        pipeline=create_default_embedding_pipeline(lab_opt_in=_LAB_EMBEDDING_OPT_IN),
    )

    reranker = EmbeddingCosineReranker(embed_manager)

    results = reranker.rerank(
        query="What is the capital of France?",
        candidates=candidates(),
    )

    assert isinstance(results, (list, tuple))

    assert all(isinstance(r, RerankerResult) for r in results)

    assert len(results) == 3

    assert results[0].rank == 0


def test_embedding_cosine_reranker_limit() -> None:

    embed_manager = EmbeddingManager(
        pipeline=create_default_embedding_pipeline(lab_opt_in=_LAB_EMBEDDING_OPT_IN),
    )

    reranker = EmbeddingCosineReranker(embed_manager)

    results = reranker.rerank(
        query="What is the capital of France?",
        candidates=candidates(),
        limit=1,
    )

    assert len(results) == 1

    assert results[0].rank == 0
