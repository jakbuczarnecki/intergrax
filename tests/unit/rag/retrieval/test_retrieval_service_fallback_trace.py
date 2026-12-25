# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from collections.abc import Sequence

import pytest
from intergrax.rag.profiles.rag_profile import RagProfile
from intergrax.rag.retrieval.retrieval_errors import RetrievalError, RetrievalErrorKind
from intergrax.rag.retrieval.retrieval_request import RetrievalRequest
from intergrax.rag.retrieval.retrieval_service import RetrievalService
from intergrax.rag.retrievers.contracts.base_retriever import (
    RetrievalHit,
    RetrieverQuery,
)
from intergrax.rag.retrievers.contracts.base_retriever_manager import BaseRetrieverManager
from intergrax.rag.retrievers.contracts.retriever_execution_metadata import RetrieverExecutionMetadata
from tests.unit.rag.retrieval.retrieval_hit_fixtures import stub_retrieval_hit

pytestmark = pytest.mark.gate


class _FallbackAwareManager(BaseRetrieverManager):
    def __init__(self) -> None:
        self._execution = RetrieverExecutionMetadata(
            requested_retriever_id="fusion",
            used_retriever_id="hybrid",
            attempted_retriever_ids=["fusion", "hybrid"],
            fallback_applied=True,
        )

    @property
    def last_execution(self) -> RetrieverExecutionMetadata | None:
        return self._execution

    def retrieve(
        self,
        query_text: str,
        *,
        retriever_id: str,
        query_embedding: Sequence[float] | None = None,
        top_k: int = 5,
        metadata_filter=None,
        include_embeddings: bool = False,
    ) -> list[RetrievalHit]:
        return [
            stub_retrieval_hit(
                content=f"answer for {query_text}",
                document_id="c1",
            )
        ]

    def retrieve_query(self, query: RetrieverQuery, retriever_id: str) -> list[RetrievalHit]:
        return self.retrieve(query.query_text, retriever_id=retriever_id, top_k=query.top_k)


class _FailingManager(BaseRetrieverManager):
    def retrieve(self, query_text: str, **kwargs: object) -> list[RetrievalHit]:
        raise RetrievalError(
            kind=RetrievalErrorKind.RETRIEVER_EXHAUSTED,
            message="all retrievers failed",
            retriever_id="fusion",
            attempted_retriever_ids=("fusion", "hybrid", "vector_similarity"),
            retryable=False,
        )

    def retrieve_query(self, query: RetrieverQuery, retriever_id: str) -> list[RetrievalHit]:
        return self.retrieve(query.query_text, retriever_id=retriever_id)


def test_retrieval_service_records_fallback_trace() -> None:
    service = RetrievalService(
        retriever_manager=_FallbackAwareManager(),
        profile=RagProfile(enable_rerank=False, retriever_id="fusion"),
    )
    result = service.retrieve(RetrievalRequest(query="hello world"))

    assert result.used is True
    assert result.trace.retriever_id == "hybrid"
    assert result.trace.fallback_applied is True
    assert result.trace.attempted_retriever_ids == ["fusion", "hybrid"]


def test_retrieval_service_maps_retrieval_error_to_result() -> None:
    service = RetrievalService(
        retriever_manager=_FailingManager(),
        profile=RagProfile(enable_rerank=False),
    )
    result = service.retrieve(RetrievalRequest(query="hello world"))

    assert result.used is False
    assert result.reason == "retriever_failed"
    assert result.trace.retrieval_error_kind == RetrievalErrorKind.RETRIEVER_EXHAUSTED.value
    assert result.trace.attempted_retriever_ids == ["fusion", "hybrid", "vector_similarity"]
