# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from intergrax.rag.retrievers.contracts.base_retriever import (
    RetrievalHit,
    RetrieverQuery,
)
from intergrax.rag.retrievers.contracts.base_retriever_manager import BaseRetrieverManager
from intergrax.rag.retrievers.contracts.retriever_execution_metadata import RetrieverExecutionMetadata
from intergrax.rag.retrievers.pipeline.retriever_pipeline import RetrieverPipeline
from intergrax.rag.vectorstore.contracts.native_vectorstore import VectorStoreScope
from intergrax.rag.vectorstore.contracts.vector_store import MetadataFilter


class RetrieverManager(BaseRetrieverManager):
    """
    Public entry point for retrieval operations.

    Responsibilities
    ----------------
    - expose simplified retrieval API
    - delegate execution to RetrieverPipeline
    """

    def __init__(
        self,
        pipeline: RetrieverPipeline,
    ) -> None:

        self._pipeline = pipeline

    @property
    def supports_scoped_retrieval(self) -> bool:
        return True

    @property
    def last_execution(self) -> RetrieverExecutionMetadata | None:
        return self._pipeline.last_execution

    def retrieve(
        self,
        query_text: str,
        *,
        retriever_id: str,
        query_embedding: NDArray[np.float32] | Sequence[float] | None = None,
        top_k: int = 5,
        metadata_filter: MetadataFilter | None = None,
        scope: VectorStoreScope | None = None,
        include_embeddings: bool = False,
    ) -> list[RetrievalHit]:
        """
        Retrieve candidates for query text.
        """

        return self._pipeline.retrieve(
            query_text=query_text,
            query_embedding=query_embedding,
            top_k=top_k,
            metadata_filter=metadata_filter,
            scope=scope,
            include_embeddings=include_embeddings,
            retriever_id=retriever_id,
        )

    def retrieve_query(
        self,
        query: RetrieverQuery,
        retriever_id: str,
    ) -> list[RetrievalHit]:
        """
        Retrieve using preconstructed RetrieverQuery.
        """

        return self._pipeline.retrieve_query(query, retriever_id=retriever_id)
