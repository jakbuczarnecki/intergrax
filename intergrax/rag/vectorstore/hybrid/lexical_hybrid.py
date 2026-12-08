# © Artur Czarnecki. All rights reserved.
# Integrax framework – proprietary and confidential.

"""Dense + lexical hybrid query with RRF fusion."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

from intergrax.knowledge.contracts import KnowledgeDocument
from intergrax.rag.retrieval.fusion import reciprocal_rank_fusion
from intergrax.rag.vectorstore.contracts.native_vectorstore import (
    MetadataFilter,
    VectorStoreHit,
    VectorStoreScope,
)
from intergrax.rag.vectorstore.providers.native_provider_boundary import native_hit
from intergrax.rag.vectorstore.sparse.lexical_index import LexicalIndex


class LexicalHybridSupport:
    """
    Mixin: maintain lexical index alongside dense vectors.

    Subclasses must implement dense ``query`` and populate payloads with ``text``.
    A subclass that retains payloads or documents in process assigns ``_payloads`` /
    ``_documents``; the empty defaults mean "nothing retained".
    """

    _payloads: Mapping[str, dict[str, Any]] = MappingProxyType({})
    _documents: Mapping[str, KnowledgeDocument] = MappingProxyType({})

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._lexical_index = LexicalIndex()

    def supports_native_hybrid_search(self) -> bool:
        """In-process lexical indexes are not cold-start durable."""
        return False

    def _index_lexical(self, doc_id: str, text: str) -> None:
        self._lexical_index.upsert(doc_id, text)

    def _lexical_hits(
        self,
        query_text: str,
        *,
        scope: VectorStoreScope,
        top_k: int,
        metadata_filter: MetadataFilter | None,
        payload_by_id: dict[str, dict[str, Any]],
    ) -> list[VectorStoreHit]:
        allowed = None
        if metadata_filter is not None:
            allowed = set()
            for doc_id, payload in payload_by_id.items():
                match = True
                for key, value in metadata_filter.conditions.items():
                    if payload.get(key) != value:
                        match = False
                        break
                if match:
                    allowed.add(doc_id)

        lexical = self._lexical_index.search(query_text, top_k=top_k, allowed_ids=allowed)
        hits: list[VectorStoreHit] = []
        for rank, (doc_id, score) in enumerate(lexical):
            payload = self._payloads.get(doc_id, payload_by_id.get(doc_id, {}))
            document = self._documents.get(doc_id)
            if document is not None:
                hits.append(
                    VectorStoreHit(
                        vector_id=doc_id,
                        document=document,
                        similarity_score=float(score),
                        rank=rank,
                    )
                )
            else:
                hits.append(
                    native_hit(
                        vector_id=doc_id,
                        content=str(payload.get("text", "")),
                        metadata=payload,
                        similarity_score=float(score),
                        rank=rank,
                        scope=scope,
                    )
                )
        return hits

    def query_hybrid(
        self,
        query_embedding: Sequence[float],
        query_text: str,
        *,
        scope: VectorStoreScope,
        top_k: int,
        metadata_filter: MetadataFilter | None = None,
        include_embeddings: bool = False,
        alpha: float = 0.5,
    ) -> list[VectorStoreHit]:
        """RRF fusion of dense vector search and in-process BM25."""
        prefetch = max(top_k * 3, top_k)
        dense_hits = self.query(
            query_embedding,
            scope=scope,
            top_k=prefetch,
            metadata_filter=metadata_filter,
            include_embeddings=include_embeddings,
        )
        payload_by_id: dict[str, dict[str, Any]] = {h.id: dict(h.metadata or {}, text=h.content) for h in dense_hits}
        for doc_id in list(self._lexical_index._doc_terms.keys()):  # noqa: SLF001
            if doc_id not in payload_by_id:
                p = self._payloads.get(doc_id)
                if p:
                    payload_by_id[doc_id] = dict(p)

        lexical_hits = self._lexical_hits(
            query_text,
            scope=scope,
            top_k=prefetch,
            metadata_filter=metadata_filter,
            payload_by_id=payload_by_id,
        )

        dense_ranked = [h.id for h in dense_hits]
        lexical_ranked = [h.id for h in lexical_hits]
        fused = reciprocal_rank_fusion([dense_ranked, lexical_ranked])

        by_id: dict[str, VectorStoreHit] = {h.id: h for h in dense_hits}
        for h in lexical_hits:
            by_id.setdefault(h.id, h)

        out: list[VectorStoreHit] = []
        for rank, (doc_id, rrf_score) in enumerate(fused[:top_k]):
            hit = by_id.get(doc_id)
            if hit is None:
                continue
            dense_score = hit.similarity_score
            combined = alpha * dense_score + (1.0 - alpha) * rrf_score
            out.append(
                VectorStoreHit(
                    vector_id=hit.vector_id,
                    document=hit.document,
                    similarity_score=float(combined),
                    rank=rank,
                    embedding=hit.embedding,
                )
            )
        return out
