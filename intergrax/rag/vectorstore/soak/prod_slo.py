# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Vector-store production SLO soak contract (M-RAG.30)."""

from __future__ import annotations

import importlib
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from intergrax.integrations.contracts.base import IntegrationStatus
from intergrax.knowledge.contracts import KnowledgeDocument
from intergrax.rag.vectorstore.contracts.native_vectorstore import (
    MetadataFilter,
    VectorStoreRecord,
    VectorStoreScope,
)
from intergrax.rag.vectorstore.contracts.vector_store import VectorStore
from intergrax.utils import attribute_access

STABLE_PROD_SLO_SLUGS: tuple[str, ...] = (
    "qdrant",
    "pgvector",
    "chroma",
)

BETA_PROMOTION_CANDIDATE_SLUGS: tuple[str, ...] = ("pinecone", "milvus", "vespa")

_SLUG_MANIFEST_MODULE = "intergrax.integrations.providers.vector_store.{slug}.manifest"


@runtime_checkable
class _AcceptsRecords(Protocol):
    """Write capability a factory result must declare to be soaked (VectorStore or integration facade)."""

    def add_records(
        self,
        records: Sequence[VectorStoreRecord],
        *,
        scope: VectorStoreScope,
    ) -> Sequence[str] | None: ...


@dataclass(frozen=True)
class SoakConfig:
    """Harness soak scenario for vector-store lifecycle + query SLO."""

    document_count: int = 50
    query_rounds: int = 5
    top_k: int = 5
    embedding_dim: int = 8
    max_p95_query_ms: float = 2_000.0


@dataclass(frozen=True)
class SoakResult:
    passed: bool
    slug: str = ""
    documents_indexed: int = 0
    queries_executed: int = 0
    p95_query_ms: float = 0.0
    reason: str = ""


def manifest_status_for_slug(slug: str) -> IntegrationStatus:
    module = importlib.import_module(_SLUG_MANIFEST_MODULE.format(slug=slug))
    manifest = module.MANIFEST
    return manifest.status


def _docs(count: int, *, tenant_id: str) -> list[KnowledgeDocument]:
    return [
        KnowledgeDocument.model_validate(
            {
                "schema_version": 1,
                "identity": {
                    "document_id": f"soak-doc-{i}",
                    "root_document_id": f"soak-doc-{i}",
                },
                "scope": {"tenant_id": tenant_id},
                "content": f"soak_doc_{i}",
                "metadata": {"group": i % 3, "batch": "soak"},
                "provenance": {
                    "source_kind": "vectorstore-soak",
                    "source_id": f"soak-doc-{i}",
                },
            }
        )
        for i in range(count)
    ]


def _embeddings(count: int, dim: int) -> list[list[float]]:
    return [[float((i + j) % 7) for j in range(dim)] for i in range(count)]


def _p95(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    index = max(0, min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1)))))
    return ordered[index]


def run_vectorstore_soak(
    store: VectorStore,
    *,
    config: SoakConfig | None = None,
    slug: str = "",
) -> SoakResult:
    """
    Execute ingest → query → metadata filter → delete soak on any ``VectorStore``.

    Used by gate unit tests (in-memory harness) and integration probes for stable backends.
    """
    cfg = config or SoakConfig()
    if cfg.query_rounds < 1:
        return SoakResult(passed=False, slug=slug, reason="not_run:no_query_rounds")
    bound_store: object = store
    while (inner := attribute_access.optional(bound_store, "rag_store", None)) is not None:
        bound_store = inner
    bound_cfg = attribute_access.optional(bound_store, "cfg", None)
    tenant_id = str(
        attribute_access.optional(bound_store, "_tenant_id", None)
        or attribute_access.optional(bound_cfg, "tenant_id", None)
        or "soak"
    )
    scope = VectorStoreScope(tenant_id=tenant_id)
    docs = _docs(cfg.document_count, tenant_id=tenant_id)
    embs = _embeddings(cfg.document_count, cfg.embedding_dim)
    records = [
        VectorStoreRecord(
            document=document,
            embedding=embedding,
            vector_id=document.identity.document_id,
        )
        for document, embedding in zip(docs, embs)
    ]

    try:
        store.add_records(records, scope=scope)
    except Exception as exc:
        return SoakResult(passed=False, slug=slug, reason=f"ingest_failed:{exc}")

    try:
        indexed = store.count(scope=scope)
    except Exception as exc:
        return SoakResult(passed=False, slug=slug, reason=f"count_failed:{exc}")

    if indexed != cfg.document_count:
        return SoakResult(
            passed=False,
            slug=slug,
            documents_indexed=indexed,
            reason=f"count_mismatch:{indexed}!={cfg.document_count}",
        )

    latencies_ms: list[float] = []
    queries_executed = 0

    try:
        for round_idx in range(cfg.query_rounds):
            query_vec = embs[round_idx % len(embs)]
            started = time.perf_counter()
            hits = store.query(
                query_embedding=query_vec,
                scope=scope,
                top_k=cfg.top_k,
                include_embeddings=False,
            )
            elapsed_ms = (time.perf_counter() - started) * 1_000.0
            latencies_ms.append(elapsed_ms)
            queries_executed += 1

            if len(hits) == 0:
                return SoakResult(
                    passed=False,
                    slug=slug,
                    documents_indexed=indexed,
                    queries_executed=queries_executed,
                    reason="empty_query_hits",
                )

            for rank, hit in enumerate(hits):
                if hit.rank != rank:
                    return SoakResult(
                        passed=False,
                        slug=slug,
                        documents_indexed=indexed,
                        queries_executed=queries_executed,
                        reason=f"rank_mismatch:{hit.rank}!={rank}",
                    )
                if hit.similarity_score < -1e-6 or hit.similarity_score > 1.0 + 1e-6:
                    return SoakResult(
                        passed=False,
                        slug=slug,
                        documents_indexed=indexed,
                        queries_executed=queries_executed,
                        reason=f"score_out_of_range:{hit.similarity_score}",
                    )

        filtered = store.query(
            query_embedding=embs[0],
            scope=scope,
            top_k=cfg.document_count,
            metadata_filter=MetadataFilter(conditions={"group": 1}),
        )
        if not filtered or any(hit.metadata.get("group") != 1 for hit in filtered):
            return SoakResult(
                passed=False,
                slug=slug,
                documents_indexed=indexed,
                queries_executed=queries_executed,
                reason="metadata_filter_failed",
            )

        probe = store.query(query_embedding=embs[0], scope=scope, top_k=1)
        store.delete([probe[0].id], scope=scope)
        if store.count(scope=scope) != indexed - 1:
            return SoakResult(
                passed=False,
                slug=slug,
                documents_indexed=indexed,
                queries_executed=queries_executed,
                reason="delete_count_mismatch",
            )
    except Exception as exc:
        return SoakResult(
            passed=False,
            slug=slug,
            documents_indexed=indexed,
            queries_executed=queries_executed,
            reason=f"query_failed:{exc}",
        )

    p95_ms = _p95(latencies_ms)
    if p95_ms > cfg.max_p95_query_ms:
        return SoakResult(
            passed=False,
            slug=slug,
            documents_indexed=indexed,
            queries_executed=queries_executed,
            p95_query_ms=p95_ms,
            reason=f"slo_latency_exceeded:p95={p95_ms:.2f}>{cfg.max_p95_query_ms}",
        )

    return SoakResult(
        passed=True,
        slug=slug,
        documents_indexed=indexed,
        queries_executed=queries_executed,
        p95_query_ms=p95_ms,
        reason="ok",
    )


@dataclass(frozen=True)
class BetaPromotionReadiness:
    slug: str
    ready: bool
    harness_soak_passed: bool
    manifest_beta: bool
    reason: str = ""


def evaluate_beta_promotion_readiness(
    slug: str,
    *,
    factory: object,
    config: SoakConfig | None = None,
) -> BetaPromotionReadiness:
    """
    Harness-side beta→stable promotion gate (M-RAG.64).

    ``ready`` is True when the slug is a beta candidate, manifest status is beta,
    and ``run_beta_adapter_soak`` passes. Ops still performs live soak before
    manifest promotion in Integration catalog.
    """
    if slug not in BETA_PROMOTION_CANDIDATE_SLUGS:
        return BetaPromotionReadiness(
            slug=slug,
            ready=False,
            harness_soak_passed=False,
            manifest_beta=False,
            reason="not_beta_candidate",
        )

    status = manifest_status_for_slug(slug)
    if status != IntegrationStatus.BETA:
        return BetaPromotionReadiness(
            slug=slug,
            ready=False,
            harness_soak_passed=False,
            manifest_beta=False,
            reason=f"manifest_not_beta:{status.value}",
        )

    soak = run_beta_adapter_soak(factory, slug=slug, config=config)
    if not soak.passed:
        return BetaPromotionReadiness(
            slug=slug,
            ready=False,
            harness_soak_passed=False,
            manifest_beta=True,
            reason=f"harness_soak_failed:{soak.reason}",
        )

    return BetaPromotionReadiness(
        slug=slug,
        ready=True,
        harness_soak_passed=True,
        manifest_beta=True,
        reason="harness_ready_pending_ops_live_soak",
    )


def unique_soak_collection(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def run_beta_adapter_soak(
    factory: object,
    *,
    slug: str,
    config: SoakConfig | None = None,
) -> SoakResult:
    """
    Run soak through a beta catalog factory with injected in-memory ``VectorStore``.

    Validates adapter delegation without requiring live vendor infrastructure.
    Fails closed with a ``not_run:*`` reason when the factory yields no adapter to soak.
    """
    from intergrax.integrations.providers.vector_store.inmemory.bundle import (
        create_inmemory_vector_store,
    )

    harness_store = create_inmemory_vector_store(tenant_id=f"beta-soak-{slug}")
    try:
        store = factory(store=harness_store)  # type: ignore[operator]
    except Exception as exc:
        return SoakResult(passed=False, slug=slug, reason=f"not_run:factory_failed:{exc!r}")
    if store is harness_store:
        return SoakResult(passed=False, slug=slug, reason="not_run:factory_returned_harness_store")
    if not isinstance(store, _AcceptsRecords):
        return SoakResult(
            passed=False,
            slug=slug,
            reason=f"not_run:not_a_vector_store:{type(store).__name__}",
        )
    return run_vectorstore_soak(store, config=config, slug=slug)
