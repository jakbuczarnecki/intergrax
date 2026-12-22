# © Artur Czarnecki. All rights reserved.

"""Retrieval poisoning defense wiring for the RAG execution path (Phase V-REM-SEC.2)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from intergrax.runtime.architecture.retrieval_security import (
    RetrievalDocumentSignal,
    RetrievalPoisoningInputChunk,
    RetrievalTrustLevel,
    evaluate_retrieval_poisoning,
)

# Proposed, pending Operator decision: trust is set by ingest or source governance, never by relevance.
SOURCE_TRUST_METADATA_KEY = "source_trust_score"


def _source_trust_score(metadata: Mapping[str, object]) -> float | None:
    """Return the explicit trust signal; a present but unusable value is read as no trust."""
    if SOURCE_TRUST_METADATA_KEY not in metadata:
        return None
    value = metadata[SOURCE_TRUST_METADATA_KEY]
    if isinstance(value, bool) or not isinstance(value, int | float):
        return 0.0
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        return 0.0
    return float(value)


def filter_retrieved_chunks_for_poisoning(
    chunks: Sequence[RetrievalPoisoningInputChunk],
    *,
    quarantine_threshold: float = 0.40,
    review_threshold: float = 0.70,
) -> tuple[list[RetrievalPoisoningInputChunk], list[str]]:
    """Drop quarantined chunks and return manual-review warnings."""
    if not chunks:
        return [], []

    signals: list[RetrievalDocumentSignal] = []
    for chunk in chunks:
        signals.append(
            RetrievalDocumentSignal(
                document_id=chunk.id,
                trust_score=_source_trust_score(chunk.metadata),
                source_ref=chunk.source_ref,
            )
        )

    report = evaluate_retrieval_poisoning(
        signals=signals,
        quarantine_threshold=quarantine_threshold,
        review_threshold=review_threshold,
    )
    quarantined_ids = {
        decision.document_id for decision in report.decisions if decision.trust_level == RetrievalTrustLevel.QUARANTINED
    }
    filtered = [chunk for chunk in chunks if chunk.id not in quarantined_ids]
    warnings = [
        f"{decision.document_id}: {', '.join(decision.reasons)}"
        for decision in report.decisions
        if decision.trust_level == RetrievalTrustLevel.REVIEW
    ]
    return filtered, warnings
