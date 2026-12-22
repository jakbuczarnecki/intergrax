"""How many Hugging Face model loads the round-trip qualification performed."""

from __future__ import annotations

from platform_proofs.scenarios.verified_product_identification.integrations.embedding.intergrax_adapter import (  # noqa: E501
    IntergraxEmbeddingBootstrapAdapter,
)


def count_hf_model_loads(embedding_adapter: IntergraxEmbeddingBootstrapAdapter) -> int:
    from intergrax.rag.embedding.providers.hf_embedding_provider import HFEmbeddingProvider

    provider = embedding_adapter.embedding_provider()
    if isinstance(provider, HFEmbeddingProvider):
        return 1 if provider._model is not None else 0  # noqa: SLF001
    return 1
