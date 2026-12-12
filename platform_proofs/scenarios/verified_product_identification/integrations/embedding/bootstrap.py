"""Embedding integration bootstrap helpers for VPI proof runs."""

from __future__ import annotations

from intergrax.integrations.contracts.base import IntegrationCategory
from intergrax.integrations.providers.embedding_provider.hf.register import (
    register_hf_embedding_provider_integration,
)
from intergrax.integrations.providers.embedding_provider.llama_cpp.register import (
    register_llama_cpp_embedding_provider_integration,
)
from intergrax.integrations.providers.embedding_provider.ollama.register import (
    register_ollama_embedding_provider_integration,
)
from intergrax.integrations.providers.embedding_provider.openai.register import (
    register_openai_embedding_provider_integration,
)
from intergrax.integrations.providers.embedding_provider.register_all import EMBEDDING_PROVIDER_SLUGS
from intergrax.integrations.providers.embedding_provider.vllm.register import (
    register_vllm_embedding_provider_integration,
)
from intergrax.integrations.providers.managed_retrieval.openai.register import (
    register_openai_managed_retrieval_integration,
)
from intergrax.integrations.providers.model_serving_runtime.ollama.register import (
    register_ollama_integration,
)
from intergrax.integrations.registry.bootstrap import register_default_integrations
from intergrax.integrations.registry.catalog import list_slugs


def ensure_embedding_provider_integrations_registered() -> None:
    """Register the first-party embedding provider rows the scenario configuration can select."""
    registered = set(list_slugs(category=IntegrationCategory.EMBEDDING_PROVIDER))
    if set(EMBEDDING_PROVIDER_SLUGS) <= registered:
        return
    if not list_slugs():
        # Single rows registered here would make a later full default bootstrap fail on a
        # duplicate slug, so an empty catalog gets that bootstrap itself, which is idempotent.
        register_default_integrations(preset="full", override=True)
        return
    # The openai and ollama slugs have one catalog row each, owned outside the embedding category;
    # the embedding registration augments that row, so the owning row must exist first.
    if "openai" not in registered:
        if "openai" not in list_slugs():
            register_openai_managed_retrieval_integration()
        register_openai_embedding_provider_integration()
    if "ollama" not in registered:
        if "ollama" not in list_slugs():
            register_ollama_integration()
        register_ollama_embedding_provider_integration()
    if "hf" not in registered:
        register_hf_embedding_provider_integration()
    if "vllm" not in registered:
        register_vllm_embedding_provider_integration()
    if "llama_cpp" not in registered:
        register_llama_cpp_embedding_provider_integration()
