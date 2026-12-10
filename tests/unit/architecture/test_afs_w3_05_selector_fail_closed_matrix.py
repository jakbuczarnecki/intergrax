# © Artur Czarnecki. All rights reserved.

"""AFS-W3-05: unknown, empty or unset vendor/provider selection raises on every FC-3 selector."""

from __future__ import annotations

import os
from collections.abc import Callable

import pytest
from intergrax.core.security.security_configuration import SecurityConfigurationError
from intergrax.integrations.contracts.base import IntegrationConfigurationError, LabSelectorOptIn
from intergrax.integrations.providers.llm_guardrail._factory import create_guardrail_backend
from intergrax.llm_adapters.llm_provider_registry import LLMAdapterRegistry
from intergrax.rag.embedding.contracts.runtime_binding import EmbeddingProviderConfigurationError
from intergrax.rag.embedding.registry.profile import EmbeddingProfile
from intergrax.rag.embedding.runtime.resolver import resolve_embedding_provider_slug
from intergrax.rag.vectorstore.bootstrap.integration_vectorstore import create_vectorstore_from_integration
from intergrax.runtime.interactions.verification.factory import create_inbound_verifier
from intergrax.runtime.notifications.factory import create_notification_adapter

pytestmark = pytest.mark.unit

_SELECTOR_ENV_MARKERS = ("EMBED", "VECTOR", "NOTIF", "INBOUND", "GUARD")


@pytest.fixture(autouse=True)
def _no_ambient_selector_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith("INTERGRAX_") and any(marker in key for marker in _SELECTOR_ENV_MARKERS):
            monkeypatch.delenv(key)


@pytest.mark.parametrize(
    ("call", "error_type"),
    [
        (resolve_embedding_provider_slug, EmbeddingProviderConfigurationError),
        (create_vectorstore_from_integration, IntegrationConfigurationError),
        (create_notification_adapter, IntegrationConfigurationError),
        (create_inbound_verifier, SecurityConfigurationError),
    ],
    ids=["embedding", "vector_store", "notification", "inbound_verifier"],
)
def test_afs_w3_05_unset_selector_raises_without_lab_opt_in(
    call: Callable[[], object], error_type: type[Exception]
) -> None:
    with pytest.raises(error_type):
        call()


@pytest.mark.parametrize("slug", ["no_such_vendor", "", "   "])
def test_afs_w3_05_guardrail_unknown_or_empty_slug_raises(slug: str) -> None:
    with pytest.raises(IntegrationConfigurationError, match="unknown guardrail slug"):
        create_guardrail_backend(slug)


@pytest.mark.parametrize("slug", ["", "   "])
def test_afs_w3_05_lab_opt_in_rejects_empty_selector(slug: str) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        LabSelectorOptIn(selector=slug, reason="AFS-W3-05 empty selector refused")


def test_afs_w3_05_embedding_unknown_slug_raises() -> None:
    with pytest.raises(ValueError, match="unknown embedding provider slug"):
        resolve_embedding_provider_slug(provider_id="no_such_vendor")


def test_afs_w3_05_embedding_empty_profile_provider_raises() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        EmbeddingProfile(provider="")


@pytest.mark.parametrize("slug", ["no_such_vendor", "", "   "])
def test_afs_w3_05_llm_adapter_registry_unknown_or_empty_provider_raises(slug: str) -> None:
    with pytest.raises(ValueError, match="not registered|must not be empty"):
        LLMAdapterRegistry.create(slug)
