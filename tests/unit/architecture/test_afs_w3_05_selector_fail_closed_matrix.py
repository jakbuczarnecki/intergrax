# © Artur Czarnecki. All rights reserved.

"""AFS-W3-05: unset, empty or unknown vendor/provider selection raises.

Covered selectors: embedding, vector store, notification backend, inbound verifier,
guardrail (single and chained), vision provider (explicit slug and environment) and the
LLM adapter registry, plus ``LabSelectorOptIn``. The vision environment selector keeps a
documented OpenCV default when both variables are unset or empty; that is a recorded
residual and is asserted as such in ``test_afs_w3_05_vision_env_unset_keeps_documented_opencv_default``.
"""

from __future__ import annotations

import os
from collections.abc import Callable

import pytest
from intergrax.core.security.security_configuration import SecurityConfigurationError
from intergrax.integrations.contracts.base import IntegrationConfigurationError, LabSelectorOptIn
from intergrax.integrations.providers.llm_guardrail._factory import (
    create_chained_guardrail_backend,
    create_guardrail_backend,
)
from intergrax.integrations.registry.bootstrap import (
    register_default_integrations,
    reset_default_integrations_state,
)
from intergrax.integrations.registry.catalog import clear_catalog
from intergrax.integrations.registry.profile import IntegrationProfile
from intergrax.llm_adapters.llm_provider_registry import LLMAdapterRegistry
from intergrax.model_inference.registry import VisionProfile, vision_profile_from_env
from intergrax.model_inference.registry.vision_profile import VisionProvider
from intergrax.rag.embedding.contracts.runtime_binding import EmbeddingProviderConfigurationError
from intergrax.rag.embedding.registry.profile import EmbeddingProfile
from intergrax.rag.embedding.runtime.resolver import resolve_embedding_provider_slug
from intergrax.rag.vectorstore.bootstrap.integration_vectorstore import create_vectorstore_from_integration
from intergrax.runtime.interactions.verification.factory import create_inbound_verifier
from intergrax.runtime.notifications.factory import create_notification_adapter

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_SELECTOR_ENV_MARKERS = ("EMBED", "VECTOR", "NOTIF", "INBOUND", "GUARD", "VISION")
_BAD_SLUGS = ["no_such_vendor", "", "   "]


@pytest.fixture(autouse=True)
def _no_ambient_selector_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith("INTERGRAX_") and any(marker in key for marker in _SELECTOR_ENV_MARKERS):
            monkeypatch.delenv(key)
    monkeypatch.delenv("INTERGRAX_VISION_ADAPTER", raising=False)
    clear_catalog()
    reset_default_integrations_state()
    register_default_integrations(preset="full")
    yield
    clear_catalog()
    reset_default_integrations_state()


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


@pytest.mark.parametrize("slug", _BAD_SLUGS)
def test_afs_w3_05_vector_store_unknown_or_empty_slug_raises(slug: str) -> None:
    with pytest.raises(Exception) as excinfo:  # noqa: B017 - catalog, binding and config errors differ
        create_vectorstore_from_integration(profile=IntegrationProfile(vector_store=slug), tenant_id="tenant-a")
    assert not isinstance(excinfo.value, AssertionError)


@pytest.mark.parametrize("slug", ["no_such_vendor", "", "   "])
def test_afs_w3_05_notification_env_unknown_or_empty_raises(slug: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INTERGRAX_NOTIFICATION_BACKEND", slug)
    with pytest.raises(IntegrationConfigurationError):
        create_notification_adapter()


@pytest.mark.parametrize("slug", ["no_such_vendor", "", "   "])
def test_afs_w3_05_inbound_verifier_env_unknown_or_empty_raises(slug: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INTERGRAX_INBOUND_VERIFIER", slug)
    with pytest.raises(SecurityConfigurationError):
        create_inbound_verifier()


@pytest.mark.parametrize("slug", _BAD_SLUGS)
def test_afs_w3_05_guardrail_unknown_or_empty_slug_raises(slug: str) -> None:
    with pytest.raises(IntegrationConfigurationError, match="unknown guardrail slug"):
        create_guardrail_backend(slug)


@pytest.mark.parametrize("empty", ["", "   "])
def test_afs_w3_05_chained_guardrail_empty_slug_raises(empty: str) -> None:
    with pytest.raises(IntegrationConfigurationError, match="unknown guardrail slug"):
        create_chained_guardrail_backend(empty, "llm_guard")


def test_afs_w3_05_chained_guardrail_no_slug_raises() -> None:
    with pytest.raises(ValueError, match="at least one slug"):
        create_chained_guardrail_backend()


@pytest.mark.parametrize("slug", _BAD_SLUGS)
def test_afs_w3_05_vision_profile_unknown_or_empty_slug_raises(slug: str) -> None:
    with pytest.raises(ValueError):
        VisionProfile(provider=slug)


@pytest.mark.parametrize("slug", ["no_such_vendor", "stub"])
def test_afs_w3_05_vision_env_unknown_or_stub_raises(slug: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INTERGRAX_VISION_PROVIDER", slug)
    with pytest.raises((ValueError, IntegrationConfigurationError)):
        vision_profile_from_env()


def test_afs_w3_05_vision_env_unset_keeps_documented_opencv_default() -> None:
    assert vision_profile_from_env().provider is VisionProvider.OPENCV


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


@pytest.mark.parametrize("slug", _BAD_SLUGS)
def test_afs_w3_05_llm_adapter_registry_unknown_or_empty_provider_raises(slug: str) -> None:
    with pytest.raises(ValueError, match="not registered|must not be empty"):
        LLMAdapterRegistry.create(slug)
