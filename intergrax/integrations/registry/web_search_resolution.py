# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Catalog resolution of the web search providers used by the web search pipeline."""

from __future__ import annotations

from collections.abc import Sequence

from intergrax.integrations.contracts.base import IntegrationCategory
from intergrax.integrations.contracts.search_provider import (
    SearchClientIntegration,
    WebSearchProviderSource,
)
from intergrax.integrations.core.slug import SlugInput
from intergrax.integrations.registry.bootstrap import register_default_integrations
from intergrax.integrations.registry.factory import resolve
from intergrax.websearch.providers.base import WebSearchProvider


def resolve_web_search_provider(slug: SlugInput) -> WebSearchProvider:
    """Resolve the web search provider behind a catalog search integration."""
    register_default_integrations()
    value = resolve(IntegrationCategory.SEARCH_PROVIDER, slug=slug)
    client = value.client if isinstance(value, SearchClientIntegration) else None
    if not isinstance(client, WebSearchProviderSource):
        raise TypeError(f"Integration resolved to {type(value).__name__}, expected a web search provider source.")
    provider = client.web_search_provider
    if not isinstance(provider, WebSearchProvider):
        raise TypeError(f"Integration provides {type(provider).__name__}, expected WebSearchProvider.")
    return provider


def resolve_web_search_providers(slugs: Sequence[SlugInput]) -> list[WebSearchProvider]:
    """Resolve an explicit, ordered selection of catalog slugs; every selected provider must build."""
    if not slugs:
        raise ValueError("No web search provider selection: pass at least one catalog slug.")
    return [resolve_web_search_provider(slug) for slug in slugs]
