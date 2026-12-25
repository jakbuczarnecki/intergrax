# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Catalog resolution of the web search providers used by the web search pipeline."""

from __future__ import annotations

from intergrax.integrations.contracts.base import IntegrationCategory
from intergrax.integrations.contracts.search_provider import (
    SearchClientIntegration,
    WebSearchProviderSource,
)
from intergrax.integrations.core.slug import SlugInput
from intergrax.integrations.registry.bootstrap import register_default_integrations
from intergrax.integrations.registry.factory import resolve
from intergrax.websearch.providers.base import WebSearchProvider

_DEFAULT_PRIMARY_SLUG = "google_cse"
_DEFAULT_SECONDARY_SLUG = "bing"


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


def resolve_default_web_search_providers(
    *,
    enable_google_cse: bool,
    enable_bing_web: bool,
) -> list[WebSearchProvider]:
    """Resolve the enabled default providers in order, leaving out those that cannot be built."""
    providers: list[WebSearchProvider] = []
    for enabled, slug in (
        (enable_google_cse, _DEFAULT_PRIMARY_SLUG),
        (enable_bing_web, _DEFAULT_SECONDARY_SLUG),
    ):
        if not enabled:
            continue
        try:
            providers.append(resolve_web_search_provider(slug))
        except Exception:
            # Missing configuration or init error; skip.
            pass
    return providers
