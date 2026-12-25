# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Web / enterprise search integration contract (§7.1.2, Phase M.2)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from intergrax.integrations.contracts.search_hit import SearchHit


@runtime_checkable
class SearchProvider(Protocol):
    """
    Provider-agnostic search facade.

    Richer providers may also implement ``intergrax.websearch.providers.base.WebSearchProvider``;
    this contract is the integration-catalog surface for Tier-3 composition.
    """

    def search(self, query: str, *, limit: int = 10) -> Sequence[SearchHit]:
        """Execute search and return ranked hits."""


@runtime_checkable
class SearchClientIntegration(Protocol):
    """A catalog search integration that exposes the client it delegates to."""

    @property
    def client(self) -> object:
        """Return the client bound to the integration, or ``None``."""


@runtime_checkable
class WebSearchProviderSource(Protocol):
    """A search client that also offers the query-spec based web search provider."""

    @property
    def web_search_provider(self) -> object:
        """Return the provider consumed by the web search pipeline."""
