# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Google CSE search adapter — wraps ``websearch.providers.google_cse_provider``."""

from __future__ import annotations

from collections.abc import Sequence

from intergrax.integrations.contracts.search_hit import SearchHit
from intergrax.integrations.providers.search_provider.google_cse.web_client import GoogleCSEProvider
from intergrax.websearch.schemas.query_spec import QuerySpec


class _GoogleCSESearchProvider:
    """
    Integration-catalog facade over ``GoogleCSEProvider``.

    Implements ``SearchProvider``; exposes ``web_search_provider`` for Tier-0 pipelines
    that still use ``QuerySpec`` (e.g. ``WebSearchExecutor``).
    """

    def __init__(self, provider: GoogleCSEProvider) -> None:
        self._provider = provider

    @property
    def web_search_provider(self) -> GoogleCSEProvider:
        return self._provider

    def search(self, query: str, *, limit: int = 10) -> Sequence[SearchHit]:
        spec = QuerySpec(query=query, top_k=max(1, int(limit)))
        return self._provider.search(spec)
