# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""The LangGraph web search node calls the executor with its real signature."""

from __future__ import annotations

import pytest
from intergrax.websearch.integration.langgraph_nodes import WebSearchNode
from intergrax.websearch.providers.base import WebSearchProvider
from intergrax.websearch.schemas.query_spec import QuerySpec
from intergrax.websearch.schemas.search_hit import SearchHit
from intergrax.websearch.service.websearch_executor import WebSearchExecutor

pytestmark = pytest.mark.unit


class _NoHitProvider(WebSearchProvider):
    name = "no_hit"

    def search(self, spec: QuerySpec) -> list[SearchHit]:
        return []


def test_run_calls_the_executor_with_its_signature() -> None:
    state = WebSearchNode(WebSearchExecutor([_NoHitProvider()])).run({"websearch_query": "q"})

    assert state["websearch_docs"] == []
