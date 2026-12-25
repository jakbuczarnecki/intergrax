# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""The LangGraph web search node calls the executor with its real signature."""

from __future__ import annotations

import pytest
from intergrax.websearch.integration.langgraph_nodes import WebSearchNode
from intergrax.websearch.providers.base import WebSearchProvider
from intergrax.websearch.schemas.page_content import PageContent
from intergrax.websearch.schemas.query_spec import QuerySpec
from intergrax.websearch.schemas.search_hit import SearchHit
from intergrax.websearch.schemas.web_document import WebDocument
from intergrax.websearch.service.websearch_executor import WebSearchExecutor

pytestmark = pytest.mark.unit


class _NoHitProvider(WebSearchProvider):
    name = "no_hit"

    def search(self, spec: QuerySpec) -> list[SearchHit]:
        return []


def test_run_calls_the_executor_with_its_signature() -> None:
    state = WebSearchNode(WebSearchExecutor([_NoHitProvider()])).run({"websearch_query": "q"})

    assert state["websearch_docs"] == []


def test_run_serializes_a_returned_document(monkeypatch: pytest.MonkeyPatch) -> None:
    hit = SearchHit(
        provider="no_hit",
        query_issued="q",
        rank=1,
        title="t",
        url="https://example.com:8443/page",
    )
    page = PageContent(
        final_url=hit.url,
        status_code=200,
        html=None,
        text="body",
        title=None,
        description=None,
        lang=None,
    )
    executor = WebSearchExecutor([_NoHitProvider()])

    async def _one_document(spec: QuerySpec, top_n_fetch: int | None = None) -> list[WebDocument]:
        return [WebDocument(hit=hit, page=page)]

    monkeypatch.setattr(executor.pipeline, "run", _one_document)

    state = WebSearchNode(executor).run({"websearch_query": "q"})

    assert [doc.domain for doc in state["websearch_docs"]] == ["example.com:8443"]
