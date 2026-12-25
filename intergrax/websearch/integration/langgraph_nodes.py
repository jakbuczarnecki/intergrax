# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

"""Optional LangGraph adapter for web search nodes (requires [langgraph-legacy])."""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

try:
    from langgraph.graph.message import add_messages
except ImportError:

    def add_messages(x: Any) -> Any:
        return x


from intergrax.websearch.service.websearch_executor import WebSearchExecutor


class WebSearchState(TypedDict, total=False):
    """
    Minimal state contract for web search nodes.

    Fields:
      messages        : conversation history (LangGraph-compatible)
      user_question   : last user question (fallback for query)
      websearch_query : explicit query string for web search (optional)
      websearch_docs  : serialized web documents (ready for LLM consumption)
    """

    messages: Annotated[list, add_messages]
    user_question: str | None
    websearch_query: str | None
    websearch_docs: list[dict[str, Any]] | None


class WebSearchNode:
    """
    LangGraph-compatible web search node wrapper.

    This class encapsulates:
      - a caller-supplied WebSearchExecutor,
      - sync and async node methods operating on WebSearchState.

    The node does not implement search logic itself. It delegates
    to the provided WebSearchExecutor instance.
    """

    def __init__(self, executor: WebSearchExecutor) -> None:
        """
        Parameters:
          executor: externally configured WebSearchExecutor carrying the provider selection.
        """
        self.executor = executor

    def _extract_query(self, state: WebSearchState) -> str:
        """
        Extracts the search query from the node state.
        Preference order:
          1) websearch_query
          2) user_question
        """
        return (state.get("websearch_query") or state.get("user_question") or "").strip()

    def run(self, state: WebSearchState) -> WebSearchState:
        """
        Synchronous node method - suitable for non-async environments.

        In environments with a running event loop (e.g. Jupyter),
        prefer using 'run_async' directly.
        """
        query = self._extract_query(state)
        if not query:
            state["websearch_docs"] = []
            return state

        docs = self.executor.search_sync(
            query=query,
            top_k=None,  # use executor defaults
            top_n_fetch=None,  # use top_k
            serialize=True,
        )

        state["websearch_docs"] = docs
        return state

    async def run_async(self, state: WebSearchState) -> WebSearchState:
        """
        Async node method - safe to use in environments with an existing
        event loop (Jupyter, async web frameworks, LangGraph runtimes).
        """
        query = self._extract_query(state)
        if not query:
            state["websearch_docs"] = []
            return state

        docs = await self.executor.search_async(
            query=query,
            top_k=None,  # use executor defaults
            top_n_fetch=None,  # use top_k
        )

        state["websearch_docs"] = docs
        return state
