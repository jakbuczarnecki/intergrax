# © Artur Czarnecki. All rights reserved.

"""Deterministic stub LLM adapters for fleet migration scaffolds and lab agents."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from intergrax.llm_adapters._shared.adapter_response_builders import build_adapter_response
from intergrax.llm_adapters.base.base_llm_adapter import BaseLLMAdapter
from intergrax.llm_adapters.contracts.adapter_response import LLMAdapterResponse
from intergrax.memory.conversational_memory import ChatMessage

if TYPE_CHECKING:
    from intergrax.agents.authoring.base import IntergraxAgent
    from intergrax.runtime.execution.agent_runtime_context import RuntimeContext
    from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest


class PrefixStubLLMAdapter(BaseLLMAdapter):
    """Returns ``{prefix}: {last_user_message}`` for harness and staging agents."""

    def __init__(self, *, prefix: str, provider: str | None = None, model: str = "stub") -> None:
        super().__init__()
        self.provider = provider or prefix
        self.model = model
        self._prefix = prefix

    @property
    def context_window_tokens(self) -> int:
        return 128_000

    def generate_messages(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        run_id: str | None = None,
    ) -> LLMAdapterResponse:
        _ = temperature, max_tokens, run_id
        for msg in reversed(messages):
            content = msg.content or ""
            if content:
                return build_adapter_response(content=f"{self._prefix}: {content[:200]}")
        return build_adapter_response(content=f"{self._prefix}: (empty)")


class OfflineStubHost:
    """Opt-in offline host wiring for a scaffolded agent: stub model, default reference harness.

    Lets the agent run on a host before a provider is chosen, without host execution types in the
    author's package. Remove it and wire a real LLM adapter before real use.
    """

    def build_context(self: IntergraxAgent, request: RuntimeRequest) -> RuntimeContext:
        from intergrax.agents.reference_harness import default_reference_harness
        from intergrax.runtime.execution.lab_reference_agent_runtime import (
            build_lab_agent_runtime_context,
        )

        return build_lab_agent_runtime_context(
            request=request,
            llm_adapter=PrefixStubLLMAdapter(prefix=self.contract_id),
            harness=default_reference_harness(),
        )
