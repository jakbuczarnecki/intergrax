# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from collections.abc import Sequence
from unittest.mock import MagicMock, patch

import pytest
from intergrax.llm.messages import ChatMessage
from intergrax.llm_adapters._shared.adapter_response_builders import (
    build_adapter_response,
    final_stream_event,
    partial_stream_event,
)
from intergrax.llm_adapters._shared.conformance import (
    assert_generate_messages_returns_response,
    assert_supports_streaming,
    assert_supports_tools_contract,
    assert_usage_tracking,
)
from intergrax.llm_adapters.base.base_llm_adapter import BaseLLMAdapter
from intergrax.llm_adapters.contracts.adapter_response import LLMAdapterResponse

# The two adapters import their vendor SDKs at module level: skip, instead of a collection error,
# when the optional extras are not installed (``llm-anthropic`` / ``llm-openai``).
pytest.importorskip("anthropic", reason="requires the llm-anthropic extra")
pytest.importorskip("openai", reason="requires the llm-openai extra")

from intergrax.llm_adapters.providers.claude_adapter import ClaudeChatAdapter
from intergrax.llm_adapters.providers.openai_responses_adapter import OpenAIChatResponsesAdapter

pytestmark = pytest.mark.unit


class _StubAdapter(BaseLLMAdapter):
    provider = "stub"
    model = "stub"

    def __init__(self) -> None:
        super().__init__()

    @property
    def context_window_tokens(self) -> int:
        return 4096

    def generate_messages(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        run_id: str | None = None,
    ) -> LLMAdapterResponse:
        call = self.usage.begin_call(run_id=run_id)
        self.usage.end_call(call, input_tokens=1, output_tokens=1, success=True)
        return build_adapter_response(content="ok")

    def stream_messages(self, messages, **kwargs):
        yield partial_stream_event(delta_content="a")
        yield partial_stream_event(delta_content="b")
        yield final_stream_event(response=build_adapter_response(content="ab"))

    def supports_streaming(self) -> bool:
        return True

    def supports_tools(self) -> bool:
        return True

    def generate_with_tools(self, messages, tools_schema, **kwargs) -> LLMAdapterResponse:
        return build_adapter_response(content="x", tool_calls=())


def test_stub_adapter_conformance_suite() -> None:
    adapter = _StubAdapter()
    assert_generate_messages_returns_response(adapter)
    assert_supports_streaming(adapter)
    assert_supports_tools_contract(adapter)
    assert_usage_tracking(adapter)


def test_openai_conformance_with_mock() -> None:
    client = MagicMock()
    usage = MagicMock(input_tokens=3, output_tokens=2)
    response = MagicMock()
    response.usage = usage
    response.output_text = "hello"
    response.output = []
    client.responses.create.return_value = response

    adapter = OpenAIChatResponsesAdapter(client=client, model="gpt-4o-mini")
    assert_generate_messages_returns_response(adapter)
    assert_supports_tools_contract(adapter)


def test_claude_conformance_with_mock() -> None:
    client = MagicMock()
    block = MagicMock(type="text", text="hi")
    response = MagicMock(content=[block], usage=MagicMock(input_tokens=1, output_tokens=1))
    client.messages.create.return_value = response

    with patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test"}, clear=False):
        adapter = ClaudeChatAdapter(client=client, model="claude-3-5-sonnet-latest")
    assert_generate_messages_returns_response(adapter)
