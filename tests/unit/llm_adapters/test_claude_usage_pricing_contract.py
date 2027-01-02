# © Artur Czarnecki. All rights reserved.

"""Contract of the real Claude adapter: recorded usage prices on the product price table.

The adapter talks to an in-process transport. The ``anthropic`` SDK is optional, so the test skips without it.
"""

from __future__ import annotations

import pytest
from intergrax.runtime.execution.budget.owner_accounting_factory import (
    PRODUCT_PRICE_TABLE_DIGEST,
    PRODUCT_PRICE_TABLE_PATH,
)
from intergrax.runtime.execution.budget.price_table import load_price_table

pytestmark = pytest.mark.unit


def test_usage_recorded_by_the_claude_adapter_prices_on_the_product_table() -> None:
    anthropic = pytest.importorskip("anthropic")
    httpx = pytest.importorskip("httpx")
    from intergrax.llm.messages import ChatMessage
    from intergrax.llm_adapters.providers.claude_adapter import ClaudeChatAdapter

    model_id = "claude-haiku-4-5-20251001"

    def reply(request: object) -> object:
        return httpx.Response(
            200,
            json={
                "id": "msg-1",
                "type": "message",
                "role": "assistant",
                "model": model_id,
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1000, "output_tokens": 1000},
            },
        )

    # In-process transport: no network and no real key.
    client = anthropic.Anthropic(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(reply)))
    adapter = ClaudeChatAdapter(client=client, model=model_id)

    response = adapter.generate_messages(
        [ChatMessage(role="user", content="q")], temperature=0.0, max_tokens=64, run_id="run-1"
    )

    assert (response.provider, response.model, response.served_model) == ("claude", model_id, model_id)
    assert adapter.usage.get_run_route_usage("run-1") == {("claude", model_id): (1000, 1000)}
    prices = load_price_table(PRODUCT_PRICE_TABLE_PATH, expected_digest=PRODUCT_PRICE_TABLE_DIGEST)
    price = prices.price_for(model_id, response.provider or "")
    assert price is not None and (price.input_per_1k, price.output_per_1k) == (0.001, 0.005)
