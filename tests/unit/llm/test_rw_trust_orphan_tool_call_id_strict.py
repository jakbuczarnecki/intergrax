# © Artur Czarnecki. All rights reserved.

"""T-IGX-051-C A1-3 (EX-D2-07): a tool message must correlate to a preceding assistant call."""

from __future__ import annotations

import pytest
from intergrax.context.formatter import (
    merge_fragment_messages,
    merge_iterative_tool_feedback_messages,
)
from intergrax.llm.messages import ChatMessage

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def _assistant(call_id: str) -> ChatMessage:
    return ChatMessage(
        role="assistant",
        content="",
        tool_calls=[{"id": call_id, "type": "function", "function": {"name": "f", "arguments": "{}"}}],
    )


def _tool(call_id: str) -> ChatMessage:
    return ChatMessage(role="tool", content="result", tool_call_id=call_id)


@pytest.mark.parametrize("merge", [merge_iterative_tool_feedback_messages, merge_fragment_messages])
def test_unmatched_tool_call_id_is_refused(merge) -> None:  # type: ignore[no-untyped-def]
    base = [ChatMessage(role="user", content="q"), _assistant("call-1")]

    with pytest.raises(Exception, match="unmatched tool_call_id"):
        merge(base, [_tool("call-orphan")])


def test_matched_tool_call_id_is_accepted() -> None:
    base = [ChatMessage(role="user", content="q"), _assistant("call-1")]

    merged = merge_iterative_tool_feedback_messages(base, [_tool("call-1")])

    assert [m.role for m in merged] == ["user", "assistant", "tool"]
