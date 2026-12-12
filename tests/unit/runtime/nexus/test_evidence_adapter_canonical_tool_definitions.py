# © Artur Czarnecki. All rights reserved.

"""The evidence wrapper dispatches canonical tool definitions, sync and streaming."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import pytest
from intergrax.llm.messages import ChatMessage
from intergrax.llm_adapters.contracts.strict_tool_arguments import CanonicalFunctionToolDefinition
from intergrax.llm_adapters.contracts.strict_tool_call_validation import (
    StrictToolContractValidationError,
)
from intergrax.runtime.llm.model_call_runtime_evidence_adapter import (
    ModelCallRuntimeEvidenceAdapter,
)
from intergrax.runtime.nexus.tools.canonical_tool_dispatch import (
    materialize_canonical_tool_definitions_for_llm_dispatch,
)

pytestmark = pytest.mark.unit

_MESSAGES = [ChatMessage(role="user", content="hello")]


def _wire_schema(name: str) -> dict[str, object]:
    return {
        "type": "function",
        "function": {"name": name, "parameters": {"type": "object", "properties": {}}},
    }


class _RecordingAdapter:
    def __init__(self) -> None:
        self.received: list[Sequence[object]] = []

    def generate_with_tools(self, messages: object, tools: Sequence[object], **_: object) -> str:
        self.received.append(tools)
        return "response"

    def stream_with_tools(self, messages: object, tools: Sequence[object], **_: object) -> Iterator[str]:
        self.received.append(tools)
        yield "event"


def _call(adapter: ModelCallRuntimeEvidenceAdapter, streaming: bool, tools: list[object]) -> object:
    if streaming:
        return list(adapter.stream_with_tools(_MESSAGES, tools))
    return adapter.generate_with_tools(_MESSAGES, tools)


@pytest.mark.parametrize("streaming", [False, True])
def test_inner_adapter_receives_canonical_definitions(streaming: bool) -> None:
    inner = _RecordingAdapter()

    _call(ModelCallRuntimeEvidenceAdapter(inner), streaming, [_wire_schema("tool.a")])

    (received,) = inner.received
    assert isinstance(received, tuple)
    assert [type(definition) for definition in received] == [CanonicalFunctionToolDefinition]


@pytest.mark.parametrize("streaming", [False, True])
def test_duplicate_tool_names_are_rejected_before_dispatch(streaming: bool) -> None:
    inner = _RecordingAdapter()

    with pytest.raises(StrictToolContractValidationError):
        _call(
            ModelCallRuntimeEvidenceAdapter(inner),
            streaming,
            [_wire_schema("tool.a"), _wire_schema("tool.a")],
        )

    assert inner.received == []


def _wire_schema_with_properties(properties: object) -> dict[str, object]:
    return {"type": "function", "function": {"name": "tool.a", "parameters": {"properties": properties}}}


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    ("tool", "error"),
    [
        (_wire_schema_with_properties({1: {"type": "string"}}), ValueError),
        (_wire_schema_with_properties({"field": object()}), ValueError),
        ("not-a-mapping", TypeError),
    ],
    ids=["non-string-nested-key", "non-json-value", "non-mapping-tool"],
)
def test_malformed_wire_schemas_are_rejected_before_dispatch(
    streaming: bool, tool: object, error: type[Exception]
) -> None:
    inner = _RecordingAdapter()

    with pytest.raises(error, match=r"tools\[0\]"):
        _call(ModelCallRuntimeEvidenceAdapter(inner), streaming, [tool])
    # The wrapper rejects exactly what the nexus materializer rejects.
    with pytest.raises(error, match=r"tools\[0\]"):
        materialize_canonical_tool_definitions_for_llm_dispatch([tool])

    assert inner.received == []
