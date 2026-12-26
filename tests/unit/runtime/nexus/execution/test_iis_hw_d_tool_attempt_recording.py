# © Artur Czarnecki. All rights reserved.

"""IIS-W3-06: declarative tool calls of a node leave digests for non-progress detection."""

from __future__ import annotations

import pytest
from intergrax.contracts.declarative_tool_invoke_result import DeclarativeToolInvokeResult
from intergrax.knowledge.contracts.validation import JsonObject
from intergrax.runtime.nexus.execution.execution_graph import ExecutionNode
from intergrax.runtime.nexus.execution.graph_executor import (
    TOOL_ATTEMPT_FACTS_NODE_KEY,
    _record_tool_attempts,
)

pytestmark = pytest.mark.unit


class _Invoker:
    def __init__(self, status: str) -> None:
        self._status = status

    async def invoke(
        self,
        *,
        tenant_id: str,
        run_id: str,
        task_id: str,
        agent_id: str,
        tool_id: str,
        args: JsonObject,
        idempotency_key: str | None,
    ) -> DeclarativeToolInvokeResult:
        return DeclarativeToolInvokeResult(status=self._status, output={"answer": "secret-value"})


async def _call(status: str) -> dict[str, object]:
    node = ExecutionNode(node_id="n1")
    invoker = _record_tool_attempts(_Invoker(status), node)
    assert invoker is not None
    await invoker.invoke(
        tenant_id="t",
        run_id="r",
        task_id="k",
        agent_id="a",
        tool_id="search",
        args={"query": "secret-query"},
        idempotency_key=None,
    )
    return node.metadata[TOOL_ATTEMPT_FACTS_NODE_KEY][0]


@pytest.mark.asyncio
async def test_successful_call_records_digests_only() -> None:
    fact = await _call("success")

    assert fact["operation"] == "search"
    assert str(fact["arguments_digest"]).startswith("sha256:")
    assert str(fact["evidence_digest"]).startswith("sha256:")
    assert "secret" not in str(fact)


@pytest.mark.asyncio
async def test_failed_call_yields_no_evidence() -> None:
    assert (await _call("failed"))["evidence_digest"] is None


def test_missing_invoker_stays_missing() -> None:
    assert _record_tool_attempts(None, ExecutionNode(node_id="n1")) is None
