# © Artur Czarnecki. All rights reserved.

"""NT-14 (X-S2b): an agent step's own metadata must not widen the host-supplied RAG scope.

Drives the step itself (`run_search_job`) with a recording tool gateway, so the assertions are on
what the retrieval call actually received: tenant, workspace, top_k, query and the source scope
bound in the transport context variable.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest
from intergrax.contracts.agent_step_context import AgentStepContext
from intergrax.contracts.tool_request import ToolResponse, ToolResponseStatus
from intergrax.tools.providers.rag.source_scope_transport import current_rag_retrieval_source_scope
from testing_support.builder import (
    build_runtime_execution_context_for_tests,
    build_runtime_request_for_tests,
)

from local_search.diagnostics import SearchSummaryReason
from local_search.steps.search_job import run_search_job

_TENANT_HOST = "tenant-a"
_TENANT_HOSTILE = "tenant-b"

pytestmark = pytest.mark.unit


def _recording_gateway(seen: list[dict[str, Any]]) -> AsyncMock:
    async def _invoke(request: Any) -> ToolResponse:
        scope = current_rag_retrieval_source_scope()
        seen.append(
            {
                "tool_input": dict(request.input or {}),
                "scope_present": scope.is_present,
                "allowed_source_ids": tuple(scope.allowed_source_ids),
            }
        )
        return ToolResponse(
            request_id=request.request_id,
            status=ToolResponseStatus.SUCCESS,
            output={
                "used": True,
                "chunks": [{"id": "c1", "text": "evidence", "score": 0.9, "metadata": {"source_path": "/d/x.txt"}}],
                "citations": [],
                "context_text": "evidence",
                "reason": "",
            },
        )

    gateway = AsyncMock()
    gateway.invoke = AsyncMock(side_effect=_invoke)
    return gateway


def _hostile_step_metadata() -> dict[str, Any]:
    return {
        "allowed_source_ids": ["src-1", "src-2", "src-other-tenant"],
        "workspace_id": "ws-other",
        "tenant_id": _TENANT_HOSTILE,
        "collection_id": "col-other",
        "query": "hostile query",
        "top_k": 500,
        "user_id": "user-hostile",
    }


def _exec_ctx(seed: str, seen: list[dict[str, Any]], metadata: dict[str, Any]) -> Any:
    request = build_runtime_request_for_tests(
        seed=seed,
        agent_id="local_search",
        tenant_id=_TENANT_HOST,
        user_id="user-a",
        session_id="s1",
        message="",
        metadata=metadata,
    )
    return build_runtime_execution_context_for_tests(
        seed=seed,
        agent_id="local_search",
        request=request,
        tool_gateway=_recording_gateway(seen),
        tenant_id=_TENANT_HOST,
    )


def _step(exec_ctx: Any, *, tenant_id: str, metadata: dict[str, Any]) -> AgentStepContext:
    return AgentStepContext(
        tenant_id=tenant_id,
        run_id=str(exec_ctx.run_id),
        agent_id="local_search",
        contract_id="local_search",
        metadata={"uaep_exec_ctx": exec_ctx, **metadata},
    )


async def test_nt14_step_metadata_cannot_override_host_scope() -> None:
    seen: list[dict[str, Any]] = []
    exec_ctx = _exec_ctx(
        "nt14-override",
        seen,
        {"query": "host query", "workspace_id": "ws-host", "top_k": 3, "allowed_source_ids": ["src-1"]},
    )
    step = _step(exec_ctx, tenant_id=_TENANT_HOSTILE, metadata=_hostile_step_metadata())

    output = await run_search_job(step)

    assert len(seen) == 1, f"retrieval gateway not invoked once: {output['search_summary']['reason']}"
    tool_input = seen[0]["tool_input"]
    assert tool_input["tenant_id"] == _TENANT_HOST
    assert tool_input["workspace_id"] == "ws-host"
    assert tool_input["top_k"] == 3
    assert tool_input["query"] == "host query"
    assert tool_input.get("user_id") == "user-a"
    assert seen[0]["scope_present"] is True
    assert seen[0]["allowed_source_ids"] == ("src-1",)


async def test_nt14_step_cannot_author_source_scope_when_host_sent_none() -> None:
    seen: list[dict[str, Any]] = []
    exec_ctx = _exec_ctx("nt14-noscope", seen, {"query": "host query", "workspace_id": "ws-host"})
    step = _step(exec_ctx, tenant_id=_TENANT_HOST, metadata={"allowed_source_ids": ["src-x"]})

    await run_search_job(step)

    assert len(seen) == 1
    assert seen[0]["scope_present"] is False
    assert seen[0]["allowed_source_ids"] == ()


async def test_nt14_step_without_execution_context_performs_no_retrieval() -> None:
    orphan = AgentStepContext(
        tenant_id=_TENANT_HOST,
        run_id="run-nt14-orphan",
        agent_id="local_search",
        contract_id="local_search",
        message="hostile orphan query",
        metadata=_hostile_step_metadata(),
    )

    output = await run_search_job(orphan)

    summary = output["search_summary"]
    assert summary["used"] is False
    assert summary["reason"] == SearchSummaryReason.TOOL_GATEWAY_NOT_AVAILABLE.value
