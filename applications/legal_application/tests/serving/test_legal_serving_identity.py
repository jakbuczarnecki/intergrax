# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from dataclasses import replace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException
from intergrax.agents.agent_contract import Agent
from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.contracts.agent_run import AgentRunRequest, AgentRunResult, RequestIdentity
from intergrax.contracts.agent_run_enums import PrincipalType
from intergrax.fastapi_core.auth.context import AuthContext
from intergrax.fastapi_core.context import RequestContext
from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest
from intergrax.runtime.human.persistence_contract import InMemoryHumanDecisionPersistence
from intergrax.runtime.nexus.engine.runtime_context import RuntimeContext
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.task.task import Task, TaskResult, TaskState
from intergrax.runtime.task.task_result_authoritative_exposure_defaults import (
    terminal_task_result_exposure_no_decision_gate,
)
from intergrax.tools.providers.hitl.contracts import HitlSubmitResponseInput
from intergrax.tools.providers.hitl.service import hitl_submit_response
from intergrax.tools.registry.wiring import ToolWiringContext
from testing_support.agent_registry_bootstrap import bootstrap_agent_registry_from_agents
from tests.fixtures.harness_host_task_execution import (
    build_harness_host_task_execution,
)

from legal_application.serving.fastapi_router import (
    DefaultLegalAgentService,
    LegalAgentServingConfig,
)
from legal_application.serving.schemas import LegalChatRequestV1

pytestmark = pytest.mark.unit


class _DummyAgent(Agent):
    async def run(self, request: AgentRunRequest) -> AgentRunResult:
        raise RuntimeError("not used when HostTaskExecution.execute is mocked")

    def get_contract(self) -> AgentContract:
        return AgentContract(
            id="legal-test",
            name="Dummy",
            description="test",
            capabilities=["legal.contract_review"],
        )

    def build_context(self, request: RuntimeRequest) -> RuntimeContext:
        raise RuntimeError("not used when HostTaskExecution.execute is mocked")


def _http_ctx(*, tenant: str, user: str) -> RequestContext:
    return RequestContext(
        request_id="req-id",
        path="/v1/legal/chat",
        method="POST",
        tenant_id=tenant,
        user_id=user,
        auth=None,
    )


def _service(*, identity_source: str) -> DefaultLegalAgentService:
    agent = _DummyAgent()
    registry = bootstrap_agent_registry_from_agents({"legal-test": agent})
    config = LegalAgentServingConfig(
        registry=registry,
        default_agent_id="legal-test",
        host_execution=build_harness_host_task_execution(
            NexusLoop(registry, production_mode=False),
            orchestration_triggers=frozenset(),
        ),
        identity_source=identity_source,  # type: ignore[arg-type]
    )
    return DefaultLegalAgentService(config=config)


@pytest.mark.asyncio
async def test_context_only_accepts_identity_from_request_context() -> None:
    svc = _service(identity_source="context_only")
    body = LegalChatRequestV1(message="ping", session_id="s1")
    task_result = TaskResult(
        authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
        task_id="r1",
        run_id="r1",
        state=TaskState.COMPLETED,
        answer="ok",
    )
    with patch(
        "intergrax.runtime.execution.host_task.HostTaskExecution.execute",
        new_callable=AsyncMock,
        return_value=task_result,
    ) as run_mock:
        out = await svc.run_legal_chat(body, _http_ctx(tenant="ten-a", user="user-a"))

    assert out.answer == "ok"
    run_mock.assert_awaited_once()
    executed_task = run_mock.await_args.args[0]
    assert executed_task.tenant_id == "ten-a"
    assert executed_task.user_id == "user-a"
    assert executed_task.context.capability == "legal.contract_review"


@pytest.mark.asyncio
async def test_context_only_401_when_context_missing_tenant() -> None:
    svc = _service(identity_source="context_only")
    body = LegalChatRequestV1(
        message="ping",
        session_id="s1",
        tenant_id="from-body",
        user_id="user-a",
    )
    ctx = RequestContext(
        request_id="req-id",
        path="/",
        method="POST",
        tenant_id=None,
        user_id="user-a",
        auth=None,
    )
    with pytest.raises(HTTPException) as ei:
        await svc.run_legal_chat(body, ctx)
    assert ei.value.status_code == 401


@pytest.mark.asyncio
async def test_context_only_400_on_tenant_body_mismatch() -> None:
    svc = _service(identity_source="context_only")
    body = LegalChatRequestV1(
        message="ping",
        session_id="s1",
        tenant_id="other-tenant",
        user_id="user-a",
    )
    with pytest.raises(HTTPException) as ei:
        await svc.run_legal_chat(body, _http_ctx(tenant="ten-a", user="user-a"))
    assert ei.value.status_code == 400


async def _executed_task(*, identity_source: str, http_ctx: RequestContext, **body_identity: str) -> Task:
    body = LegalChatRequestV1(message="ping", session_id="s1", **body_identity)
    task_result = TaskResult(
        authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
        task_id="r1",
        run_id="r1",
        state=TaskState.COMPLETED,
        answer="ok",
    )
    with patch(
        "intergrax.runtime.execution.host_task.HostTaskExecution.execute",
        new_callable=AsyncMock,
        return_value=task_result,
    ) as run_mock:
        await _service(identity_source=identity_source).run_legal_chat(body, http_ctx)
    return run_mock.await_args.args[0]


def _authenticated_ctx(*, tenant: str, user: str) -> RequestContext:
    return replace(
        _http_ctx(tenant=tenant, user=user),
        auth=AuthContext(is_authenticated=True, tenant_id=tenant, user_id=user, scopes=()),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("identity_source", ["context_only", "body_or_context"])
async def test_authenticated_request_carries_the_verified_identity(identity_source: str) -> None:
    task = await _executed_task(
        identity_source=identity_source, http_ctx=_authenticated_ctx(tenant="ten-a", user="u-a")
    )

    assert task.canonical_identity == RequestIdentity(
        tenant_id="ten-a", user_id="u-a", principal_type=PrincipalType.SERVICE, auth_subject="u-a"
    )
    assert (task.tenant_id, task.user_id) == ("ten-a", "u-a")


@pytest.mark.asyncio
async def test_unauthenticated_request_carries_no_verified_identity() -> None:
    task = await _executed_task(
        identity_source="body_or_context",
        http_ctx=_http_ctx(tenant="ten-a", user="u-a"),
        tenant_id="from-body",
        user_id="body-user",
    )

    assert task.canonical_identity is None
    assert (task.tenant_id, task.user_id) == ("from-body", "body-user")


@pytest.mark.asyncio
@pytest.mark.parametrize("asserted", [{"tenant_id": "ten-b"}, {"user_id": "u-b"}])
async def test_body_identity_conflicting_with_the_verified_identity_is_refused(asserted: dict[str, str]) -> None:
    with pytest.raises(HTTPException) as refused:
        await _executed_task(
            identity_source="body_or_context", http_ctx=_authenticated_ctx(tenant="ten-a", user="u-a"), **asserted
        )

    assert refused.value.status_code == 400


@pytest.mark.asyncio
async def test_authenticated_key_is_not_a_human_approver() -> None:
    task = await _executed_task(
        identity_source="body_or_context", http_ctx=_authenticated_ctx(tenant="ten-a", user="u-a")
    )
    store = InMemoryHumanDecisionPersistence()
    wiring = ToolWiringContext(
        human_decision_store=store, run_tenant_id=task.tenant_id, run_identity=task.canonical_identity
    )

    out = hitl_submit_response(
        wiring, HitlSubmitResponseInput(tenant_id="ten-a", task_id="task-1", user_id="u-a", verdict="approve")
    )

    assert (out.recorded, out.reason) == (False, "approver_identity_not_human")
    assert store.list_for_task("task-1", "ten-a") == []


def _key_without_user_ctx(*, tenant: str) -> RequestContext:
    return replace(
        _http_ctx(tenant=tenant, user="unused"),
        user_id=None,
        auth=AuthContext(is_authenticated=True, tenant_id=tenant, user_id=None, scopes=()),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("asserted", [{"tenant_id": "ten-b", "user_id": "u-b"}, {"tenant_id": "ten-b"}])
async def test_key_without_user_refuses_a_conflicting_body_tenant(asserted: dict[str, str]) -> None:
    with pytest.raises(HTTPException) as refused:
        await _executed_task(
            identity_source="body_or_context", http_ctx=_key_without_user_ctx(tenant="ten-a"), **asserted
        )

    assert refused.value.status_code == 400


@pytest.mark.asyncio
async def test_key_without_user_takes_an_unverified_user_from_the_body() -> None:
    task = await _executed_task(
        identity_source="body_or_context", http_ctx=_key_without_user_ctx(tenant="ten-a"), user_id="body-user"
    )

    assert (task.tenant_id, task.user_id) == ("ten-a", "body-user")
    assert task.canonical_identity is None


@pytest.mark.asyncio
@pytest.mark.parametrize("user", ["u-a", None])
async def test_authenticated_caller_without_a_tenant_cannot_choose_one_in_the_body(user: str | None) -> None:
    http_ctx = replace(
        _http_ctx(tenant="unused", user="unused"),
        tenant_id=None,
        user_id=user,
        auth=AuthContext(is_authenticated=True, tenant_id=None, user_id=user, scopes=()),
    )

    with pytest.raises(HTTPException) as refused:
        await _executed_task(
            identity_source="body_or_context", http_ctx=http_ctx, tenant_id="ten-b", user_id="body-user"
        )

    assert refused.value.status_code == 403
