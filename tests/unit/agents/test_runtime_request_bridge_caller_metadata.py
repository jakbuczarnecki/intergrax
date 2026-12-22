# © Artur Czarnecki. All rights reserved.

"""Caller metadata never decides the identity, host context or run id of an agent run."""

from __future__ import annotations

import pytest
from intergrax.agents.authoring.acp_run import _host_context_from_metadata
from intergrax.agents.authoring.acp_session_host import ACP_HOST_CONTEXT_KEY, ACPSessionHostContext
from intergrax.agents.authoring.runtime_tool_helpers import resolve_request_scope
from intergrax.agents.run_environment import render_namespace_template
from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.execution_identity import mint_run_id, mint_task_id
from intergrax.contracts.runtime_execution_context import RuntimeExecutionContext
from intergrax.runtime.nexus.agents.runtime_request_bridge import runtime_request_to_agent_run
from intergrax.runtime.nexus.context.uaep_assemble import _task_stub_from_request
from intergrax.runtime.task.task import Task
from testing_support.builder import build_runtime_request_for_tests

pytestmark = [pytest.mark.unit, pytest.mark.gate]


class _Contract:
    id = "bridge-agent"


def _request(**metadata: object):
    return build_runtime_request_for_tests(
        seed="caller-metadata",
        agent_id="bridge-agent",
        user_id="caller",
        session_id="sess-1",
        message="hello",
        tenant_id="tenant-a",
        metadata={"acp.session.v1": True, **metadata},
    )


@pytest.mark.parametrize(
    "asserted",
    [
        {"user_id": "victim"},
        {"principal_type": "service"},
        {"principal_type": "not-a-type"},
        {"auth_subject": "caller"},
    ],
)
def test_conflicting_identity_metadata_is_refused(asserted: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="conflicts with canonical RequestIdentity"):
        runtime_request_to_agent_run(_request(**asserted), contract=_Contract())


def test_identity_comes_from_typed_request() -> None:
    run = runtime_request_to_agent_run(
        _request(user_id="caller", principal_type="user"),
        contract=_Contract(),
    )
    assert run.identity == RequestIdentity(tenant_id="tenant-a", user_id="caller")


def test_run_and_task_ids_come_from_typed_request() -> None:
    request = _request(run_id=str(mint_run_id()), task_id=str(mint_task_id()))
    run = runtime_request_to_agent_run(request, contract=_Contract())
    assert run.metadata["run_id"] == request.run_id
    assert run.metadata["task_id"] == request.task_id
    assert run.correlation_id is not None


def test_plain_data_host_context_is_dropped() -> None:
    plain = {"binding": {"memory_scope_override": "org"}}
    run = runtime_request_to_agent_run(
        _request(**{ACP_HOST_CONTEXT_KEY: plain}),
        contract=_Contract(),
    )
    assert ACP_HOST_CONTEXT_KEY not in run.metadata
    assert _host_context_from_metadata({ACP_HOST_CONTEXT_KEY: plain}) is None


def test_typed_host_context_is_kept() -> None:
    host = ACPSessionHostContext()
    run = runtime_request_to_agent_run(
        _request(**{ACP_HOST_CONTEXT_KEY: host}),
        contract=_Contract(),
    )
    assert _host_context_from_metadata(run.metadata) is host


def test_task_runtime_request_overrides_claimed_ids() -> None:
    task = Task(
        tenant_id="tenant-a",
        user_id="caller",
        agent_id="bridge-agent",
        message="x",
        metadata={"run_id": str(mint_run_id()), "task_id": str(mint_task_id())},
    )
    run_id = mint_run_id()
    request = task.to_runtime_request(run_id=run_id)
    assert request.metadata["run_id"] == run_id
    assert request.metadata["task_id"] == task.task_id


def test_context_assembly_uses_typed_user_and_task() -> None:
    request = _request(user_id="victim", task_id=str(mint_task_id()))
    stub = _task_stub_from_request(request)
    assert stub.user_id == "caller"
    assert stub.task_id == request.task_id


def test_tool_scope_does_not_take_user_from_metadata() -> None:
    request = _request(user_id="victim")
    request.user_id = ""
    exec_ctx = RuntimeExecutionContext.model_construct(request=request, metadata={})
    assert resolve_request_scope(exec_ctx)["user_id"] is None


def test_namespace_identity_placeholders_ignore_metadata() -> None:
    rendered = render_namespace_template(
        "{tenant_id}/{org_id}/{user_id}/{agent_id}/{session_id}",
        identity=RequestIdentity(tenant_id="tenant-a", user_id="caller"),
        agent_id="agent-a",
        session_id="sess-1",
        metadata={
            "tenant_id": "t2",
            "org_id": "t2",
            "user_id": "victim",
            "agent_id": "other",
            "session_id": "other",
        },
    )
    assert rendered == "tenant-a/tenant-a/caller/agent-a/sess-1"
