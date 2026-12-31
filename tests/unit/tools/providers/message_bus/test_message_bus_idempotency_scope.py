# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""IIS W8-04: a model's enqueue idempotency key is confined to the run user and task name."""

from __future__ import annotations

from dataclasses import replace

import pytest
from intergrax.applications._shared.policy_wiring import wire_policy_bundle
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile, PolicyRulesProfile
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.queueing.contracts.task_queue import TaskExecutionIdentity, TaskHandle, TaskRequest
from intergrax.queueing.providers.document_store.document_store_task_queue import DocumentStoreTaskQueue
from intergrax.runtime.governance.active_governed_execution_task import (
    bind_governed_execution_task,
    reset_governed_execution_task,
)
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.runtime.nexus.tools.registry_tool_executor import RegistryToolExecutor
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.providers.message_bus.bundle import register_message_bus_tools
from intergrax.tools.providers.message_bus.contracts import MessageBusEnqueueInput
from intergrax.tools.providers.message_bus.service import message_bus_enqueue
from intergrax.tools.registry.runtime import ToolRegistry
from intergrax.tools.registry.wiring import ToolWiringContext
from testing_support.builder import (
    build_runtime_state_for_tests,
    build_task_for_tests,
    canonical_governed_execution_scope,
)

pytestmark = pytest.mark.unit

_TENANT = "test-tenant"
_TOOL_ID = "message_bus.enqueue"


class _RecordingBus:
    def __init__(self) -> None:
        self.requests: list[TaskRequest] = []

    def enqueue(self, request: TaskRequest) -> TaskHandle:
        self.requests.append(request)
        return TaskHandle(task_id="task-1", provider="fake", tenant_id=request.tenant_id)


def _params(key: str | None, *, task_name: str = "report") -> MessageBusEnqueueInput:
    return MessageBusEnqueueInput(
        tenant_id=_TENANT,
        run_id="run-1",
        task_name=task_name,
        payload_base64="eA==",
        idempotency_key=key,
    )


def _enqueue(bus: object, params: MessageBusEnqueueInput, *, user_id: str, run: str) -> str:
    """One enqueue of ``user_id`` through the runtime tool invoker."""
    registry = ToolRegistry()
    register_message_bus_tools(registry, ToolWiringContext(message_bus=bus))
    invoker = RuntimeToolInvoker(registry=registry, executor=RegistryToolExecutor(registry))
    state = build_runtime_state_for_tests(run_id=run)
    policy = ApplicationEnvironmentProfile.lab_defaults(profile_id="bus-scope-test").model_copy(
        update={
            "policy_rules": PolicyRulesProfile(
                inline_rules=[
                    {
                        "rule_id": "enqueue.allow",
                        "handler_id": "deny_tool",
                        "resource_kind": "tool",
                        "resource_id": _TOOL_ID,
                        "action": "allow",
                    }
                ],
                policy_enforcement_mode="enforce",
            ),
        },
    )
    cfg = replace(state.context.config, policy_bundle=wire_policy_bundle(policy))
    state = replace(state, context=replace(state.context, config=cfg))
    request = ToolExecutionRequest(run_id=run, step_id="step-1", tool_id=_TOOL_ID, input=params)
    token = bind_governed_execution_task(build_task_for_tests(tenant_id=_TENANT, user_id=user_id))
    try:
        with canonical_governed_execution_scope(run, governance_tenant_id=_TENANT, governance_principal_id=user_id):
            result = invoker.invoke(state=state, agent_id="agent", request=request)
    finally:
        reset_governed_execution_task(token)
    assert result.success is True, result.error
    assert result.output is not None
    return result.output.task_id


def test_same_key_is_shared_only_by_the_same_user_and_task_name() -> None:
    bus = DocumentStoreTaskQueue(InMemoryDocumentStore())

    first = _enqueue(bus, _params("k"), user_id="u1", run="run-a")

    assert _enqueue(bus, _params("k"), user_id="u1", run="run-b") == first
    assert _enqueue(bus, _params("k"), user_id="u2", run="run-c") != first
    assert _enqueue(bus, _params("k", task_name="purge"), user_id="u1", run="run-d") != first


def test_key_parts_cannot_run_into_each_other() -> None:
    bus = _RecordingBus()

    _enqueue(bus, _params("c", task_name="b"), user_id='a", "x', run="run-a")
    _enqueue(bus, _params("c", task_name='x", "b'), user_id="a", run="run-b")
    _enqueue(bus, _params("k" * 4000), user_id="u1", run="run-c")

    keys = [request.idempotency_key or "" for request in bus.requests]
    assert len(set(keys)) == 3
    assert {len(key) for key in keys} == {len("mbus:") + 64}


@pytest.mark.parametrize("key", (None, ""))
def test_no_key_stays_no_key(key: str | None) -> None:
    bus = _RecordingBus()

    _enqueue(bus, _params(key), user_id="u1", run="run-a")

    assert bus.requests[0].idempotency_key is None


def test_trusted_host_key_is_unchanged() -> None:
    bus = _RecordingBus()

    message_bus_enqueue(
        ToolWiringContext(message_bus=bus),
        _params("host-key"),
        identity=TaskExecutionIdentity(principal_id="u1"),
    )

    assert bus.requests[0].idempotency_key == "host-key"
