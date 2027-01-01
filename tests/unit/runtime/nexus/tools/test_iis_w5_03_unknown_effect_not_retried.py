# © Artur Czarnecki. All rights reserved.

"""IIS-W5-03: a tool call whose external effect is unknown is never repeated or replaced."""

from __future__ import annotations

import pytest
from intergrax.applications._shared.policy_wiring import wire_policy_bundle
from intergrax.applications.contracts.environment_profile import (
    ApplicationEnvironmentProfile,
    PolicyRulesProfile,
)
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.runtime.nexus.tools.tool_loop import execute_planned_tool_calls
from intergrax.runtime.nexus.tools.tool_verify_hooks import eligible_tool_alternatives
from intergrax.runtime.tools.idempotency_pre_effect_coordinator import IdempotencyPreEffectCoordinator
from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore
from intergrax.tools.core.contracts import SideEffectRetrySafety, ToolContract, ToolRetryPolicy
from intergrax.tools.core.tool_plan import PlannedToolCall
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.registry.runtime import ToolRegistry
from pydantic import BaseModel
from testing_support.builder import build_runtime_state_for_tests, canonical_governed_execution_scope
from tests.unit.runtime.nexus.tools.conftest import StubToolHandler

pytestmark = pytest.mark.unit

_RUN = "iis-w5-03-unknown"


class _In(BaseModel):
    value: int = 1


class _Out(BaseModel):
    result: int = 0


class _LostAnswer:
    """The effect happens and the answer is lost."""

    def __init__(self) -> None:
        self.effects: list[str] = []

    def execute(self, request: ToolExecutionRequest[_In]) -> _Out:
        self.effects.append(request.tool_id)
        raise ConnectionError("connection reset after send")


def _contract(tool_id: str, *, side_effects: bool) -> ToolContract:
    return ToolContract(
        tool_id=tool_id,
        name=tool_id,
        description=tool_id,
        input_schema=_In,
        output_schema=_Out,
        error_mapping={},
        side_effects=side_effects,
        category="payments",
        retry_policy=ToolRetryPolicy(max_attempts=3, backoff_ms=0),
        side_effect_retry_safety=SideEffectRetrySafety.NOT_RETRY_SAFE,
    )


def _allowing_bundle() -> object:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="w5-03.allow")
    env.policy_rules = PolicyRulesProfile(
        inline_rules=[
            {
                "rule_id": "test.allow.all",
                "handler_id": "deny_tool",
                "resource_kind": "tool",
                "resource_id": "*",
                "action": "allow",
            }
        ],
        policy_enforcement_mode="enforce",
    )
    return wire_policy_bundle(env)


def test_unknown_effect_is_neither_retried_nor_replaced() -> None:
    registry = ToolRegistry()
    registry.register(_contract("pay.send", side_effects=True), StubToolHandler())
    registry.register(_contract("pay.other", side_effects=False), StubToolHandler())
    effect = _LostAnswer()
    invoker = RuntimeToolInvoker(
        registry=registry,
        executor=effect,
        pre_effect_coordinator=IdempotencyPreEffectCoordinator(
            idempotency_store=InMemoryIdempotencyStore(), lease_seconds=10
        ),
    )
    state = build_runtime_state_for_tests(run_id=_RUN)
    state.context.config.policy_bundle = _allowing_bundle()
    try:
        with (
            canonical_governed_execution_scope(
                _RUN, governance_tenant_id=state.tenant_id, governance_principal_id="principal-w5-03"
            ),
            eligible_tool_alternatives(("pay.send", "pay.other")),
        ):
            outcomes = execute_planned_tool_calls(
                state=state,
                invoker=invoker,
                calls=[PlannedToolCall(step_id="s1", tool_id="pay.send", input=_In())],
                idempotency_prefix=_RUN,
            )
    finally:
        invoker.close()

    assert effect.effects == ["pay.send"]
    assert not outcomes[0].trace.success
    assert outcomes[0].trace.error_message == "abandoned"
    assert outcomes[0].trace.tool_name == "pay.send"
    assert "replaced_attempts" not in (outcomes[0].trace.raw_trace or {})
