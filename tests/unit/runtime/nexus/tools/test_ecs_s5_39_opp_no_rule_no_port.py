"""ECS-S5-39-OPP (OPD-16a): a side-effecting tool with no applicable rule and no authorization port is refused."""

from __future__ import annotations

import pytest
from intergrax.applications._shared.policy_wiring import wire_policy_bundle
from intergrax.applications.contracts.environment_profile import (
    ApplicationEnvironmentProfile,
    PolicyRulesProfile,
)
from intergrax.runtime.nexus.engine.runtime_state import RuntimeState
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.runtime.policy.side_effect_authorization_errors import (
    MeaningfulSideEffectAuthorizationRequiredError,
    SideEffectAuthorizationFailureReason,
)
from intergrax.runtime.tools.idempotency_pre_effect_coordinator import IdempotencyPreEffectCoordinator
from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore
from intergrax.tools.core.contracts import ToolContract
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.registry import ToolRegistry
from pydantic import BaseModel
from testing_support.builder import (
    build_runtime_state_for_tests,
    canonical_governed_execution_scope,
    canonical_run_id_for_tests,
)
from tests.unit.runtime.nexus.tools.test_gr10_r8_orchestration_inner_guard import _RecordingGuard
from tests.unit.runtime.nexus.tools.test_gr10_r11_r2_runtime_tool_invoker_post_hitl import _allow_all_governance

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_RUN_SEED = "opp-run"
_RUN_ID = canonical_run_id_for_tests(_RUN_SEED)


class _In(BaseModel):
    value: int


class _Out(BaseModel):
    result: int


class _Handler:
    def __init__(self) -> None:
        self.calls = 0

    def execute(self, request: ToolExecutionRequest[_In]) -> _Out:
        self.calls += 1
        return _Out(result=request.input.value)


def _allow_rule(resource_id: str) -> dict[str, str]:
    return {
        "rule_id": f"test.allow.{resource_id}",
        "handler_id": "deny_tool",
        "resource_kind": "tool",
        "resource_id": resource_id,
        "action": "allow",
    }


def _bundle(rules: list[dict[str, str]]) -> object:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="opp.rules")
    env.policy_rules = PolicyRulesProfile(inline_rules=rules, policy_enforcement_mode="enforce")
    return wire_policy_bundle(env)


def _invoke(
    rules: list[dict[str, str]],
    *,
    tool_id: str,
    side_effects: bool = True,
    handler: _Handler | None = None,
    production_mode: bool = False,
    agent_id: str = "agent-opp",
) -> tuple[_Handler, object]:
    handler = handler or _Handler()
    registry = ToolRegistry()
    registry.register(
        contract=ToolContract(
            tool_id=tool_id,
            name=tool_id,
            description=tool_id,
            input_schema=_In,
            output_schema=_Out,
            error_mapping={},
            side_effects=side_effects,
        ),
        handler=handler,
    )
    invoker = RuntimeToolInvoker(
        registry=registry,
        executor=handler,
        pre_effect_coordinator=IdempotencyPreEffectCoordinator(idempotency_store=InMemoryIdempotencyStore()),
        inner_execution_guard=_RecordingGuard(allow=True) if production_mode else None,
        agent_runtime_governance=_allow_all_governance() if production_mode else None,
    )
    state = build_runtime_state_for_tests(run_id=_RUN_SEED)
    state.context.config.policy_bundle = _bundle(rules)
    state.context.config.production_mode = production_mode
    request = ToolExecutionRequest(
        run_id=_RUN_ID,
        step_id="step1",
        tool_id=tool_id,
        input=_In(value=1),
        idempotency_key=f"opp-key-{tool_id}",
    )
    with canonical_governed_execution_scope(
        _RUN_SEED,
        governance_tenant_id=state.context.config.tenant_id,
        governance_principal_id="opp-principal",
    ):
        return handler, invoker.invoke(state=state, agent_id=agent_id, request=request)


def test_side_effect_tool_without_applicable_rule_and_without_port_is_refused() -> None:
    with pytest.raises(MeaningfulSideEffectAuthorizationRequiredError) as excinfo:
        _invoke([_allow_rule("some.other.tool")], tool_id="opp.unruled")
    assert excinfo.value.reason is SideEffectAuthorizationFailureReason.NO_APPLICABLE_RULE


def test_side_effect_tool_with_empty_rule_pack_is_refused() -> None:
    with pytest.raises(MeaningfulSideEffectAuthorizationRequiredError) as excinfo:
        _invoke([], tool_id="opp.unruled")
    assert excinfo.value.reason is SideEffectAuthorizationFailureReason.NO_APPLICABLE_RULE


def test_refused_tool_never_reaches_the_handler() -> None:
    handler = _Handler()
    with pytest.raises(MeaningfulSideEffectAuthorizationRequiredError):
        _invoke([], tool_id="opp.unruled", handler=handler)
    assert handler.calls == 0


@pytest.mark.parametrize("resource_id", ["opp.ruled", "*"])
def test_side_effect_tool_with_an_applicable_rule_passes(resource_id: str) -> None:
    handler, result = _invoke([_allow_rule(resource_id)], tool_id="opp.ruled")
    assert result.success is True
    assert handler.calls == 1


def test_read_only_tool_without_rule_is_not_affected() -> None:
    handler, result = _invoke([], tool_id="opp.read_only", side_effects=False)
    assert result.success is True
    assert handler.calls == 1


@pytest.mark.parametrize(
    ("production_mode", "reason"),
    [
        (True, SideEffectAuthorizationFailureReason.NOT_CONFIGURED),
        (False, SideEffectAuthorizationFailureReason.NO_APPLICABLE_RULE),
    ],
)
def test_the_refusal_leaves_the_authorization_trace_event(
    monkeypatch: pytest.MonkeyPatch,
    production_mode: bool,
    reason: SideEffectAuthorizationFailureReason,
) -> None:
    events: list[tuple[str, object]] = []
    monkeypatch.setattr(
        RuntimeState,
        "trace_event",
        lambda _state, **event: events.append((event["step"], event.get("payload"))),
    )

    with pytest.raises(MeaningfulSideEffectAuthorizationRequiredError):
        # The agent and tool carry the capability grant, so only the side-effect gate refuses.
        _invoke([], tool_id="probe.side_effect", agent_id="agent-1", production_mode=production_mode)

    [payload] = [payload for step, payload in events if step == "meaningful_side_effect_authorization_required"]
    assert (payload.tool_id, payload.agent_id, payload.run_id, payload.reason) == (
        "probe.side_effect",
        "agent-1",
        _RUN_ID,
        reason.value,
    )
