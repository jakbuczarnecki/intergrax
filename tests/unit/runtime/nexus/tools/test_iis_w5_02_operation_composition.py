# © Artur Czarnecki. All rights reserved.

"""IIS-W5-02 — dependency-valid tool sequences and safe batches."""

from __future__ import annotations

import threading
from unittest.mock import MagicMock

import pytest
from intergrax.applications._shared.policy_wiring import wire_policy_bundle
from intergrax.applications.contracts.environment_profile import (
    ApplicationEnvironmentProfile,
    PolicyRulesProfile,
)
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.runtime.governance.active_execution_authority import (
    bind_active_execution_authority,
    reset_active_execution_authority,
)
from intergrax.runtime.nexus.config import RuntimeConfig
from intergrax.runtime.nexus.config_types import ToolInvocationMode
from intergrax.runtime.nexus.engine.runtime_context import RuntimeContext
from intergrax.runtime.nexus.engine.runtime_state import RuntimeState
from intergrax.runtime.nexus.errors.tool_scope_violation_error import ToolScopeViolationError
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.runtime.nexus.tools.patterns.deterministic_chain import DeterministicChainPattern
from intergrax.runtime.nexus.tools.registry_tool_executor import RegistryToolExecutor
from intergrax.runtime.nexus.tools.tool_chain_spec import (
    USER_QUERY_SOURCE,
    ChainStep,
    FieldRef,
    ToolChainSpec,
)
from intergrax.runtime.nexus.tools.tool_loop import execute_planned_tool_calls
from intergrax.runtime.tools.idempotency_pre_effect_coordinator import IdempotencyPreEffectCoordinator
from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore
from intergrax.tools.core.contracts import ToolContract
from intergrax.tools.core.tool_plan import PlannedToolCall
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.registry import ToolRegistry
from pydantic import BaseModel, ValidationError
from testing_support.builder import (
    FakeLLMAdapter,
    build_in_memory_session_manager,
    build_runtime_request_for_tests,
    canonical_governed_execution_scope,
    canonical_run_id_for_tests,
)

pytestmark = pytest.mark.unit

_SEED = "run-composition"


class _In(BaseModel):
    text: str


class _Out(BaseModel):
    text: str


class _Handler:
    def __init__(self, name: str, log: list[str], barrier: threading.Barrier | None = None) -> None:
        self._name = name
        self._log = log
        self._barrier = barrier

    def execute(self, request: ToolExecutionRequest[_In]) -> _Out:
        if self._barrier is not None:
            self._barrier.wait(timeout=5)
        self._log.append(self._name)
        return _Out(text=f"{self._name}:{request.input.text}")


class _DenyOne:
    def __init__(self, tool_id: str) -> None:
        self._tool_id = tool_id

    def is_allowed(self, *, agent_id: str, tool_id: str) -> bool:
        _ = agent_id
        return tool_id != self._tool_id


def _contract(tool_id: str, **overrides: object) -> ToolContract:
    fields: dict[str, object] = {
        "tool_id": tool_id,
        "name": tool_id,
        "description": tool_id,
        "input_schema": _In,
        "output_schema": _Out,
        "error_mapping": {},
        "side_effects": False,
    }
    fields.update(overrides)
    return ToolContract(**fields)


def _invoker(*tools: tuple[ToolContract, _Handler], **options: object) -> RuntimeToolInvoker:
    registry = ToolRegistry()
    for contract, handler in tools:
        registry.register(contract, handler)
    return RuntimeToolInvoker(
        registry=registry,
        executor=RegistryToolExecutor(registry),
        pre_effect_coordinator=IdempotencyPreEffectCoordinator(idempotency_store=InMemoryIdempotencyStore()),
        **options,
    )


def _state(chain: ToolChainSpec | None = None) -> RuntimeState:
    config = RuntimeConfig(
        llm_adapter=FakeLLMAdapter(),
        production_mode=False,
        tool_invocation_mode=ToolInvocationMode.DETERMINISTIC_CHAIN,
        tool_chain_spec=chain,
    )
    context = RuntimeContext(
        config=config,
        session_manager=build_in_memory_session_manager(),
        prompt_registry=MagicMock(),
    )
    return RuntimeState(
        context=context,
        request=build_runtime_request_for_tests(
            seed=_SEED,
            agent_id="agent-1",
            user_id="user-1",
            session_id="session-1",
            tenant_id="tenant-1",
            message="widgets",
        ),
        run_id=canonical_run_id_for_tests(_SEED),
    )


def _calls(*tool_ids: str) -> list[PlannedToolCall]:
    return [PlannedToolCall(step_id=f"s{i}", tool_id=t, input=_In(text="x")) for i, t in enumerate(tool_ids)]


def _run_batch(invoker: RuntimeToolInvoker, *tool_ids: str) -> None:
    """Run one batch under an allow-all policy, so side-effecting calls are admissible."""
    state = _state()
    profile = ApplicationEnvironmentProfile.lab_defaults(profile_id="operation-composition")
    profile.policy_rules = PolicyRulesProfile(
        policy_enforcement_mode="enforce",
        inline_rules=[
            {
                "rule_id": "test.allow.all",
                "handler_id": "deny_tool",
                "resource_kind": "tool",
                "resource_id": "*",
                "action": "allow",
            }
        ],
    )
    state.context.config.policy_bundle = wire_policy_bundle(profile)
    with canonical_governed_execution_scope(
        _SEED,
        governance_tenant_id=state.tenant_id,
        governance_principal_id=state.request.user_id,
    ):
        token = bind_active_execution_authority(ParentExecutionAuthority.unrestricted_root())
        try:
            execute_planned_tool_calls(
                state=state,
                invoker=invoker,
                calls=_calls(*tool_ids),
                idempotency_prefix="batch",
                max_parallel_read_only=3,
            )
        finally:
            reset_active_execution_authority(token)


def _run_chain(invoker: RuntimeToolInvoker, chain: ToolChainSpec, allowed: list[str] | None = None):
    state = _state(chain)
    with canonical_governed_execution_scope(_SEED):
        return DeterministicChainPattern().execute(
            state=state,
            invoker=invoker,
            planner=MagicMock(),
            plan=None,
            allowed_tool_ids=allowed,
            max_iterations=1,
            planner_input="widgets",
        )


def _two_step_chain(source: object = None) -> ToolChainSpec:
    return ToolChainSpec(
        steps=[
            ChainStep(tool_id="first", input_mappings={"text": USER_QUERY_SOURCE}),
            ChainStep(tool_id="second", input_mappings={"text": source or FieldRef(step=0, field="text")}),
        ]
    )


def test_independent_read_only_calls_run_in_parallel() -> None:
    log: list[str] = []
    barrier = threading.Barrier(2)
    invoker = _invoker(
        (_contract("read.a"), _Handler("read.a", log, barrier)),
        (_contract("read.b"), _Handler("read.b", log, barrier)),
    )

    _run_batch(invoker, "read.a", "read.b")

    assert sorted(log) == ["read.a", "read.b"]


def test_read_listed_after_a_write_waits_for_it() -> None:
    log: list[str] = []
    invoker = _invoker(
        (_contract("write", side_effects=True), _Handler("write", log)),
        (_contract("read.a"), _Handler("read.a", log)),
        (_contract("read.b"), _Handler("read.b", log)),
    )

    _run_batch(invoker, "write", "read.a", "read.b")

    assert log[0] == "write"


def test_forbidden_call_in_batch_is_refused_and_stops_later_calls() -> None:
    log: list[str] = []
    invoker = _invoker(
        (_contract("read.a"), _Handler("read.a", log)),
        (_contract("forbidden", side_effects=True), _Handler("forbidden", log)),
        (_contract("write", side_effects=True), _Handler("write", log)),
        scope_policy=_DenyOne("forbidden"),
    )

    with pytest.raises(ToolScopeViolationError):
        _run_batch(invoker, "read.a", "forbidden", "write")

    assert log == ["read.a"]


def test_dependent_step_receives_validated_predecessor_output() -> None:
    log: list[str] = []
    invoker = _invoker(
        (_contract("first"), _Handler("first", log)),
        (_contract("second"), _Handler("second", log)),
    )

    result = _run_chain(invoker, _two_step_chain(), ["first", "second"])

    assert log == ["first", "second"]
    assert result.tool_traces[1].arguments == {"text": "first:widgets"}
    assert result.tool_traces[1].raw_trace["depends_on"] == [0]


def test_rejected_result_never_feeds_a_dependent_step() -> None:
    log: list[str] = []
    invoker = _invoker(
        (_contract("first", result_invariants=(lambda i, o: "wrong",)), _Handler("first", log)),
        (_contract("second"), _Handler("second", log)),
    )

    result = _run_chain(invoker, _two_step_chain())

    assert log == ["first"]
    assert [trace.success for trace in result.tool_traces] == [False]


@pytest.mark.parametrize("step", [1, 7])
def test_cycle_or_unknown_step_is_refused_at_construction(step: int) -> None:
    with pytest.raises(ValidationError):
        _two_step_chain(FieldRef(step=step, field="text"))


@pytest.mark.parametrize(
    "second",
    [
        ChainStep(tool_id="absent", input_mappings={"text": USER_QUERY_SOURCE}),
        ChainStep(tool_id="second", input_mappings={"other": USER_QUERY_SOURCE}),
        ChainStep(tool_id="second", input_mappings={"text": FieldRef(step=0, field="absent")}),
    ],
)
def test_invalid_wiring_is_refused_before_anything_runs(second: ChainStep) -> None:
    log: list[str] = []
    invoker = _invoker(
        (_contract("first"), _Handler("first", log)),
        (_contract("second"), _Handler("second", log)),
    )
    chain = ToolChainSpec(steps=[ChainStep(tool_id="first", input_mappings={"text": USER_QUERY_SOURCE}), second])

    with pytest.raises(ValueError):
        _run_chain(invoker, chain)

    assert log == []


def test_chain_step_outside_the_allow_list_is_refused_before_anything_runs() -> None:
    log: list[str] = []
    invoker = _invoker(
        (_contract("first"), _Handler("first", log)),
        (_contract("second"), _Handler("second", log)),
    )

    with pytest.raises(ToolScopeViolationError):
        _run_chain(invoker, _two_step_chain(), ["first"])

    assert log == []
