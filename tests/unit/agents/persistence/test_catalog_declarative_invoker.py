# © Artur Czarnecki. All rights reserved.

from contextvars import ContextVar

import pytest
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
    reset_active_execution_identity,
)
from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter
from intergrax.runtime.execution.active_execution_budget import (
    bind_root_execution_budget,
    reset_active_execution_budget,
)
from intergrax.runtime.execution.budget.ledger import create_execution_budget_ledger
from intergrax.runtime.nexus.agents.catalog_declarative_invoker import (
    CatalogDeclarativeToolInvoker,
)
from intergrax.runtime.nexus.budget.budget_models import RunBudget
from intergrax.runtime.nexus.session.session_manager import SessionManager
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.registry import ToolRegistry
from intergrax.tools.tool_executor import ToolHandler
from pydantic import BaseModel
from testing_support.builder import tools_agent_make_contract
from testing_support.catalog_declarative_invoker import (
    build_catalog_declarative_invoker_from_registry,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]


class _In(BaseModel):
    value: int = 1


class _Out(BaseModel):
    result: int


class _EchoHandler(ToolHandler[_In, _Out]):
    def execute(self, request: ToolExecutionRequest[_In]) -> _Out:
        return _Out(result=request.input.value + 1)


TOOL_ID = "acp.echo_tool"


def _bind_catalog_execution(run_id: str) -> tuple[object, object]:
    execution_id = mint_execution_id()
    identity_token = bind_active_execution_identity(
        run_id=run_id,
        attempt_id=mint_attempt_id(),
        execution_id=execution_id,
    )
    budget_token = bind_root_execution_budget(
        execution_id=execution_id,
        ledger=create_execution_budget_ledger(RunBudget()),
    )
    return identity_token, budget_token


def _registry_with_tool() -> ToolRegistry:
    registry = ToolRegistry()
    contract = tools_agent_make_contract(TOOL_ID, _In, _Out)
    registry.register(contract, _EchoHandler())
    return registry


@pytest.mark.asyncio
async def test_catalog_declarative_invoker_routes_through_catalog() -> None:
    registry = _registry_with_tool()
    invoker = build_catalog_declarative_invoker_from_registry(registry)
    run_id = mint_run_id()
    identity_token, budget_token = _bind_catalog_execution(run_id)
    try:
        result = await invoker.invoke(
            tenant_id="tenant-1",
            run_id=str(run_id),
            task_id=str(mint_task_id()),
            agent_id="agent-a",
            tool_id=TOOL_ID,
            args={"value": 4},
            idempotency_key="key-1",
        )
    finally:
        reset_active_execution_budget(budget_token)
        reset_active_execution_identity(identity_token)
    assert result.status == "success"
    assert result.output == {"result": 5}


def test_catalog_declarative_invoker_builds_real_runtime_context() -> None:
    registry = _registry_with_tool()
    invoker = build_catalog_declarative_invoker_from_registry(registry)
    run_id = mint_run_id()
    task_id = mint_task_id()
    state = invoker._runtime_state(  # noqa: SLF001 — wiring verification
        tenant_id="tenant-1",
        run_id=str(run_id),
        task_id=str(task_id),
        agent_id="agent-a",
        user_id="",
    )
    assert isinstance(state.context.session_manager, SessionManager)
    assert isinstance(state.context.config.llm_adapter, LLMAdapter)


@pytest.mark.asyncio
async def test_catalog_declarative_invoker_bind_run_sets_session_user_id() -> None:
    registry = _registry_with_tool()
    invoker = CatalogDeclarativeToolInvoker(
        tool_invoker=build_catalog_declarative_invoker_from_registry(registry).tool_invoker,
    )
    invoker.bind_run(user_id="user-session-1")
    # The user is bound to the current run, never written into the shared default binding.
    assert invoker.run_binding().user_id == "user-session-1"
    assert invoker.binding.user_id == ""


# --- ECS-S5-39-MRP-F1: the host policy bundle reaches the run config of the invoker ----------


def _side_effect_contract(tool_id: str):  # noqa: ANN202
    import dataclasses

    return dataclasses.replace(tools_agent_make_contract(tool_id, _In, _Out), side_effects=True)


def _bundle_with_rule(tmp_path, *, tool_id: str, action: str):  # noqa: ANN001, ANN202
    from intergrax.applications._shared.policy_wiring import build_runtime_policy_bundle
    from intergrax.applications.contracts.environment_profile import PolicyRulesProfile
    from intergrax.runtime.policy.rules.evaluation import PolicyEnforcementMode

    rules = tmp_path / "rules.yaml"
    rules.write_text(
        f"- rule_id: test.{action}\n  handler_id: deny_tool\n  resource_kind: tool\n"
        f"  resource_id: {tool_id}\n  action: {action}\n",
        encoding="utf-8",
    )
    return build_runtime_policy_bundle(
        policy_rules=PolicyRulesProfile(
            rules_path=rules,
            policy_enforcement_mode=PolicyEnforcementMode.ENFORCE,
        ),
        discover_entry_points=False,
    )


def _state_for(invoker: CatalogDeclarativeToolInvoker):  # noqa: ANN202
    return invoker._runtime_state(  # noqa: SLF001 — wiring verification
        tenant_id="tenant-1",
        run_id=str(mint_run_id()),
        task_id=str(mint_task_id()),
        agent_id="agent-a",
        user_id="",
    )


def _gate(state, tool_id: str) -> None:  # noqa: ANN001
    from intergrax.runtime.policy.declarative_enforcer import resolve_declarative_policy_enforcer
    from intergrax.runtime.policy.declarative_tool_authorization_gate import (
        require_meaningful_side_effect_authorization,
    )

    require_meaningful_side_effect_authorization(
        contract=_side_effect_contract(tool_id),
        enforcer=resolve_declarative_policy_enforcer(state),
        run_id=state.run_id,
        agent_id="agent-a",
    )


def test_invoker_policy_bundle_reaches_run_config_and_authorizes_allowed_tool(tmp_path) -> None:  # noqa: ANN001
    from intergrax.runtime.policy.declarative_enforcer import resolve_declarative_policy_enforcer
    from intergrax.runtime.policy.rules.evaluation import PolicyEvaluationContext
    from intergrax.runtime.policy.rules.schema import PolicyRuleAction

    bundle = _bundle_with_rule(tmp_path, tool_id=TOOL_ID, action="allow")
    invoker = CatalogDeclarativeToolInvoker(
        tool_invoker=build_catalog_declarative_invoker_from_registry(_registry_with_tool()).tool_invoker,
        policy_bundle=bundle,
    )
    state = _state_for(invoker)
    assert state.context.config.policy_bundle is bundle
    _gate(state, TOOL_ID)  # authorized: no MeaningfulSideEffectAuthorizationRequiredError
    enforcer = resolve_declarative_policy_enforcer(state)
    assert enforcer is not None
    decision = enforcer.evaluate_tool_invocation(context=PolicyEvaluationContext(tool_id=TOOL_ID))
    assert decision.action is PolicyRuleAction.ALLOW


def test_invoker_without_policy_bundle_stays_not_configured() -> None:
    from intergrax.runtime.policy.side_effect_authorization_errors import (
        MeaningfulSideEffectAuthorizationRequiredError,
        SideEffectAuthorizationFailureReason,
    )

    invoker = build_catalog_declarative_invoker_from_registry(_registry_with_tool())
    assert invoker.policy_bundle is None
    state = _state_for(invoker)
    assert state.context.config.policy_bundle is None
    with pytest.raises(MeaningfulSideEffectAuthorizationRequiredError) as raised:
        _gate(state, TOOL_ID)
    assert raised.value.reason is SideEffectAuthorizationFailureReason.NOT_CONFIGURED


def test_invoker_policy_bundle_denies_tool_its_rules_deny(tmp_path) -> None:  # noqa: ANN001
    from intergrax.runtime.policy.declarative_enforcer import resolve_declarative_policy_enforcer
    from intergrax.runtime.policy.rules.evaluation import PolicyEvaluationContext
    from intergrax.runtime.policy.rules.schema import PolicyRuleAction

    bundle = _bundle_with_rule(tmp_path, tool_id=TOOL_ID, action="deny")
    invoker = CatalogDeclarativeToolInvoker(
        tool_invoker=build_catalog_declarative_invoker_from_registry(_registry_with_tool()).tool_invoker,
        policy_bundle=bundle,
    )
    enforcer = resolve_declarative_policy_enforcer(_state_for(invoker))
    assert enforcer is not None
    decision = enforcer.evaluate_tool_invocation(context=PolicyEvaluationContext(tool_id=TOOL_ID))
    assert decision.action is PolicyRuleAction.DENY
    assert decision.enforced is True
    # A rule is scoped to its own tool: it does not match another tool.
    other = enforcer.evaluate_tool_invocation(context=PolicyEvaluationContext(tool_id="other.tool"))
    assert other.matched_rule_ids == ()


def test_declarative_gate_alone_passes_side_effect_tool_without_matching_rule(tmp_path) -> None:  # noqa: ANN001
    """Proves ONLY the declarative gate; other fail-closed checks (grant, side-effect port) are not covered.

    Pins EXISTING engine semantics, not an accepted default.

    ``DeclarativePolicyEnforcer.evaluate_tool_invocation`` returns ALLOW when no rule applies
    (declarative_enforcer.py) and ``require_meaningful_side_effect_authorization`` only requires an
    ENFORCE-mode enforcer. So once a bundle is carried, a side-effecting tool with NO matching rule
    passes the gate. The Operator decided (OPD-16a) that such a call is refused; the refusal sits in
    ``RuntimeToolInvoker``, see ``test_side_effect_tool_no_rule_names_is_refused_and_executes_nothing``.
    """
    from intergrax.runtime.policy.declarative_enforcer import resolve_declarative_policy_enforcer
    from intergrax.runtime.policy.rules.evaluation import PolicyEvaluationContext
    from intergrax.runtime.policy.rules.schema import PolicyRuleAction

    bundle = _bundle_with_rule(tmp_path, tool_id="some.other.tool", action="allow")
    invoker = CatalogDeclarativeToolInvoker(
        tool_invoker=build_catalog_declarative_invoker_from_registry(_registry_with_tool()).tool_invoker,
        policy_bundle=bundle,
    )
    state = _state_for(invoker)
    _gate(state, TOOL_ID)  # no rule names TOOL_ID, and the gate does not raise
    enforcer = resolve_declarative_policy_enforcer(state)
    assert enforcer is not None
    decision = enforcer.evaluate_tool_invocation(context=PolicyEvaluationContext(tool_id=TOOL_ID))
    assert decision.action is PolicyRuleAction.ALLOW
    assert decision.matched_rule_ids == ()


# --- TLXV3-NV-3: a rule that names a side-effect tool decides whether the tool runs --------------


class _CountingEchoHandler(ToolHandler[_In, _Out]):
    def __init__(self) -> None:
        self.calls = 0

    def execute(self, request: ToolExecutionRequest[_In]) -> _Out:
        self.calls += 1
        return _Out(result=request.input.value + 1)


async def _invoke_side_effect_tool(tmp_path, *, action: str, rule_tool_id: str = TOOL_ID):  # noqa: ANN001, ANN202
    from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
    from intergrax.runtime.nexus.tools.registry_tool_executor import RegistryToolExecutor
    from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore

    registry = ToolRegistry()
    handler = _CountingEchoHandler()
    registry.register(_side_effect_contract(TOOL_ID), handler)
    invoker = CatalogDeclarativeToolInvoker(
        tool_invoker=RuntimeToolInvoker(
            registry=registry, executor=RegistryToolExecutor(registry)
        ).with_idempotency_store(InMemoryIdempotencyStore()),
        policy_bundle=_bundle_with_rule(tmp_path, tool_id=rule_tool_id, action=action),
    )
    from testing_support.builder import canonical_governed_execution_scope

    invoker.bind_run(user_id="principal-nv3")
    with canonical_governed_execution_scope(
        str(mint_run_id()),
        governance_tenant_id="tenant-1",
        governance_principal_id="principal-nv3",
    ) as run_id:
        result = await invoker.invoke(
            tenant_id="tenant-1",
            run_id=str(run_id),
            task_id=str(mint_task_id()),
            agent_id="agent-a",
            tool_id=TOOL_ID,
            args={"value": 4},
            idempotency_key="nv3-key",
        )
    return result, handler


@pytest.mark.asyncio
async def test_rule_allowing_a_side_effect_tool_executes_it_once(tmp_path) -> None:  # noqa: ANN001
    result, handler = await _invoke_side_effect_tool(tmp_path, action="allow")
    assert result.status == "success", result.error
    assert handler.calls == 1


@pytest.mark.asyncio
async def test_rule_denying_a_side_effect_tool_executes_nothing(tmp_path) -> None:  # noqa: ANN001
    result, handler = await _invoke_side_effect_tool(tmp_path, action="deny")
    assert result.status != "success"
    assert result.error is not None and "rules=test.deny" in result.error
    assert handler.calls == 0


@pytest.mark.asyncio
async def test_side_effect_tool_no_rule_names_is_refused_and_executes_nothing(tmp_path) -> None:  # noqa: ANN001
    """OPD-16a on a directly built invoker: neither a rule nor an authorization port covers the tool."""
    from intergrax.runtime.policy.side_effect_authorization_errors import SideEffectAuthorizationFailureReason

    result, handler = await _invoke_side_effect_tool(tmp_path, action="allow", rule_tool_id="some.other.tool")
    assert result.status != "success"
    assert result.error is not None
    assert SideEffectAuthorizationFailureReason.NO_APPLICABLE_RULE.value in result.error
    assert handler.calls == 0


# --- ECS-S5-42-P29 (NV-4-D4): per-run binding, blocking call off the event loop -------------------

_CTX: ContextVar[str] = ContextVar("p29_ctx", default="unset")


def _fake_dispatch(monkeypatch, seen: list[dict], *, hold=None):  # noqa: ANN001, ANN202
    import threading

    from intergrax.contracts.tool_request import ToolResponse, ToolResponseStatus
    from intergrax.runtime.nexus.agents import catalog_declarative_invoker as module

    def fake(*, state, request, trace_step):  # noqa: ANN001, ANN202
        _ = trace_step
        entry = {
            "user_id": state.request.user_id,
            "thread": threading.get_ident(),
            "ctx": _CTX.get(),
            "done": False,
        }
        seen.append(entry)
        if hold is not None:
            hold(entry)
        entry["done"] = True
        return ToolResponse(
            request_id=request.request_id,
            status=ToolResponseStatus.SUCCESS,
            output={},
        )

    monkeypatch.setattr(module, "invoke_catalog_tool_request", fake)


def _call(invoker, run_key: str):  # noqa: ANN001, ANN202
    return invoker.invoke(
        tenant_id="tenant-1",
        run_id=str(mint_run_id()),
        task_id=str(mint_task_id()),
        agent_id="agent-a",
        tool_id=TOOL_ID,
        args={},
        idempotency_key=run_key,
    )


@pytest.mark.asyncio
async def test_concurrent_runs_keep_their_own_user_binding(monkeypatch) -> None:  # noqa: ANN001
    import asyncio

    seen: list[dict] = []
    _fake_dispatch(monkeypatch, seen)
    invoker = build_catalog_declarative_invoker_from_registry(_registry_with_tool())
    both_bound = asyncio.Barrier(2)

    async def run(user: str) -> None:
        invoker.bind_run(user_id=user)
        await both_bound.wait()  # both runs are bound before either invokes
        await _call(invoker, user)

    await asyncio.gather(run("alice"), run("bob"))

    assert sorted(entry["user_id"] for entry in seen) == ["alice", "bob"]
    assert invoker.binding.user_id == ""


@pytest.mark.asyncio
async def test_blocking_dispatch_runs_off_the_event_loop_with_context_variables(monkeypatch) -> None:  # noqa: ANN001
    import threading

    seen: list[dict] = []
    _fake_dispatch(monkeypatch, seen)
    invoker = build_catalog_declarative_invoker_from_registry(_registry_with_tool())
    _CTX.set("run-ctx")

    result = await _call(invoker, "k")

    assert result.status == "success"
    assert seen[0]["thread"] != threading.get_ident()
    assert seen[0]["ctx"] == "run-ctx"


@pytest.mark.asyncio
async def test_event_loop_stays_responsive_while_the_tool_blocks(monkeypatch) -> None:  # noqa: ANN001
    import asyncio
    import threading

    release = threading.Event()
    entered = threading.Event()

    def hold(entry) -> None:  # noqa: ANN001
        _ = entry
        entered.set()
        assert release.wait(10)

    _fake_dispatch(monkeypatch, [], hold=hold)
    invoker = build_catalog_declarative_invoker_from_registry(_registry_with_tool())
    task = asyncio.ensure_future(_call(invoker, "k"))
    # Waiting for the tool to start on a helper thread proves the loop is free while it blocks.
    assert await asyncio.get_running_loop().run_in_executor(None, entered.wait, 10)
    assert not task.done()
    release.set()
    assert (await task).status == "success"


@pytest.mark.asyncio
async def test_cancelled_invoke_waits_for_the_running_tool_then_raises_cancelled(monkeypatch) -> None:  # noqa: ANN001
    import asyncio
    import threading

    release = threading.Event()
    entered = threading.Event()
    seen: list[dict] = []

    def hold(entry) -> None:  # noqa: ANN001
        _ = entry
        entered.set()
        assert release.wait(10)

    _fake_dispatch(monkeypatch, seen, hold=hold)
    invoker = build_catalog_declarative_invoker_from_registry(_registry_with_tool())
    task = asyncio.ensure_future(_call(invoker, "k"))
    assert await asyncio.get_running_loop().run_in_executor(None, entered.wait, 10)
    task.cancel()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert not task.done()  # the call cannot be interrupted: the caller is not released early
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert seen[0]["done"] is True  # the effect state is known when the cancellation surfaces
