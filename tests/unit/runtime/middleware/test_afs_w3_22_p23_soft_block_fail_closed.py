# © Artur Czarnecki. All rights reserved.

"""AFS-W3-22-P23 - an autonomy soft block never lets a tool run without a human decision."""

from __future__ import annotations

import pytest
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.contracts.autonomy_human_requirement import AutonomyHumanRequirement
from intergrax.contracts.autonomy_level import AutonomyLevel
from intergrax.contracts.tool_request import ToolRequest, ToolResponse, ToolResponseStatus
from intergrax.runtime.hooks.hook_context import HookAction, HookContext, HookResult
from intergrax.runtime.hooks.hook_point import HookPoint
from intergrax.runtime.hooks.hook_registry import HookRegistry
from intergrax.runtime.hooks.tool_hooks import run_tool_call_hooks
from intergrax.runtime.middleware.base import RuntimeMiddleware
from intergrax.runtime.middleware.pipeline import MiddlewarePipeline

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REQ = AutonomyHumanRequirement(
    tool_id="t.write",
    effective_autonomy=AutonomyLevel.ASK,
    reason="ask_requires_human_approval",
)


def _soft(reason: str = "ask_requires_human_approval") -> HookResult:
    return HookResult(action=HookAction.BLOCK, reason=reason, autonomy_human_required=_REQ)


class _Mw(RuntimeMiddleware):
    def __init__(self, name: str, priority: int, result: HookResult) -> None:
        self.name = name
        self.priority = priority
        self._result = result

    async def before(self, point, ctx):  # noqa: ANN001
        return self._result

    async def after(self, point, ctx):  # noqa: ANN001
        return HookResult()


class _Executor:
    def __init__(self) -> None:
        self.calls = 0
        self.autonomy_calls = 0

    async def plain(self) -> ToolResponse:
        self.calls += 1
        return ToolResponse(request_id="r", status=ToolResponseStatus.SUCCESS)

    async def autonomy(self, requirement: AutonomyHumanRequirement) -> ToolResponse:
        self.autonomy_calls += 1
        return ToolResponse(request_id="r", status=ToolResponseStatus.DENIED, error="paused")


def _ctx() -> HookContext:
    return HookContext(task_id="t", run_id="r")


def _request() -> ToolRequest:
    return ToolRequest(tool_name="t.write", agent_id="a", step_id="s", input={})


async def _before(pipeline: MiddlewarePipeline) -> HookResult:
    return await pipeline.run_before(HookPoint.BEFORE_TOOL_CALL, _ctx())


@pytest.mark.parametrize("later", [HookAction.MODIFY, HookAction.ESCALATE])
async def test_later_middleware_modify_or_escalate_becomes_plain_block(later: HookAction) -> None:
    pipeline = MiddlewarePipeline(
        middleware=[_Mw("autonomy", 56, _soft()), _Mw("later", 80, HookResult(action=later, reason="x"))],
    )
    result = await _before(pipeline)
    assert result.action is HookAction.BLOCK
    assert result.autonomy_human_required is None


@pytest.mark.parametrize("later", [HookAction.MODIFY, HookAction.ESCALATE])
async def test_registry_modify_or_escalate_becomes_plain_block(later: HookAction) -> None:
    registry = HookRegistry()
    registry.register(
        HookPoint.BEFORE_TOOL_CALL,
        lambda ctx: HookResult(action=later, reason="x", modified_payload={"k": "v"}),
        name="late",
    )
    pipeline = MiddlewarePipeline(registry, [_Mw("autonomy", 56, _soft())])
    result = await _before(pipeline)
    assert result.action is HookAction.BLOCK
    assert result.autonomy_human_required is None


async def test_later_plain_block_wins() -> None:
    pipeline = MiddlewarePipeline(
        middleware=[
            _Mw("autonomy", 56, _soft()),
            _Mw("later", 80, HookResult(action=HookAction.BLOCK, reason="deny")),
        ],
    )
    result = await _before(pipeline)
    assert result.action is HookAction.BLOCK
    assert result.reason == "deny"
    assert result.autonomy_human_required is None


async def test_all_allow_after_soft_block_keeps_requirement() -> None:
    pipeline = MiddlewarePipeline(middleware=[_Mw("autonomy", 56, _soft()), _Mw("later", 80, HookResult())])
    result = await _before(pipeline)
    assert result.action is HookAction.BLOCK
    assert result.autonomy_human_required == _REQ


async def test_two_soft_blocks_keep_a_requirement() -> None:
    pipeline = MiddlewarePipeline(
        middleware=[_Mw("a", 56, _soft("first")), _Mw("b", 57, _soft("second"))],
    )
    result = await _before(pipeline)
    assert result.action is HookAction.BLOCK
    assert result.autonomy_human_required == _REQ


async def test_non_allow_before_the_soft_block_is_unchanged() -> None:
    pipeline = MiddlewarePipeline(
        middleware=[_Mw("early", 10, HookResult(action=HookAction.ESCALATE)), _Mw("a", 56, _soft())],
    )
    result = await _before(pipeline)
    assert result.action is HookAction.ESCALATE


@pytest.mark.parametrize("later", [HookAction.MODIFY, HookAction.ESCALATE])
async def test_tool_executor_is_not_called_for_later_modify_or_escalate(later: HookAction) -> None:
    pipeline = MiddlewarePipeline(
        middleware=[_Mw("autonomy", 56, _soft()), _Mw("later", 80, HookResult(action=later, reason="x"))],
    )
    executor = _Executor()
    response = await run_tool_call_hooks(
        pipeline,
        _ctx(),
        _request(),
        invoke=executor.plain,
        invoke_with_autonomy_human_required=executor.autonomy,
        can_honor_autonomy_human_required=lambda requirement: True,
    )
    assert response.status is ToolResponseStatus.DENIED
    assert executor.calls == 0
    assert executor.autonomy_calls == 0


@pytest.mark.parametrize("later", [HookAction.MODIFY, HookAction.ESCALATE])
async def test_tool_executor_is_not_called_for_registry_modify_or_escalate(later: HookAction) -> None:
    registry = HookRegistry()
    registry.register(
        HookPoint.BEFORE_TOOL_CALL,
        lambda ctx: HookResult(action=later, reason="x", modified_payload={"k": "v"}),
        name="late",
    )
    pipeline = MiddlewarePipeline(registry, [_Mw("autonomy", 56, _soft())])
    executor = _Executor()
    response = await run_tool_call_hooks(
        pipeline,
        _ctx(),
        _request(),
        invoke=executor.plain,
        invoke_with_autonomy_human_required=executor.autonomy,
        can_honor_autonomy_human_required=lambda requirement: True,
    )
    assert response.status is ToolResponseStatus.DENIED
    assert executor.calls == 0
    assert executor.autonomy_calls == 0


async def test_unhonored_requirement_is_todays_refusal() -> None:
    pipeline = MiddlewarePipeline(middleware=[_Mw("autonomy", 56, _soft())])
    executor = _Executor()
    response = await run_tool_call_hooks(
        pipeline,
        _ctx(),
        _request(),
        invoke=executor.plain,
        invoke_with_autonomy_human_required=executor.autonomy,
        can_honor_autonomy_human_required=lambda requirement: False,
    )
    assert response.status is ToolResponseStatus.DENIED
    assert response.error == "ask_requires_human_approval"
    assert executor.calls == 0
    assert executor.autonomy_calls == 0


async def test_consumer_without_autonomy_support_is_todays_refusal() -> None:
    pipeline = MiddlewarePipeline(middleware=[_Mw("autonomy", 56, _soft())])
    executor = _Executor()
    response = await run_tool_call_hooks(pipeline, _ctx(), _request(), invoke=executor.plain)
    assert response.status is ToolResponseStatus.DENIED
    assert executor.calls == 0


async def test_honored_requirement_routes_only_to_the_autonomy_path() -> None:
    pipeline = MiddlewarePipeline(middleware=[_Mw("autonomy", 56, _soft())])
    executor = _Executor()
    await run_tool_call_hooks(
        pipeline,
        _ctx(),
        _request(),
        invoke=executor.plain,
        invoke_with_autonomy_human_required=executor.autonomy,
        can_honor_autonomy_human_required=lambda requirement: True,
    )
    assert executor.calls == 0
    assert executor.autonomy_calls == 1


@pytest.mark.parametrize(
    ("mode", "ask_requirement"),
    [
        (ExecutionMode.STRICT, True),
        (ExecutionMode.BALANCED, True),
    ],
)
async def test_other_host_autonomy_ask_is_a_block_with_requirement_and_manual_stays_plain(
    mode: ExecutionMode, ask_requirement: bool
) -> None:
    """Every host that registers the middleware keeps BLOCK; only ASK carries the typed input, MANUAL never does."""
    from intergrax.applications._shared.autonomy_middleware import AutonomyGovernanceMiddleware
    from intergrax.contracts.autonomy_level import AutonomyLevel
    from intergrax.contracts.middleware_hook_semantics import ToolCallHookPayload

    middleware = AutonomyGovernanceMiddleware(execution_mode=mode, default_autonomy=AutonomyLevel.ASK)
    ctx = HookContext(
        task_id="t",
        run_id="r",
        payload=ToolCallHookPayload(tool_id="workspace.write_file", arguments={}),
    )
    result = await middleware.before(HookPoint.BEFORE_TOOL_CALL, ctx)
    assert result.action is HookAction.BLOCK
    assert (result.autonomy_human_required is not None) is ask_requirement

    manual = AutonomyGovernanceMiddleware(execution_mode=mode, default_autonomy=AutonomyLevel.MANUAL)
    plain = await manual.before(HookPoint.BEFORE_TOOL_CALL, ctx)
    assert plain.action is HookAction.BLOCK
    assert plain.autonomy_human_required is None
