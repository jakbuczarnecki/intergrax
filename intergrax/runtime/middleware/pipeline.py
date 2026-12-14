# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Runtime middleware pipeline (architecture §42.20, §42.42)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from intergrax.contracts.host_orchestration_wiring_capabilities import (
    HostOrchestrationMiddlewareHookResult,
    HostOrchestrationRuntimeMiddlewareRegistration,
)
from intergrax.contracts.middleware_hook_point import HookPoint
from intergrax.runtime.hooks.hook_context import HookAction, HookContext, HookResult
from intergrax.runtime.hooks.hook_registry import HookRegistry
from intergrax.runtime.middleware.hook_runtime_guard import invoke_guarded_hook

if TYPE_CHECKING:
    from intergrax.runtime.events.event_bus import RuntimeEventBus


def _coerce_hook_result(outcome: HostOrchestrationMiddlewareHookResult) -> HookResult:
    if isinstance(outcome, HookResult):
        return outcome
    action_value = outcome.action.value
    try:
        action = HookAction(action_value)
    except ValueError:
        action = HookAction.ALLOW
    return HookResult(action=action, reason=outcome.reason)


class MiddlewarePipeline:
    """
    Composes middleware and hooks around core runtime operations.

    before_* hooks run in ascending priority; after_* in descending (§42.20).
    """

    def __init__(
        self,
        hook_registry: HookRegistry | None = None,
        middleware: list[HostOrchestrationRuntimeMiddlewareRegistration] | None = None,
        *,
        hook_timeout_seconds: float | None = None,
        event_bus: RuntimeEventBus | None = None,
    ) -> None:
        self._hooks = hook_registry or HookRegistry()
        self._middleware = sorted(middleware or [], key=lambda m: m.priority)
        self._hook_timeout_seconds = hook_timeout_seconds
        self._event_bus = event_bus

    @property
    def hooks(self) -> HookRegistry:
        return self._hooks

    @property
    def hook_timeout_seconds(self) -> float | None:
        return self._hook_timeout_seconds

    def configure_hook_runtime(
        self,
        *,
        hook_timeout_seconds: float | None,
        event_bus: RuntimeEventBus | None,
    ) -> None:
        """Apply §32.6.5 wall-time cap and audit bus (APP-CON-5)."""
        self._hook_timeout_seconds = hook_timeout_seconds
        self._event_bus = event_bus

    async def _run_middleware_before(
        self,
        mw: HostOrchestrationRuntimeMiddlewareRegistration,
        point: HookPoint,
        ctx: HookContext,
    ) -> HookResult:
        async def _coro() -> HookResult:
            return _coerce_hook_result(await mw.before(point, ctx))

        return await invoke_guarded_hook(
            hook_name=mw.name,
            point=point,
            ctx=ctx,
            coro_factory=_coro,
            timeout_seconds=self._hook_timeout_seconds,
            event_bus=self._event_bus,
        )

    async def _run_middleware_after(
        self,
        mw: HostOrchestrationRuntimeMiddlewareRegistration,
        point: HookPoint,
        ctx: HookContext,
    ) -> HookResult:
        async def _coro() -> HookResult:
            return _coerce_hook_result(await mw.after(point, ctx))

        return await invoke_guarded_hook(
            hook_name=mw.name,
            point=point,
            ctx=ctx,
            coro_factory=_coro,
            timeout_seconds=self._hook_timeout_seconds,
            event_bus=self._event_bus,
        )

    async def run_before(self, point: HookPoint, ctx: HookContext) -> HookResult:
        ctx = ctx.model_copy(update={"hook_point": point})
        # A block that carries an autonomy human requirement is "soft": the later middleware and
        # hooks still run. Once a soft block exists the outcome is always BLOCK: a later plain
        # BLOCK wins, a later MODIFY / ESCALATE becomes a plain BLOCK (never lets the tool run),
        # and only when everything else allows is the soft block returned with its requirement.
        soft_block: HookResult | None = None
        for mw in self._middleware:
            result = await self._run_middleware_before(mw, point, ctx)
            if result.action.value != "allow":
                if result.autonomy_human_required is not None:
                    soft_block = soft_block or result
                    continue
                return self._merge_after_soft_block(soft_block, result)
        registry_result = await invoke_guarded_hook(
            hook_name="hook_registry",
            point=point,
            ctx=ctx,
            coro_factory=lambda: self._hooks.run(point, ctx),
            timeout_seconds=self._hook_timeout_seconds,
            event_bus=self._event_bus,
        )
        if soft_block is not None and registry_result.action.value == "allow":
            return soft_block
        if registry_result.autonomy_human_required is not None and soft_block is not None:
            return soft_block
        return self._merge_after_soft_block(soft_block, registry_result)

    @staticmethod
    def _merge_after_soft_block(soft_block: HookResult | None, result: HookResult) -> HookResult:
        if soft_block is None or result.action.value == "allow":
            return result
        if result.action is HookAction.BLOCK:
            return result
        return HookResult(
            action=HookAction.BLOCK,
            reason=result.reason or soft_block.reason or "tool_call_blocked_by_hook",
        )

    async def run_after(self, point: HookPoint, ctx: HookContext) -> HookResult:
        ctx = ctx.model_copy(update={"hook_point": point})
        hook_result = await invoke_guarded_hook(
            hook_name="hook_registry",
            point=point,
            ctx=ctx,
            coro_factory=lambda: self._hooks.run(point, ctx),
            timeout_seconds=self._hook_timeout_seconds,
            event_bus=self._event_bus,
        )
        if hook_result.action.value != "allow":
            return hook_result
        for mw in reversed(self._middleware):
            result = await self._run_middleware_after(mw, point, ctx)
            if result.action.value != "allow":
                return result
        return HookResult()

    def registered_middleware_names(self) -> frozenset[str]:
        return frozenset(middleware.name for middleware in self._middleware)

    def attach_runtime_middleware_if_absent(
        self,
        middleware: HostOrchestrationRuntimeMiddlewareRegistration,
    ) -> None:
        """Canonical host middleware composition (idempotent by ``middleware.name``)."""
        existing = list(self._middleware)
        if any(mw.name == middleware.name for mw in existing):
            return
        self._middleware = sorted(
            [*existing, middleware],
            key=lambda item: item.priority,
        )
