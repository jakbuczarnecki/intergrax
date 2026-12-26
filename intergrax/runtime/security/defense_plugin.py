# © Artur Czarnecki. All rights reserved.

"""Security defense plugin contract (Phase SEC-EXT-1)."""

from __future__ import annotations

import asyncio
from enum import Enum
from typing import Protocol, runtime_checkable

from intergrax.contracts.host_orchestration_wiring_capabilities import (
    HostOrchestrationMiddlewareHookContext,
    HostOrchestrationRuntimeEventPort,
)
from intergrax.contracts.middleware_hook_semantics import ToolCallHookPayload
from intergrax.runtime.hooks.hook_context import HookAction, HookResult
from intergrax.runtime.hooks.hook_point import HookPoint
from intergrax.runtime.middleware.base import RuntimeMiddleware
from intergrax.runtime.security.security_events import emit_defense_blocked
from intergrax.runtime.security.tenant_scope import tenant_scope_denial_reason
from pydantic import BaseModel, Field

DEFAULT_DEFENSE_INSPECTION_TIMEOUT_MS = 100


class SecurityFailMode(str, Enum):  # noqa: UP042 - str() of a member must stay unchanged
    """How a defense plugin should fail when inspection blocks."""

    FAIL_CLOSED = "fail_closed"
    FAIL_OPEN = "fail_open"


class SecurityInspectionResult(BaseModel):
    """Outcome of a defense plugin inspection at a UAEP hook."""

    model_config = {"extra": "forbid"}

    allowed: bool = True
    reasons: list[str] = Field(default_factory=list)
    plugin_id: str = ""
    hook_point: str = ""


@runtime_checkable
class SecurityDefensePlugin(Protocol):
    """Author-facing contract for ``intergrax.security_defenses`` entry points."""

    plugin_id: str
    version: str
    hook_points: frozenset[HookPoint]
    priority: int
    fail_mode: SecurityFailMode

    def inspect(
        self,
        point: HookPoint,
        ctx: HostOrchestrationMiddlewareHookContext,
    ) -> SecurityInspectionResult: ...


class PluginSecurityDefenseMiddleware(RuntimeMiddleware):
    """Wrap a :class:`SecurityDefensePlugin` as Tier-1 runtime middleware."""

    def __init__(
        self,
        plugin: SecurityDefensePlugin,
        *,
        event_bus: HostOrchestrationRuntimeEventPort | None = None,
        inspection_timeout_ms: int = DEFAULT_DEFENSE_INSPECTION_TIMEOUT_MS,
        enforce_tenant_scope: bool = True,
    ) -> None:
        self._plugin = plugin
        self._event_bus = event_bus
        self._inspection_timeout_ms = inspection_timeout_ms
        self._enforce_tenant_scope = enforce_tenant_scope
        self.priority = plugin.priority
        self.name = f"SecurityDefense:{plugin.plugin_id}"

    async def before(
        self,
        point: HookPoint,
        ctx: HostOrchestrationMiddlewareHookContext,
    ) -> HookResult:
        if point not in self._plugin.hook_points:
            return HookResult()
        if point == HookPoint.BEFORE_TOOL_CALL and not isinstance(ctx.payload, ToolCallHookPayload):
            reason = "defense plugin requires ToolCallHookPayload at tool call"
            await emit_defense_blocked(
                self._event_bus,
                ctx=ctx,
                point=point,
                plugin_id=self._plugin.plugin_id,
                reason=reason,
            )
            return HookResult(action=HookAction.BLOCK, reason=reason)
        scope_denial = tenant_scope_denial_reason(
            ctx.subject.tenant_id,
            ctx.subject.resource_tenant_id,
            allow_unscoped=True,
            resource_is_global=ctx.subject.resource_is_global,
        )
        if self._enforce_tenant_scope and scope_denial is not None:
            reason = f"defense plugin blocked: tenant scope: {scope_denial}"
            await emit_defense_blocked(
                self._event_bus,
                ctx=ctx,
                point=point,
                plugin_id=self._plugin.plugin_id,
                reason=reason,
            )
            return HookResult(action=HookAction.BLOCK, reason=reason)
        timeout_seconds = max(self._inspection_timeout_ms, 1) / 1000.0
        try:
            result = await asyncio.wait_for(
                asyncio.to_thread(self._plugin.inspect, point, ctx),
                timeout=timeout_seconds,
            )
        except TimeoutError:
            reason = f"defense plugin inspection timeout: {self._plugin.plugin_id}"
            await emit_defense_blocked(
                self._event_bus,
                ctx=ctx,
                point=point,
                plugin_id=self._plugin.plugin_id,
                reason=reason,
            )
            return HookResult(action=HookAction.BLOCK, reason=reason)
        if result.allowed:
            return HookResult()
        reason = "; ".join(result.reasons) or f"blocked by {self._plugin.plugin_id}"
        await emit_defense_blocked(
            self._event_bus,
            ctx=ctx,
            point=point,
            plugin_id=self._plugin.plugin_id,
            reason=reason,
        )
        if self._plugin.fail_mode == SecurityFailMode.FAIL_OPEN:
            return HookResult(action=HookAction.MODIFY, reason=reason)
        return HookResult(action=HookAction.BLOCK, reason=reason)

    async def after(
        self,
        point: HookPoint,
        ctx: HostOrchestrationMiddlewareHookContext,
    ) -> HookResult:
        return HookResult()
