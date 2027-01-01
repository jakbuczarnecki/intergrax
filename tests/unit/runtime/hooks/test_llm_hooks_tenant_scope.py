# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42 FIXX: the LLM hook subject names the tenant of its own resource."""

from __future__ import annotations

import pytest
from intergrax.contracts.host_orchestration_wiring_capabilities import (
    HostOrchestrationMiddlewareHookContext,
)
from intergrax.runtime.hooks.hook_context import HookAction
from intergrax.runtime.hooks.hook_point import HookPoint
from intergrax.runtime.hooks.llm_hooks import llm_hook_context
from intergrax.runtime.security.defense_plugin import (
    PluginSecurityDefenseMiddleware,
    SecurityFailMode,
    SecurityInspectionResult,
)
from testing_support.builder import canonical_execution_identity_scope, canonical_run_id_for_tests

pytestmark = pytest.mark.unit


class _AllowPlugin:
    plugin_id = "allow.all"
    version = "1"
    hook_points = frozenset({HookPoint.BEFORE_LLM_INFERENCE})
    priority = 59
    fail_mode = SecurityFailMode.FAIL_CLOSED

    def inspect(self, point: HookPoint, ctx: HostOrchestrationMiddlewareHookContext) -> SecurityInspectionResult:
        return SecurityInspectionResult(allowed=True, plugin_id=self.plugin_id)


async def _decide(resource_tenant: str | None) -> HookAction:
    run_id = str(canonical_run_id_for_tests("fixx-llm-hook"))
    middleware = PluginSecurityDefenseMiddleware(_AllowPlugin(), enforce_tenant_scope=True)
    with canonical_execution_identity_scope(run_id):
        ctx = llm_hook_context(run_id=run_id, prompt="hello", tenant_id="tenant-a")
        if resource_tenant is not None:
            ctx = ctx.model_copy(
                update={"subject": ctx.subject.model_copy(update={"resource_tenant_id": resource_tenant})}
            )
        return (await middleware.before(HookPoint.BEFORE_LLM_INFERENCE, ctx)).action


@pytest.mark.asyncio
async def test_a_tenant_llm_call_passes_the_tenant_scope() -> None:
    assert await _decide(None) != HookAction.BLOCK


@pytest.mark.asyncio
async def test_a_foreign_resource_is_still_denied() -> None:
    assert await _decide("tenant-b") == HookAction.BLOCK
