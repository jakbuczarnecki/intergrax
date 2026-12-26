# © Artur Czarnecki. All rights reserved.

"""OPD-101 (row D6-11): a tenant request never reaches a tenant-less resource unless it is declared global."""

from __future__ import annotations

import pytest
from intergrax.contracts.middleware_hook_semantics import (
    MiddlewareExecutionSubjectFacet,
    ToolCallHookPayload,
)
from intergrax.runtime.hooks.hook_context import HookAction, HookContext
from intergrax.runtime.hooks.hook_point import HookPoint
from intergrax.runtime.hooks.middleware_context_builders import subject_from_runtime_state
from intergrax.runtime.security.defense_plugin import (
    PluginSecurityDefenseMiddleware,
    SecurityFailMode,
    SecurityInspectionResult,
)
from intergrax.runtime.security.tenant_scope import tenant_scope_denial_reason, tenant_scope_is_valid
from pydantic import ValidationError

pytestmark = [pytest.mark.unit, pytest.mark.gate]


class _AllowProbe:
    plugin_id = "probe.tenant.resource"
    version = "1"
    hook_points = frozenset({HookPoint.BEFORE_TOOL_CALL})
    priority = 59
    fail_mode = SecurityFailMode.FAIL_CLOSED

    def __init__(self) -> None:
        self.inspect_calls = 0

    def inspect(self, point: HookPoint, ctx: HookContext) -> SecurityInspectionResult:
        self.inspect_calls += 1
        return SecurityInspectionResult(allowed=True, plugin_id=self.plugin_id)


async def _inspect(**subject: object) -> tuple[HookAction, str, int]:
    probe = _AllowProbe()
    ctx = HookContext(
        task_id="t",
        run_id="r",
        subject=MiddlewareExecutionSubjectFacet(**subject),
        payload=ToolCallHookPayload(tool_id="echo"),
    )
    result = await PluginSecurityDefenseMiddleware(probe).before(HookPoint.BEFORE_TOOL_CALL, ctx)
    return result.action, result.reason or "", probe.inspect_calls


@pytest.mark.parametrize(
    ("request_tenant", "resource_tenant", "allow_unscoped", "declared_global", "expected"),
    [
        ("A", None, True, False, False),
        ("A", None, False, True, True),
        ("A", "", False, True, True),
        ("A", "A", False, True, False),
        ("A", "B", False, True, False),
        (None, "B", True, True, False),
        (None, None, False, True, False),
        (None, None, True, True, True),
        (None, None, True, False, True),
    ],
)
def test_global_declaration_matrix(
    request_tenant: str | None,
    resource_tenant: str | None,
    allow_unscoped: bool,
    declared_global: bool,
    expected: bool,
) -> None:
    assert (
        tenant_scope_is_valid(
            request_tenant,
            resource_tenant,
            allow_unscoped=allow_unscoped,
            resource_is_global=declared_global,
        )
        is expected
    )


@pytest.mark.parametrize(
    ("request_tenant", "resource_tenant", "declared_global", "fragment"),
    [
        ("A", None, False, "not declared global"),
        ("A", "A", True, "declared global carries a tenant"),
        ("A", "B", False, "mismatch"),
        (None, "B", False, "request has no tenant"),
    ],
)
def test_denial_reason_names_the_actual_cause(
    request_tenant: str | None, resource_tenant: str | None, declared_global: bool, fragment: str
) -> None:
    reason = tenant_scope_denial_reason(
        request_tenant, resource_tenant, allow_unscoped=False, resource_is_global=declared_global
    )
    assert reason is not None and fragment in reason


def test_global_declaration_defaults_closed_and_is_strictly_typed() -> None:
    assert MiddlewareExecutionSubjectFacet().resource_is_global is False
    with pytest.raises(ValidationError):
        MiddlewareExecutionSubjectFacet(resource_is_global="true")


def test_runtime_state_cannot_declare_a_resource_global() -> None:
    subject = subject_from_runtime_state({"tenant_id": "A", "resource_is_global": True})
    assert subject.resource_is_global is False


@pytest.mark.asyncio
async def test_defense_plugin_denies_tenantless_resource_before_inspection() -> None:
    action, reason, calls = await _inspect(tenant_id="A")
    assert action is HookAction.BLOCK
    assert "tenant scope" in reason and "not declared global" in reason
    assert calls == 0


@pytest.mark.asyncio
async def test_defense_plugin_allows_declared_global_resource() -> None:
    action, _, calls = await _inspect(tenant_id="A", resource_is_global=True)
    assert action is HookAction.ALLOW
    assert calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("resource_tenant", ["A", "B"])
async def test_defense_plugin_denies_global_declaration_on_a_tenant_resource(resource_tenant: str) -> None:
    action, reason, calls = await _inspect(tenant_id="A", resource_tenant_id=resource_tenant, resource_is_global=True)
    assert action is HookAction.BLOCK
    assert "declared global carries a tenant" in reason
    assert calls == 0


@pytest.mark.asyncio
async def test_defense_plugin_global_declaration_does_not_help_a_request_without_tenant() -> None:
    action, _, calls = await _inspect(resource_tenant_id="B", resource_is_global=True)
    assert action is HookAction.BLOCK
    assert calls == 0
