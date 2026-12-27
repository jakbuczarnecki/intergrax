# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""The invoker's host tenant boundary and the handlers' trusted run identity hold together."""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import MagicMock

import pytest
from intergrax.applications._shared.policy_wiring import wire_policy_bundle
from intergrax.applications.contracts.environment_profile import (
    ApplicationEnvironmentProfile,
    PolicyRulesProfile,
)
from intergrax.contracts.agent_run import RequestIdentity
from intergrax.runtime.nexus.errors.tool_scope_violation_error import (
    TOOL_HOST_TENANT_MISMATCH,
    ToolHostTenantViolationError,
)
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.runtime.nexus.tools.registry_tool_executor import RegistryToolExecutor
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.providers.platform.bundle import register_platform_tools
from intergrax.tools.providers.platform.contracts import PlatformEvaluateFeatureFlagInput
from intergrax.tools.registry.runtime import ToolRegistry
from intergrax.tools.registry.wiring import ToolWiringContext
from testing_support.builder import build_runtime_state_for_tests, canonical_governed_execution_scope

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_TOOL_ID = "platform.evaluate_feature_flag"


def _evaluate_flag(*, run_tenant: str, backend: MagicMock):
    """Invoke the flag tool on wiring bound to ``tenant-a`` for a run of ``run_tenant``."""
    registry = ToolRegistry()
    register_platform_tools(registry, ToolWiringContext(feature_flag_backend=backend, tenant_id="tenant-a"))
    invoker = RuntimeToolInvoker(registry=registry, executor=RegistryToolExecutor(registry))
    environment = ApplicationEnvironmentProfile.lab_defaults(profile_id="wired-identity-test").model_copy(
        update={
            "policy_rules": PolicyRulesProfile(
                inline_rules=[
                    {
                        "rule_id": "wired_identity_test.allow",
                        "handler_id": "deny_tool",
                        "resource_kind": "tool",
                        "resource_id": _TOOL_ID,
                        "action": "allow",
                    }
                ],
                policy_enforcement_mode="enforce",
            )
        }
    )
    state = build_runtime_state_for_tests(run_id="wired_identity")
    state = replace(
        state,
        context=replace(
            state.context, config=replace(state.context.config, policy_bundle=wire_policy_bundle(environment))
        ),
        request=replace(
            state.request,
            tenant_id=run_tenant,
            canonical_identity=RequestIdentity(tenant_id=run_tenant, user_id="user-1"),
        ),
    )
    request = ToolExecutionRequest(
        run_id="wired_identity",
        step_id="step/1",
        tool_id=_TOOL_ID,
        input=PlatformEvaluateFeatureFlagInput(flag_key="f", tenant_id=run_tenant, user_id="user-1"),
    )
    with canonical_governed_execution_scope(
        "wired_identity", governance_tenant_id=run_tenant, governance_principal_id="test-user"
    ):
        return invoker.invoke(state=state, agent_id="agent", request=request)


def test_run_of_the_wiring_tenant_acts_under_its_canonical_identity() -> None:
    backend = MagicMock()
    backend.evaluate.return_value = MagicMock(key="f", enabled=True, variant="on", metadata={})

    result = _evaluate_flag(run_tenant="tenant-a", backend=backend)

    assert result.success is True
    backend.evaluate.assert_called_once_with("f", tenant_id="tenant-a", user_id="user-1")


def test_run_of_another_tenant_is_refused_before_the_identity_is_used() -> None:
    backend = MagicMock()

    with pytest.raises(ToolHostTenantViolationError) as refused:
        _evaluate_flag(run_tenant="tenant-b", backend=backend)

    assert refused.value.reason == TOOL_HOST_TENANT_MISMATCH
    assert backend.mock_calls == []
