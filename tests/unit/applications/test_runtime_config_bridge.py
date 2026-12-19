# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from intergrax.applications._shared.runtime_config_bridge import apply_policy_bundle_to_runtime_config
from intergrax.runtime.nexus.config import RuntimeConfig
from intergrax.runtime.nexus.policy.tool_policy_resolution_adapter import (
    resolve_allowed_tools_from_runtime_config,
)
from intergrax.runtime.policy.policy_bundle import RuntimePolicyBundle
from intergrax.runtime.tools.scope_policy import StaticToolScopePolicy

pytestmark = pytest.mark.gate


def test_apply_policy_bundle_sets_runtime_config_fields() -> None:
    bundle = RuntimePolicyBundle()
    config = RuntimeConfig(llm_adapter=MagicMock())
    updated = apply_policy_bundle_to_runtime_config(config, bundle)
    assert updated.policy_bundle is bundle


def test_apply_policy_bundle_sets_tool_scope_when_present() -> None:
    scope = StaticToolScopePolicy(allowed_tools={"websearch.query"})
    bundle = RuntimePolicyBundle(tool_access=scope)
    config = RuntimeConfig(llm_adapter=MagicMock())
    updated = apply_policy_bundle_to_runtime_config(config, bundle)
    assert updated.tool_scope_policy is scope


def test_nexus_adapter_delegates_to_neutral_resolver() -> None:
    scope = StaticToolScopePolicy(allowed_tools={"a.tool"})
    config = RuntimeConfig(
        llm_adapter=MagicMock(),
        policy_bundle=RuntimePolicyBundle(tool_access=scope),
    )
    assert resolve_allowed_tools_from_runtime_config(config) == ["a.tool"]


# --- AFS-W7-06 TEN re-entry: TEN-01 (G-09) and TEN-04 (A8-017, ruling R1) ---


def _strict_online_registry_env():
    from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
    from intergrax.applications.contracts.execution_mode import ExecutionMode

    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="bridge.ten01")
    env = env.model_copy(update={"execution_mode": ExecutionMode.STRICT})
    return env.model_copy(
        update={
            "context_profile": env.context_profile.model_copy(update={"enable_rag": False}),
            "evaluation_profile": env.evaluation_profile.model_copy(
                update={"online_registry_enabled": True, "shadow_eval_enabled": True}
            ),
        }
    )


def _materialize(env, tenant_id, tool_wiring_context=None):
    from intergrax.agents.reference_harness import LabHarnessContext
    from intergrax.applications._shared.runtime_config_bridge import materialize_runtime_config
    from testing_support.builder import FakeLLMAdapter, build_runtime_request_for_tests

    request = build_runtime_request_for_tests(
        seed="bridge-ten",
        tenant_id=tenant_id,
        agent_id="echo",
        user_id="user-1",
        session_id="session-1",
        message="hello",
    )
    harness = LabHarnessContext(
        policy_bundle=RuntimePolicyBundle(),
        tool_wiring_context=tool_wiring_context,
    )
    return materialize_runtime_config(request, harness, env, llm_adapter=FakeLLMAdapter())


@pytest.mark.parametrize("tenant_id", [None, "", "   "])
def test_materialize_strict_online_registry_blank_tenant_fails_closed(tenant_id) -> None:
    from intergrax.applications._shared.evaluation_assembly_resolver import EvaluationAssemblyError

    with pytest.raises(EvaluationAssemblyError):
        _materialize(_strict_online_registry_env(), tenant_id)


def test_materialize_strict_online_registry_scoped_tenant_uses_tenant_scoped_registry() -> None:
    from intergrax.runtime.architecture.online_evaluation_registry import (
        TenantScopedOnlineEvaluationRegistry,
    )

    config = _materialize(_strict_online_registry_env(), "tenant-a")
    assert isinstance(config.evaluation_registry, TenantScopedOnlineEvaluationRegistry)


def test_materialize_rejects_tool_wiring_tenant_mismatch_a8_017() -> None:
    from intergrax.tools.providers.storage.service import TenantScopeRequiredError
    from intergrax.tools.registry.wiring import ToolWiringContext

    with pytest.raises(TenantScopeRequiredError):
        _materialize(
            _strict_online_registry_env(),
            "tenant-b",
            ToolWiringContext(tenant_id="tenant-a"),
        )


def test_materialize_accepts_matching_tool_wiring_tenant_a8_017() -> None:
    from intergrax.tools.registry.wiring import ToolWiringContext

    wiring = ToolWiringContext(tenant_id="tenant-a")
    config = _materialize(_strict_online_registry_env(), "tenant-a", wiring)
    assert config.tool_wiring_context is wiring
