# © Artur Czarnecki. All rights reserved.

"""APP-CON-1 — ApplicationHost mounted on Nexus middleware pipeline."""

from __future__ import annotations

import pytest
from intergrax.applications._shared.harness_host_composition import (
    resolve_harness_host_middleware_pipeline,
)
from intergrax.applications._shared.harness_host_runtime import build_harness_host_runtime
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.contracts.execution_identity import require_active_execution_identity
from intergrax.runtime.governance.active_execution_governance_identity import (
    ActiveExecutionGovernanceIdentity,
    bind_active_execution_governance_identity,
    reset_active_execution_governance_identity,
)
from intergrax.runtime.hooks.hook_context import HookAction, HookContext, HookResult
from intergrax.runtime.hooks.hook_point import HookPoint
from intergrax.runtime.middleware.pipeline import MiddlewarePipeline
from intergrax.runtime.task.task import Task, TaskContext
from testing_support.graph_execution_context import bound_graph_execution_context

from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.no_ci]


class _BlockSelectionHost:
    def on_hook(self, point: HookPoint, context: HookContext) -> HookResult | None:
        if point == HookPoint.BEFORE_AGENT_SELECTION:
            return HookResult(action=HookAction.BLOCK, reason="test_block")
        return None


def test_build_harness_host_runtime_mounts_application_host() -> None:
    manifest = ApplicationManifest.lab(
        app_id="host_wiring_test",
        name="Host Wiring Test",
        route_prefix="/v1/host_wiring_test",
        env_prefix="HOST_WIRING_TEST_",
        agents=[AgentBinding.mount(EchoAgent, contract_id="echo", capabilities=["echo.basic"])],
    )
    environment = ApplicationEnvironmentProfile.lab_defaults(profile_id="host_wiring_test.lab")
    runtime = build_harness_host_runtime(
        manifest,
        environment,
        use_in_memory_trace=True,
        application_host=_BlockSelectionHost(),
    )
    pipeline = resolve_harness_host_middleware_pipeline(runtime)
    assert isinstance(pipeline, MiddlewarePipeline)
    names = [mw.name for mw in pipeline._middleware]  # noqa: SLF001
    assert "application_host" in names


@pytest.mark.asyncio
async def test_application_host_blocks_agent_selection() -> None:
    manifest = ApplicationManifest.lab(
        app_id="host_block_test",
        name="Host Block Test",
        route_prefix="/v1/host_block_test",
        env_prefix="HOST_BLOCK_TEST_",
        agents=[AgentBinding.mount(EchoAgent, contract_id="echo", capabilities=["echo.basic"])],
    )
    environment = ApplicationEnvironmentProfile.lab_defaults(profile_id="host_block_test.lab")
    runtime = build_harness_host_runtime(
        manifest,
        environment,
        use_in_memory_trace=True,
        application_host=_BlockSelectionHost(),
    )
    task = Task(
        task_id="task_b10c0000000000000000000000000001",
        tenant_id="tenant-test",
        user_id="user-test",
        message="hello",
        context=TaskContext(capability="echo.basic"),
    )
    # The plugin bootstrap target is the materialized orchestration backend itself.
    nexus_loop = runtime._internal_composition.plugin_bootstrap_target  # noqa: SLF001
    with bound_graph_execution_context():
        run_id, attempt_id = require_active_execution_identity()
        token = bind_active_execution_governance_identity(
            ActiveExecutionGovernanceIdentity(
                tenant_id=task.tenant_id,
                workspace_id="w1",
                principal_id=task.user_id,
            ),
        )
        try:
            result = await nexus_loop.handle_task(task, run_id=run_id, attempt_id=attempt_id)
        finally:
            reset_active_execution_governance_identity(token)
    assert result.state.value == "failed"
