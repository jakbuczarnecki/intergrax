# © Artur Czarnecki. All rights reserved.

"""ME-14 canonical tool execution via public ``HarnessHostRuntime.execution``."""

from __future__ import annotations

from pathlib import Path

from intergrax.applications._shared.application_owned_tool_conformance import (
    application_owned_tool_declarations,
)
from intergrax.applications._shared.harness_host_runtime import build_harness_host_runtime
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.runtime.task.task import Task, TaskContext, TaskResult, TaskState
from intergrax.skills.registry.profile import SkillProfile
from intergrax.tools.registry import ToolProfile, ToolRegistry

from testing_support.builder import FakeLLMAdapter
from testing_support.me14_tool_proof.agent import Me14ToolProofAgent
from testing_support.me14_tool_proof.contract import ME14_PROOF_AGENT_ID

ME14_PROOF_TENANT = "tenant-me14"


def me14_tool_proof_manifest(tool_logical_id: str) -> ApplicationManifest:
    return ApplicationManifest.lab(
        app_id="me14_tool_proof",
        name="ME-14 Tool Proof",
        route_prefix="/v1/me14_tool_proof",
        env_prefix="ME14_TOOL_PROOF_",
        agents=[
            AgentBinding.mount(
                Me14ToolProofAgent,
                contract_id=ME14_PROOF_AGENT_ID,
                builder_key=ME14_PROOF_AGENT_ID,
                requires_uaep=True,
                tool_allowlist_extra=[tool_logical_id],
            ),
        ],
        application_owned_tools=application_owned_tool_declarations([tool_logical_id]),
    )


def me14_tool_proof_environment(tool_logical_id: str) -> ApplicationEnvironmentProfile:
    return ApplicationEnvironmentProfile.lab_defaults(
        profile_id="me14.tool_proof",
        harness_tools=False,
    ).model_copy(
        update={
            "tool_profile": ToolProfile(enabled=[tool_logical_id]),
            "skill_profile": SkillProfile(enabled=[]),
        },
    )


def build_me14_proof_agent(**_: object) -> Me14ToolProofAgent:
    from testing_support.canonical_me14_echo_tool import ME14_TOOL_LOGICAL_ID

    return Me14ToolProofAgent(tool_id=ME14_TOOL_LOGICAL_ID)


async def run_me14_tool_host_execution(
    *,
    registry: ToolRegistry,
    tool_logical_id: str,
    tmp_path: Path,
) -> TaskResult:
    """Execute ME-14 proof task via public ``HarnessHostRuntime.execution`` only."""
    manifest = me14_tool_proof_manifest(tool_logical_id)
    environment = me14_tool_proof_environment(tool_logical_id)
    host_runtime = build_harness_host_runtime(
        manifest,
        environment,
        tenant_id=ME14_PROOF_TENANT,
        trace_db_path=tmp_path / "trace.db",
        runtime_events_db_path=tmp_path / "runtime_events.db",
        application_tool_registry=registry,
        llm_adapter=FakeLLMAdapter(),
    )
    task = Task(
        tenant_id=ME14_PROOF_TENANT,
        user_id="me14-proof-user",
        message="invoke-me14-tool",
        agent_id=ME14_PROOF_AGENT_ID,
        context=TaskContext(capability="me14.tool.invoke"),
    )
    return await host_runtime.execution.execute(task)


async def execute_me14_tool_via_host_execution_engine(
    *,
    registry: ToolRegistry,
    tool_logical_id: str,
    tmp_path: Path,
) -> tuple[str, str, str | None]:
    """Returns ``(tool_id, execution_output, task_id)`` via ``HostTaskExecution.execute``."""
    result = await run_me14_tool_host_execution(
        registry=registry,
        tool_logical_id=tool_logical_id,
        tmp_path=tmp_path,
    )
    assert result.state is TaskState.COMPLETED
    assert result.answer is not None
    return tool_logical_id, result.answer, str(result.task_id) if result.task_id else None


__all__ = [
    "ME14_PROOF_AGENT_ID",
    "Me14ToolProofAgent",
    "build_me14_proof_agent",
    "execute_me14_tool_via_host_execution_engine",
    "me14_tool_proof_environment",
    "me14_tool_proof_manifest",
    "run_me14_tool_host_execution",
]
