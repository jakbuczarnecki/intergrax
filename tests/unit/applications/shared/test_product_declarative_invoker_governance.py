# © Artur Czarnecki. All rights reserved.

"""AFS-W7-05: a product host in a non-strict mode still authorizes declarative tools per agent grant."""

from __future__ import annotations

import asyncio

import pytest
from intergrax.applications._shared.application_composition_context import composition_for_factory_context
from intergrax.applications._shared.declarative_tool_wiring import build_declarative_invoker_for_application_host
from intergrax.applications._shared.tool_wiring import ApplicationToolWiring
from intergrax.applications._shared.wiring import build_application_registry
from intergrax.applications.contracts.application_host import ApplicationProfile
from intergrax.applications.contracts.build_context import ApplicationBuildContext
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.contracts.agent_runtime_governance import GovernanceAuditEvent, GovernanceAuditSinkPort
from intergrax.contracts.execution_identity import require_active_execution_id
from intergrax.runtime.execution.active_execution_budget import (
    bind_root_execution_budget,
    reset_active_execution_budget,
)
from intergrax.runtime.execution.budget.ledger import create_execution_budget_ledger
from intergrax.runtime.governance.active_execution_governance_identity import (
    ActiveExecutionGovernanceIdentity,
    bind_active_execution_governance_identity,
    reset_active_execution_governance_identity,
)
from intergrax.runtime.policy.policy_bundle import RuntimePolicyBundle
from intergrax.skills.contracts.skill_profile import SkillProfile
from intergrax.tools.contracts.tool_profile import ToolProfile
from intergrax.tools.core.contracts import ToolContract
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.registry import ToolRegistry
from intergrax.tools.registry.wiring import ToolWiringContext
from pydantic import BaseModel
from testing_support.builder import (
    canonical_execution_identity_scope,
    canonical_run_id_for_tests,
    canonical_task_id_for_tests,
)

from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_TENANT = "tenant-w7-05"
_GRANTED_TOOL = "echo.basic.read"
_UNGRANTED_TOOL = "other.read"


class _In(BaseModel):
    value: int = 1


class _Out(BaseModel):
    value: int


class _Handler:
    def execute(self, request: ToolExecutionRequest[_In]) -> _Out:
        return _Out(value=request.input.value)


def _contract(tool_id: str, category: str) -> ToolContract:
    return ToolContract(
        tool_id=tool_id,
        name=tool_id,
        description="w7-05 probe",
        input_schema=_In,
        output_schema=_Out,
        side_effects=False,
        error_mapping={},
        category=category,
    )


def _environment(profile: ApplicationProfile, mode: ExecutionMode) -> ApplicationEnvironmentProfile:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="afs.w7.05.decl")
    env.application_profile = profile
    env.execution_mode = mode
    return env


def _build(profile: ApplicationProfile, mode: ExecutionMode, *, audit_sink: GovernanceAuditSinkPort | None = None):
    manifest = ApplicationManifest.lab(
        app_id="afs_w7_05_decl",
        name="AFS W7 05 Decl",
        route_prefix="/v1/afs_w7_05",
        env_prefix="AFS_W7_05_",
        agents=[AgentBinding.mount(EchoAgent, contract_id="echo", capabilities=["echo.basic"])],
    )
    build_ctx = ApplicationBuildContext.for_manifest(manifest)
    composition = composition_for_factory_context(
        build_ctx,
        policy_bundle=RuntimePolicyBundle(),
        skill_profile=SkillProfile(enabled_bundles=["harness"]),
    )
    agent_registry = build_application_registry(manifest, build_ctx, composition=composition)
    registry = ToolRegistry()
    registry.register(_contract(_GRANTED_TOOL, "echo.basic"), _Handler())
    registry.register(_contract(_UNGRANTED_TOOL, "other"), _Handler())
    wiring = ApplicationToolWiring(
        profile=ToolProfile(enabled=[_GRANTED_TOOL, _UNGRANTED_TOOL]),
        wiring_context=ToolWiringContext(),
        registry=registry,
    )
    return build_declarative_invoker_for_application_host(
        wiring,
        _environment(profile, mode),
        manifest=manifest,
        agent_registry=agent_registry,
        tenant_id=_TENANT,
        audit_sink=audit_sink,
    )


def _invoke(invoker: object, tool_id: str) -> object:
    run_id = str(canonical_run_id_for_tests("w7-05-decl"))
    task_id = str(canonical_task_id_for_tests("w7-05-decl"))
    token = bind_active_execution_governance_identity(
        ActiveExecutionGovernanceIdentity(tenant_id=_TENANT, workspace_id="ws", principal_id="p"),
    )
    try:
        with canonical_execution_identity_scope(run_id):
            budget_token = bind_root_execution_budget(
                execution_id=require_active_execution_id(),
                ledger=create_execution_budget_ledger(None),
            )
            try:
                return _run(invoker, run_id, task_id, tool_id)
            finally:
                reset_active_execution_budget(budget_token)
    finally:
        reset_active_execution_governance_identity(token)


def _run(invoker: object, run_id: str, task_id: str, tool_id: str) -> object:
    return asyncio.run(
        invoker.invoke(  # type: ignore[attr-defined]
            tenant_id=_TENANT,
            run_id=run_id,
            task_id=task_id,
            agent_id="echo",
            tool_id=tool_id,
            args={"value": 3},
            idempotency_key="w7-05-key",
        ),
    )


def test_product_balanced_host_refuses_a_tool_outside_the_agent_grant() -> None:
    invoker = _build(ApplicationProfile.PRODUCT, ExecutionMode.BALANCED)
    assert invoker is not None
    result = _invoke(invoker, _UNGRANTED_TOOL)
    assert result.status != "success"  # type: ignore[attr-defined]
    assert "capability_not_granted" in (result.error or "")  # type: ignore[attr-defined]


def test_product_balanced_host_still_runs_a_granted_tool() -> None:
    invoker = _build(ApplicationProfile.PRODUCT, ExecutionMode.BALANCED)
    assert invoker is not None
    result = _invoke(invoker, _GRANTED_TOOL)
    assert result.status == "success"  # type: ignore[attr-defined]


def test_lab_balanced_host_is_unchanged_and_not_governed() -> None:
    invoker = _build(ApplicationProfile.LAB, ExecutionMode.BALANCED)
    assert invoker is not None
    assert invoker.tool_invoker._agent_runtime_governance is None  # type: ignore[attr-defined]
    assert _invoke(invoker, _UNGRANTED_TOOL).status == "success"  # type: ignore[attr-defined]


class _RecordingAuditSink:
    def __init__(self) -> None:
        self.events: list[GovernanceAuditEvent] = []

    def record(self, event: GovernanceAuditEvent) -> None:
        self.events.append(event)


def test_supplied_audit_sink_receives_the_governance_decisions() -> None:
    sink = _RecordingAuditSink()
    invoker = _build(ApplicationProfile.PRODUCT, ExecutionMode.BALANCED, audit_sink=sink)
    assert invoker is not None

    _invoke(invoker, _UNGRANTED_TOOL)

    assert [event.tool_id for event in sink.events] == [_UNGRANTED_TOOL]
