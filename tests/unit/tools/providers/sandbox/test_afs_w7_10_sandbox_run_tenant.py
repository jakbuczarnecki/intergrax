# © Artur Czarnecki. All rights reserved.

"""AFS-W7-10 / EX-D4-04: a run of one tenant never reaches a sandbox session of another."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from intergrax.applications._shared.policy_wiring import wire_policy_bundle
from intergrax.applications.contracts.environment_profile import (
    ApplicationEnvironmentProfile,
    PolicyRulesProfile,
)
from intergrax.applications.contracts.environment_profile.bundles import IsolationBundle
from intergrax.applications.contracts.environment_profile.sub_profiles import SandboxProfile
from intergrax.contracts.codecraft_profile import CodeCraftProfile
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.runtime.nexus.tools.registry_tool_executor import RegistryToolExecutor
from intergrax.runtime.sandbox.isolation_gate import sandbox_availability_provider
from intergrax.runtime.sandbox.session import SandboxSession
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.providers.codecraft.contracts import CodeCraftRunToolInput
from intergrax.tools.providers.codecraft.service import codecraft_run
from intergrax.tools.providers.sandbox.bundle import register_sandbox_tools
from intergrax.tools.providers.sandbox.contracts import (
    CodeExecInput,
    SandboxExecInput,
    SandboxListOperationsInput,
)
from intergrax.tools.providers.sandbox.extended_service import code_exec, sandbox_list_operations
from intergrax.tools.providers.sandbox.service import sandbox_exec
from intergrax.tools.registry.runtime import ToolRegistry
from intergrax.tools.registry.wiring import ToolWiringContext
from testing_support.builder import build_runtime_state_for_tests, canonical_governed_execution_scope
from testing_support.codecraft_execution_environment import codecraft_sandbox_execution_profile

pytestmark = pytest.mark.unit


def _environment() -> ApplicationEnvironmentProfile:
    profile = ApplicationEnvironmentProfile.lab_defaults(profile_id="sandbox-tenant-test")
    return profile.model_copy(
        update={
            "isolation": IsolationBundle(sandbox=SandboxProfile(enable_exec_tool=True)),
            "policy_rules": PolicyRulesProfile(
                inline_rules=[
                    {
                        "rule_id": "sandbox_tenant_test.allow",
                        "handler_id": "deny_tool",
                        "resource_kind": "tool",
                        "resource_id": "sandbox.exec",
                        "action": "allow",
                    }
                ],
                policy_enforcement_mode="enforce",
            ),
        },
    )


def _run_echo(tmp_path: Path, *, session_tenant: str, run_tenant: str):
    session = SandboxSession.create(tmp_path, tenant_id=session_tenant, task_id="task-1")
    environment = _environment()
    ctx = ToolWiringContext(sandbox_session=session, extras={"effective_environment_profile": environment})
    registry = ToolRegistry()
    register_sandbox_tools(registry, ctx)
    invoker = RuntimeToolInvoker(
        registry=registry,
        executor=RegistryToolExecutor(registry),
        sandbox_availability=sandbox_availability_provider(ctx),
    )
    state = build_runtime_state_for_tests(run_id="sbox_run")
    config = replace(state.context.config, policy_bundle=wire_policy_bundle(environment))
    state = replace(
        state,
        context=replace(state.context, config=config),
        request=replace(state.request, tenant_id=run_tenant),
    )
    request = ToolExecutionRequest(
        run_id="sbox_run",
        step_id="step/1",
        tool_id="sandbox.exec",
        input=SandboxExecInput(operation="echo", payload={"message": "hi"}),
    )
    with canonical_governed_execution_scope(
        "sbox_run",
        governance_tenant_id=run_tenant,
        governance_principal_id="test-user",
    ):
        return invoker.invoke(state=state, agent_id="agent", request=request)


def test_run_of_another_tenant_is_refused_the_session(tmp_path: Path) -> None:
    result = _run_echo(tmp_path, session_tenant="tenant-a", run_tenant="tenant-b")

    assert result.output is not None
    assert result.output.success is False
    assert result.output.error == "sandbox_tenant_mismatch"
    assert result.output.session_id is None or result.output.session_id == ""


@pytest.mark.parametrize("label", ["tenant-a", "harness"])
def test_run_of_the_session_tenant_uses_the_session(tmp_path: Path, label: str) -> None:
    result = _run_echo(tmp_path, session_tenant=label, run_tenant=label)

    assert result.output is not None
    assert result.output.success is True
    assert result.output.output["message"] == "hi"


@pytest.mark.parametrize(
    ("session_tenant", "run_tenant", "code"),
    [
        ("tenant-a", "tenant-b", "sandbox_tenant_mismatch"),
        ("harness", "tenant-a", "sandbox_tenant_mismatch"),
        ("tenant-a", None, "sandbox_run_tenant_missing"),
        ("tenant-a", " ", "sandbox_run_tenant_missing"),
        ("", "tenant-a", "sandbox_session_tenant_missing"),
    ],
)
def test_every_sandbox_operation_fails_closed(
    tmp_path: Path, session_tenant: str, run_tenant: str | None, code: str
) -> None:
    session = SandboxSession.create(tmp_path, tenant_id="placeholder", task_id="task-1")
    object.__setattr__(session, "tenant_id", session_tenant)
    ctx = ToolWiringContext(
        sandbox_session=session,
        run_tenant_id=run_tenant,
        extras={"effective_environment_profile": _environment()},
    )

    executed = sandbox_exec(ctx, SandboxExecInput(operation="echo", payload={"message": "hi"}))
    ran = code_exec(ctx, CodeExecInput(code="print(1)"))

    assert (executed.success, executed.error) == (False, code)
    assert (ran.success, ran.error) == (False, code)
    with pytest.raises(RuntimeError, match=code):
        sandbox_list_operations(ctx, SandboxListOperationsInput())
    assert session.audit_log == []


@pytest.mark.parametrize(("run_tenant", "allowed"), [("tenant-b", False), (None, False), ("tenant-a", True)])
def test_codecraft_writes_only_into_a_session_of_the_run_tenant(
    tmp_path: Path, run_tenant: str | None, allowed: bool
) -> None:
    session = SandboxSession.create(
        tmp_path,
        tenant_id="tenant-a",
        task_id="task-1",
        allowed_operations=frozenset({"write_file", "run_python"}),
    )
    profile = CodeCraftProfile(mode="autonomous")
    ctx = ToolWiringContext(
        sandbox_session=session,
        run_tenant_id=run_tenant,
        extras={
            "codecraft_profile": profile,
            "effective_environment_profile": codecraft_sandbox_execution_profile(),
        },
    )

    out = codecraft_run(ctx, CodeCraftRunToolInput(code="print('hi')"))

    assert out.result.success is allowed, out.result.error
    assert bool(session.audit_log) is allowed
