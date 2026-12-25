# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.contracts.codecraft_profile import CodeCraftProfile
from intergrax.runtime.codecraft.trace import (
    CODECRAFT_STEP_DISPOSED,
    CODECRAFT_STEP_EXEC,
    CODECRAFT_STEP_SESSION_OPENED,
    CODECRAFT_STEP_STATIC_GATE,
    CodeCraftTraceEmitter,
)
from intergrax.runtime.nexus.tracing.trace_models import TraceComponent
from intergrax.runtime.sandbox.session import SandboxSession
from intergrax.tools.core.contracts import ToolIsolationRequirement
from intergrax.tools.providers.codecraft.bundle import register_codecraft_tools
from intergrax.tools.providers.codecraft.contracts import CodeCraftRunToolInput
from intergrax.tools.providers.codecraft.service import codecraft_run
from intergrax.tools.registry.bootstrap import register_default_tools, reset_default_tools_bootstrap
from intergrax.tools.registry.catalog import clear_tool_catalog, get_bundle, list_catalog_tool_ids
from intergrax.tools.registry.factory import build_registry_from_profile
from intergrax.tools.registry.profile import ToolProfile
from intergrax.tools.registry.runtime import ToolRegistry
from intergrax.tools.registry.wiring import ToolWiringContext
from testing_support.codecraft_execution_environment import codecraft_sandbox_execution_profile

pytestmark = pytest.mark.unit


@pytest.fixture
def sandbox_session(tmp_path: Path) -> SandboxSession:
    return SandboxSession.create(
        tmp_path,
        tenant_id="tenant-1",
        task_id="task-1",
        allowed_operations=frozenset({"echo", "write_file", "read_file", "list_files", "run_python", "run_script"}),
    )


@pytest.fixture(autouse=True)
def _clean_catalog() -> None:
    clear_tool_catalog()
    reset_default_tools_bootstrap()
    yield
    clear_tool_catalog()
    reset_default_tools_bootstrap()


def test_codecraft_run_denied_without_profile() -> None:
    out = codecraft_run(
        ToolWiringContext(),
        CodeCraftRunToolInput(code="print(1)"),
    )
    assert out.result.success is False
    assert out.result.error == "codecraft_profile_missing"


def test_codecraft_run_denied_when_mode_disabled(sandbox_session: SandboxSession) -> None:
    profile = CodeCraftProfile(mode="disabled")
    ctx = ToolWiringContext(
        sandbox_session=sandbox_session, run_tenant_id=sandbox_session.tenant_id, extras={"codecraft_profile": profile}
    )
    out = codecraft_run(ctx, CodeCraftRunToolInput(code="print(1)"))
    assert out.result.success is False
    assert out.result.error == "codecraft_mode_disabled"


def test_codecraft_run_static_gate_blocks_forbidden_import(sandbox_session: SandboxSession) -> None:
    profile = CodeCraftProfile(mode="autonomous")
    ctx = ToolWiringContext(
        sandbox_session=sandbox_session, run_tenant_id=sandbox_session.tenant_id, extras={"codecraft_profile": profile}
    )
    out = codecraft_run(
        ctx,
        CodeCraftRunToolInput(
            code="import os\nprint('nope')\n",
            tenant_id="tenant-1",
            task_id="task-1",
        ),
    )
    assert out.result.success is False
    assert "forbidden_import" in out.result.static_gate.rule_ids
    assert out.trace_event_count >= 3


def test_codecraft_run_denied_without_sandbox_in_autonomous_mode() -> None:
    profile = CodeCraftProfile(mode="autonomous")
    ctx = ToolWiringContext(
        extras={
            "codecraft_profile": profile,
            "effective_environment_profile": codecraft_sandbox_execution_profile(),
        },
    )
    out = codecraft_run(ctx, CodeCraftRunToolInput(code="print('ok')\n"))
    assert out.result.success is False
    assert out.result.error == "codecraft_execution_scope_unavailable"


def test_codecraft_run_denied_without_execution_environment_authority(
    sandbox_session: SandboxSession,
) -> None:
    profile = CodeCraftProfile(mode="autonomous", forbidden_imports=["os", "subprocess"])
    ctx = ToolWiringContext(
        sandbox_session=sandbox_session, run_tenant_id=sandbox_session.tenant_id, extras={"codecraft_profile": profile}
    )
    out = codecraft_run(
        ctx,
        CodeCraftRunToolInput(code="print('blocked')\n", tenant_id="tenant-1", task_id="task-1"),
    )
    assert out.result.success is False
    assert out.result.error == "execution_environment_authority_unavailable"


def test_codecraft_run_executes_in_sandbox(sandbox_session: SandboxSession) -> None:
    profile = CodeCraftProfile(mode="autonomous", forbidden_imports=["os", "subprocess"])
    ctx = ToolWiringContext(
        sandbox_session=sandbox_session,
        run_tenant_id=sandbox_session.tenant_id,
        extras={
            "codecraft_profile": profile,
            "effective_environment_profile": codecraft_sandbox_execution_profile(),
        },
    )
    out = codecraft_run(
        ctx,
        CodeCraftRunToolInput(code="print('crafted')\n", tenant_id="tenant-1", task_id="task-1"),
    )
    assert out.result.success is True
    assert "crafted" in out.result.stdout
    assert out.result.sandbox_session_id == sandbox_session.session_id
    assert out.result.verdict == "promote"
    assert out.trace_event_count >= 4


def test_codecraft_run_cloud_tier_requires_hosted_sandbox(sandbox_session: SandboxSession) -> None:
    profile = CodeCraftProfile(
        mode="autonomous",
        isolation_tier="cloud",
        forbidden_imports=["os", "subprocess"],
    )
    ctx = ToolWiringContext(
        sandbox_session=sandbox_session,
        run_tenant_id=sandbox_session.tenant_id,
        extras={"codecraft_profile": profile},
    )
    out = codecraft_run(
        ctx,
        CodeCraftRunToolInput(code="print('cloud-fallback')\n", tenant_id="tenant-1", task_id="task-1"),
    )
    assert out.result.success is False
    assert out.result.error == "isolation_requirement_unsatisfied"


def test_codecraft_dry_run_skips_exec(sandbox_session: SandboxSession) -> None:
    profile = CodeCraftProfile(mode="dry_run")
    ctx = ToolWiringContext(
        sandbox_session=sandbox_session, run_tenant_id=sandbox_session.tenant_id, extras={"codecraft_profile": profile}
    )
    out = codecraft_run(ctx, CodeCraftRunToolInput(code="print('skip me')\n"))
    assert out.result.success is True
    assert out.result.stdout == ""


def test_codecraft_assist_only_returns_code(sandbox_session: SandboxSession) -> None:
    profile = CodeCraftProfile(mode="assist_only")
    ctx = ToolWiringContext(
        sandbox_session=sandbox_session, run_tenant_id=sandbox_session.tenant_id, extras={"codecraft_profile": profile}
    )
    code = "print('helper')\n"
    out = codecraft_run(ctx, CodeCraftRunToolInput(code=code))
    assert out.result.success is True
    assert out.result.structured_output.get("code") == code


@pytest.mark.parametrize("mode", ["disabled", "dry_run", "assist_only"])
def test_codecraft_early_modes_refuse_caller_tenant_mismatch(mode: str, sandbox_session: SandboxSession) -> None:
    profile = CodeCraftProfile(mode=mode)  # type: ignore[arg-type]
    ctx = ToolWiringContext(
        sandbox_session=sandbox_session, run_tenant_id=sandbox_session.tenant_id, extras={"codecraft_profile": profile}
    )
    out = codecraft_run(ctx, CodeCraftRunToolInput(code="print(1)\n", tenant_id="other-tenant"))
    assert out.result.success is False
    assert out.result.error == "codecraft_tenant_mismatch"
    assert out.trace_event_count == 0


@pytest.mark.parametrize("mode", ["disabled", "dry_run", "assist_only"])
def test_codecraft_early_modes_without_trusted_tenant_return_typed_result(mode: str) -> None:
    profile = CodeCraftProfile(mode=mode)  # type: ignore[arg-type]
    ctx = ToolWiringContext(extras={"codecraft_profile": profile})
    out = codecraft_run(ctx, CodeCraftRunToolInput(code="print(1)\n"))
    assert out.result.success is False
    expected = "codecraft_mode_disabled" if mode == "disabled" else "codecraft_execution_scope_unavailable"
    assert out.result.error == expected
    assert out.trace_event_count == 0


def test_codecraft_early_mode_trace_uses_trusted_tenant(sandbox_session: SandboxSession) -> None:
    profile = CodeCraftProfile(mode="dry_run")
    ctx = ToolWiringContext(
        sandbox_session=sandbox_session, run_tenant_id=sandbox_session.tenant_id, extras={"codecraft_profile": profile}
    )
    out = codecraft_run(ctx, CodeCraftRunToolInput(code="print(1)\n", tenant_id="tenant-1"))
    assert out.result.success is True
    assert out.trace_event_count > 0


def test_codecraft_tool_registered_in_catalog() -> None:
    register_default_tools()
    assert "codecraft.run" in list_catalog_tool_ids()
    bundle = get_bundle("codecraft")
    assert bundle is not None
    assert "codecraft.run" in bundle.tool_ids
    assert "codecraft.start" in bundle.tool_ids


def test_codecraft_run_contract_declares_sandbox_isolation() -> None:
    registry = ToolRegistry()
    register_codecraft_tools(registry, ToolWiringContext())
    contract = registry.get("codecraft.run").contract
    assert contract.isolation_requirement is ToolIsolationRequirement.SANDBOX


def test_build_registry_enables_codecraft_tool(sandbox_session: SandboxSession) -> None:
    register_default_tools()
    profile = CodeCraftProfile(mode="autonomous")
    ctx = ToolWiringContext(
        sandbox_session=sandbox_session,
        run_tenant_id=sandbox_session.tenant_id,
        extras={"codecraft_profile": profile},
    )
    registry = build_registry_from_profile(ToolProfile(enabled=["codecraft.run"]), ctx=ctx)
    assert registry.has("codecraft.run")


def test_trace_emitter_uses_codecraft_component() -> None:
    emitter = CodeCraftTraceEmitter(run_id="run-1")
    evt = emitter.session_opened(
        craft_id="craft-1",
        mode="autonomous",
        tenant_id="t",
        task_id="task",
    )
    assert evt.component is TraceComponent.CODECRAFT
    assert evt.step == CODECRAFT_STEP_SESSION_OPENED
    gate_evt = emitter.static_gate(
        craft_id="craft-1",
        mode="autonomous",
        passed=False,
        rule_ids=("forbidden_import",),
        tenant_id="t",
        task_id="task",
    )
    assert gate_evt.step == CODECRAFT_STEP_STATIC_GATE
    exec_evt = emitter.exec_completed(
        craft_id="craft-1",
        mode="autonomous",
        sandbox_session_id="sbox-1",
        exit_code=0,
        success=True,
        tenant_id="t",
        task_id="task",
    )
    assert exec_evt.step == CODECRAFT_STEP_EXEC
    disposed_evt = emitter.disposed(
        craft_id="craft-1",
        mode="autonomous",
        tenant_id="t",
        task_id="task",
    )
    assert disposed_evt.step == CODECRAFT_STEP_DISPOSED
    assert len(emitter.events) == 5


def test_register_codecraft_tools_on_registry(sandbox_session: SandboxSession) -> None:
    ctx = ToolWiringContext(sandbox_session=sandbox_session, run_tenant_id=sandbox_session.tenant_id)
    registry = ToolRegistry()
    register_codecraft_tools(registry, ctx)
    assert registry.has("codecraft.run")


def test_resolve_codecraft_profile_task_metadata_narrows_mode() -> None:
    from intergrax.runtime.codecraft.orchestrator import resolve_codecraft_profile

    base = CodeCraftProfile(mode="autonomous")
    ctx = ToolWiringContext(
        extras={
            "codecraft_profile": base,
            "task_metadata": {"codecraft_mode": "supervised"},
        },
    )
    profile = resolve_codecraft_profile(ctx)
    assert profile is not None
    assert profile.mode == "supervised"


def test_resolve_codecraft_profile_rejects_mode_expansion() -> None:
    from intergrax.runtime.codecraft.orchestrator import resolve_codecraft_profile

    base = CodeCraftProfile(mode="disabled")
    ctx = ToolWiringContext(
        extras={
            "codecraft_profile": base,
            "task_metadata": {"codecraft_mode": "supervised"},
        },
    )
    assert resolve_codecraft_profile(ctx) is None
