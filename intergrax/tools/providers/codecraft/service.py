# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""codecraft.* catalog tool services (ECC-1+)."""

from __future__ import annotations

import time
from dataclasses import replace
from uuid import uuid4

from intergrax.codecraft.contracts import CodeCraftRunInput, CraftResult, StaticGateResult
from intergrax.codecraft.static_gate import StaticCodeGate
from intergrax.runtime.codecraft.ephemeral_registry import get_ephemeral_registry_store
from intergrax.runtime.codecraft.orchestrator import CodeCraftOrchestrator, resolve_codecraft_profile
from intergrax.runtime.codecraft.ownership import (
    CodeCraftOwnershipError,
    CodeCraftSessionOwnership,
    resolve_codecraft_exec_authorization,
    resolve_codecraft_ownership,
)
from intergrax.runtime.codecraft.sandbox_resolver import resolve_craft_sandbox_with_evidence
from intergrax.runtime.codecraft.session_manager import CodeCraftSessionManager
from intergrax.runtime.codecraft.trace import CodeCraftTraceEmitter
from intergrax.tools.providers.codecraft.contracts import (
    CodeCraftDisposeToolInput,
    CodeCraftDisposeToolOutput,
    CodeCraftGetStateToolInput,
    CodeCraftGetStateToolOutput,
    CodeCraftIterateToolInput,
    CodeCraftIterateToolOutput,
    CodeCraftListEphemeralToolsInput,
    CodeCraftListEphemeralToolsOutput,
    CodeCraftPromoteToolInput,
    CodeCraftPromoteToolOutput,
    CodeCraftRunToolInput,
    CodeCraftRunToolOutput,
    CodeCraftStartToolInput,
    CodeCraftStartToolOutput,
)
from intergrax.tools.providers.sandbox.contracts import CodeExecInput
from intergrax.tools.providers.sandbox.extended_service import code_exec
from intergrax.tools.registry.wiring import ToolWiringContext

CODECRAFT_RUN_TOOL_ID = "codecraft.run"
CODECRAFT_START_TOOL_ID = "codecraft.start"
CODECRAFT_ITERATE_TOOL_ID = "codecraft.iterate"
CODECRAFT_GET_STATE_TOOL_ID = "codecraft.get_state"
CODECRAFT_DISPOSE_TOOL_ID = "codecraft.dispose"
CODECRAFT_PROMOTE_TOOL_ID = "codecraft.promote"
CODECRAFT_LIST_EPHEMERAL_TOOLS_TOOL_ID = "codecraft.list_ephemeral_tools"

CODECRAFT_TOOL_IDS: tuple[str, ...] = (
    CODECRAFT_RUN_TOOL_ID,
    CODECRAFT_START_TOOL_ID,
    CODECRAFT_ITERATE_TOOL_ID,
    CODECRAFT_GET_STATE_TOOL_ID,
    CODECRAFT_DISPOSE_TOOL_ID,
    CODECRAFT_PROMOTE_TOOL_ID,
    CODECRAFT_LIST_EPHEMERAL_TOOLS_TOOL_ID,
)


def _orchestrator(ctx: ToolWiringContext, run_id: str | None) -> CodeCraftOrchestrator:
    return CodeCraftOrchestrator(ctx, run_id=run_id or f"craft_run_{uuid4().hex[:12]}")


def codecraft_start(ctx: ToolWiringContext, params: CodeCraftStartToolInput) -> CodeCraftStartToolOutput:
    orch = _orchestrator(ctx, params.run_id)
    session, deny = orch.start(
        goal=params.goal,
        task_id=params.task_id,
        tenant_id=params.tenant_id,
        agent_id=params.agent_id,
        constraints=params.constraints,
        craft_id=params.craft_id,
        initial_code=params.initial_code,
        language=params.language,
    )
    if deny is not None:
        return CodeCraftStartToolOutput(error=deny.error, trace_event_count=orch.trace_event_count)
    return CodeCraftStartToolOutput(session=session, trace_event_count=orch.trace_event_count)


def codecraft_iterate(ctx: ToolWiringContext, params: CodeCraftIterateToolInput) -> CodeCraftIterateToolOutput:
    orch = _orchestrator(ctx, params.run_id)
    session, result = orch.iterate(
        craft_id=params.craft_id,
        task_id=params.task_id,
        tenant_id=params.tenant_id,
        agent_id=params.agent_id,
        patch_diagnostics=params.patch_diagnostics,
        timeout_s=params.timeout_s,
    )
    return CodeCraftIterateToolOutput(
        session=session,
        result=result,
        trace_event_count=orch.trace_event_count,
    )


def codecraft_get_state(ctx: ToolWiringContext, params: CodeCraftGetStateToolInput) -> CodeCraftGetStateToolOutput:
    orch = _orchestrator(ctx, params.run_id)
    try:
        ownership = resolve_codecraft_ownership(
            ctx,
            caller_tenant_id=params.tenant_id,
            caller_task_id=params.task_id,
            caller_run_id=params.run_id,
        )
    except CodeCraftOwnershipError:
        return CodeCraftGetStateToolOutput(session=None, found=False)
    session = orch.get_state(params.craft_id, ownership=ownership)
    return CodeCraftGetStateToolOutput(session=session, found=session is not None)


def codecraft_dispose(ctx: ToolWiringContext, params: CodeCraftDisposeToolInput) -> CodeCraftDisposeToolOutput:
    orch = _orchestrator(ctx, params.run_id)
    disposed = orch.dispose(
        params.craft_id,
        tenant_id=params.tenant_id,
        task_id=params.task_id,
        agent_id=params.agent_id,
    )
    return CodeCraftDisposeToolOutput(
        disposed=disposed is not None,
        craft_id=params.craft_id,
        trace_event_count=orch.trace_event_count,
    )


def codecraft_promote(ctx: ToolWiringContext, params: CodeCraftPromoteToolInput) -> CodeCraftPromoteToolOutput:
    orch = _orchestrator(ctx, params.run_id)
    result = orch.promote(
        params.craft_id,
        tenant_id=params.tenant_id,
        task_id=params.task_id,
    )
    return CodeCraftPromoteToolOutput(result=result)


def codecraft_list_ephemeral_tools(
    ctx: ToolWiringContext,
    params: CodeCraftListEphemeralToolsInput,
) -> CodeCraftListEphemeralToolsOutput:
    try:
        ownership = resolve_codecraft_ownership(
            ctx,
            caller_tenant_id=params.tenant_id,
            caller_task_id=params.task_id,
            caller_run_id=params.run_id,
        )
    except CodeCraftOwnershipError:
        return CodeCraftListEphemeralToolsOutput(craft_id=params.craft_id, tool_ids=[])
    manager = ctx.extras.get("codecraft_session_manager")
    if isinstance(manager, CodeCraftSessionManager):
        try:
            if manager.get_owned(params.craft_id, ownership) is None:
                return CodeCraftListEphemeralToolsOutput(craft_id=params.craft_id, tool_ids=[])
        except CodeCraftOwnershipError:
            return CodeCraftListEphemeralToolsOutput(craft_id=params.craft_id, tool_ids=[])
    registry = get_ephemeral_registry_store(ctx).for_craft(params.craft_id)
    return CodeCraftListEphemeralToolsOutput(
        craft_id=params.craft_id,
        tool_ids=list(registry.list_tools()),
    )


def _security_scan_passed(ctx: ToolWiringContext, code: str) -> bool:
    if ctx.security_scanner is None:
        return False
    try:
        report = ctx.security_scanner.scan_repo("inline://craft")
        return report.status.lower() in {"ok", "passed", "clean", "success"}
    except Exception:  # noqa: BLE001
        return False


def _write_craft_file(sandbox, code: str) -> None:
    sandbox.execute(
        "write_file",
        {"path": "craft_main.py", "content": code},
    )


def _ownership_refusal(
    mode: str,
    craft_id: str,
    exc: CodeCraftOwnershipError,
    emitter: CodeCraftTraceEmitter,
) -> CodeCraftRunToolOutput:
    gate = StaticGateResult(passed=False, rule_ids=[exc.code], message=exc.code)
    return CodeCraftRunToolOutput(
        result=CraftResult(
            craft_id=craft_id,
            success=False,
            mode=mode,  # type: ignore[arg-type]
            static_gate=gate,
            error=exc.code,
            verdict="abort",
        ),
        trace_event_count=len(emitter.events),
    )


def codecraft_run(ctx: ToolWiringContext, params: CodeCraftRunToolInput) -> CodeCraftRunToolOutput:
    profile = resolve_codecraft_profile(ctx)
    craft_id = params.craft_id or f"craft_{uuid4().hex[:12]}"
    run_id = params.run_id or craft_id
    emitter = CodeCraftTraceEmitter(run_id=run_id)

    if profile is None:
        gate = StaticGateResult(passed=False, rule_ids=["profile_missing"], message="codecraft_profile_missing")
        return CodeCraftRunToolOutput(
            result=CraftResult(
                craft_id=craft_id,
                success=False,
                mode="disabled",
                static_gate=gate,
                error="codecraft_profile_missing",
                verdict="abort",
            ),
        )

    # The trace tenant is the trusted (sandbox-bound) one, never the caller-supplied tool input.
    ownership: CodeCraftSessionOwnership | None = None
    ownership_error: CodeCraftOwnershipError | None = None
    try:
        ownership = resolve_codecraft_ownership(
            ctx,
            caller_tenant_id=params.tenant_id,
            caller_task_id=params.task_id,
            caller_run_id=params.run_id,
        )
    except CodeCraftOwnershipError as exc:
        ownership_error = exc

    if profile.mode == "disabled":
        gate = StaticGateResult(passed=False, rule_ids=["mode_disabled"], message="codecraft mode disabled")
        if ownership_error is not None and ownership_error.code.endswith("_mismatch"):
            return _ownership_refusal(profile.mode, craft_id, ownership_error, emitter)
        if ownership is not None:
            emitter.session_opened(
                craft_id=craft_id,
                mode=profile.mode,
                tenant_id=ownership.tenant_id,
                task_id=ownership.task_id,
                agent_id=params.agent_id,
            )
            emitter.static_gate(
                craft_id=craft_id,
                mode=profile.mode,
                passed=False,
                rule_ids=("mode_disabled",),
                tenant_id=ownership.tenant_id,
                task_id=ownership.task_id,
                agent_id=params.agent_id,
            )
            emitter.disposed(
                craft_id=craft_id,
                mode=profile.mode,
                tenant_id=ownership.tenant_id,
                task_id=ownership.task_id,
                agent_id=params.agent_id,
            )
        return CodeCraftRunToolOutput(
            result=CraftResult(
                craft_id=craft_id,
                success=False,
                mode=profile.mode,
                static_gate=gate,
                error="codecraft_mode_disabled",
                verdict="abort",
            ),
            trace_event_count=len(emitter.events),
        )

    gate = StaticCodeGate(profile).scan(params.code, language=params.language)

    if profile.mode in ("dry_run", "assist_only"):
        if ownership is None:
            assert ownership_error is not None
            return _ownership_refusal(profile.mode, craft_id, ownership_error, emitter)
        emitter.session_opened(
            craft_id=craft_id,
            mode=profile.mode,
            tenant_id=ownership.tenant_id,
            task_id=ownership.task_id,
            agent_id=params.agent_id,
        )
        emitter.static_gate(
            craft_id=craft_id,
            mode=profile.mode,
            passed=gate.passed,
            rule_ids=tuple(gate.rule_ids),
            tenant_id=ownership.tenant_id,
            task_id=ownership.task_id,
            agent_id=params.agent_id,
        )
        if not gate.passed:
            emitter.disposed(
                craft_id=craft_id,
                mode=profile.mode,
                tenant_id=ownership.tenant_id,
                task_id=ownership.task_id,
                agent_id=params.agent_id,
            )
            return CodeCraftRunToolOutput(
                result=CraftResult(
                    craft_id=craft_id,
                    success=False,
                    mode=profile.mode,
                    static_gate=gate,
                    error=gate.message or "static_gate_failed",
                    verdict="revise",
                ),
                trace_event_count=len(emitter.events),
            )
        structured: dict[str, str] = {}
        if profile.mode == "assist_only":
            structured["code"] = params.code
        emitter.disposed(
            craft_id=craft_id,
            mode=profile.mode,
            tenant_id=ownership.tenant_id,
            task_id=ownership.task_id,
            agent_id=params.agent_id,
        )
        return CodeCraftRunToolOutput(
            result=CraftResult(
                craft_id=craft_id,
                success=True,
                mode=profile.mode,
                static_gate=gate,
                structured_output=structured,
                verdict="promote" if profile.mode == "assist_only" else "continue",
            ),
            trace_event_count=len(emitter.events),
        )

    if ownership is None:
        assert ownership_error is not None
        return _ownership_refusal(profile.mode, craft_id, ownership_error, emitter)

    trace_tenant_id = ownership.tenant_id
    trace_task_id = ownership.task_id

    emitter.session_opened(
        craft_id=craft_id,
        mode=profile.mode,
        tenant_id=trace_tenant_id,
        task_id=trace_task_id,
        agent_id=params.agent_id,
    )
    emitter.static_gate(
        craft_id=craft_id,
        mode=profile.mode,
        passed=gate.passed,
        rule_ids=tuple(gate.rule_ids),
        tenant_id=trace_tenant_id,
        task_id=trace_task_id,
        agent_id=params.agent_id,
    )

    if not gate.passed:
        emitter.disposed(
            craft_id=craft_id,
            mode=profile.mode,
            tenant_id=trace_tenant_id,
            task_id=trace_task_id,
            agent_id=params.agent_id,
        )
        return CodeCraftRunToolOutput(
            result=CraftResult(
                craft_id=craft_id,
                success=False,
                mode=profile.mode,
                static_gate=gate,
                error=gate.message or "static_gate_failed",
                verdict="revise",
            ),
            trace_event_count=len(emitter.events),
        )

    exec_auth = resolve_codecraft_exec_authorization(
        ctx,
        profile=profile,
        ownership=ownership,
        craft_id=craft_id,
    )
    if not exec_auth.authorized:
        if exec_auth.pending_hitl:
            emitter.hitl_requested(
                craft_id=craft_id,
                mode=profile.mode,
                reason="supervised_exec_approval",
                tenant_id=trace_tenant_id,
                task_id=trace_task_id,
                agent_id=params.agent_id,
            )
        emitter.disposed(
            craft_id=craft_id,
            mode=profile.mode,
            tenant_id=trace_tenant_id,
            task_id=trace_task_id,
            agent_id=params.agent_id,
        )
        error = exec_auth.error or ("hitl_denied" if exec_auth.denied else "hitl_pending")
        return CodeCraftRunToolOutput(
            result=CraftResult(
                craft_id=craft_id,
                success=False,
                mode=profile.mode,
                static_gate=gate,
                error=error,
                verdict="continue" if exec_auth.pending_hitl else "abort",
            ),
            trace_event_count=len(emitter.events),
        )

    if profile.security_scan_before_exec and not _security_scan_passed(ctx, params.code):
        gate = StaticGateResult(
            passed=False,
            rule_ids=["security_scan_failed"],
            message="security_scan_failed",
        )
        emitter.disposed(
            craft_id=craft_id,
            mode=profile.mode,
            tenant_id=trace_tenant_id,
            task_id=trace_task_id,
            agent_id=params.agent_id,
        )
        return CodeCraftRunToolOutput(
            result=CraftResult(
                craft_id=craft_id,
                success=False,
                mode=profile.mode,
                static_gate=gate,
                error="security_scan_failed",
                verdict="abort",
            ),
            trace_event_count=len(emitter.events),
        )

    sandbox_resolution = resolve_craft_sandbox_with_evidence(
        ctx,
        profile,
        tenant_id=trace_tenant_id,
        task_id=trace_task_id,
    )
    sandbox = sandbox_resolution.session
    if sandbox is None:
        error = sandbox_resolution.error or "sandbox_session_not_configured"
        emitter.disposed(
            craft_id=craft_id,
            mode=profile.mode,
            tenant_id=trace_tenant_id,
            task_id=trace_task_id,
            agent_id=params.agent_id,
        )
        return CodeCraftRunToolOutput(
            result=CraftResult(
                craft_id=craft_id,
                success=False,
                mode=profile.mode,
                static_gate=gate,
                error=error,
                verdict="abort",
            ),
            trace_event_count=len(emitter.events),
        )

    _write_craft_file(sandbox, params.code)
    started = time.perf_counter()
    exec_ctx = replace(ctx, sandbox_session=sandbox)
    effective_timeout = min(params.timeout_s, profile.max_total_exec_time_s)
    exec_out = code_exec(
        exec_ctx,
        CodeExecInput(code=params.code, language=params.language, timeout_s=effective_timeout),
    )
    duration_ms = (time.perf_counter() - started) * 1000.0
    stdout = str((exec_out.output or {}).get("stdout") or "")
    stderr = str((exec_out.output or {}).get("stderr") or exec_out.error or "")
    exit_code_raw = (exec_out.output or {}).get("exit_code")
    exit_code = int(exit_code_raw) if exit_code_raw is not None else None

    emitter.exec_completed(
        craft_id=craft_id,
        mode=profile.mode,
        sandbox_session_id=exec_out.session_id,
        exit_code=exit_code,
        success=exec_out.success,
        tenant_id=trace_tenant_id,
        task_id=trace_task_id,
        agent_id=params.agent_id,
        duration_ms=duration_ms,
    )
    emitter.disposed(
        craft_id=craft_id,
        mode=profile.mode,
        tenant_id=trace_tenant_id,
        task_id=trace_task_id,
        agent_id=params.agent_id,
    )

    return CodeCraftRunToolOutput(
        result=CraftResult(
            craft_id=craft_id,
            success=exec_out.success,
            mode=profile.mode,
            static_gate=gate,
            stdout=stdout,
            stderr=stderr,
            exit_code=exit_code,
            sandbox_session_id=exec_out.session_id,
            error="" if exec_out.success else stderr,
            structured_output={"stdout": stdout} if exec_out.success else {},
            verdict="promote" if exec_out.success else "revise",
        ),
        trace_event_count=len(emitter.events),
    )


def codecraft_run_internal(ctx: ToolWiringContext, params: CodeCraftRunInput) -> CraftResult:
    tool_out = codecraft_run(
        ctx,
        CodeCraftRunToolInput(
            code=params.code,
            goal=params.goal,
            language=params.language,
            timeout_s=params.timeout_s,
            craft_id=params.craft_id,
        ),
    )
    return tool_out.result
