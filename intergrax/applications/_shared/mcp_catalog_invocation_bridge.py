# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Tier-3 MCP catalog Tool invoke → canonical ExecutionBoundCatalogToolInvoker (TLX-TL11 Gate B P07)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from fastmcp.exceptions import ToolError
from pydantic import BaseModel, ValidationError

from intergrax.agents.tool_enablement import ToolEnablementProfile
from intergrax.applications._shared.catalog_tool_child_mse_admission_hook import (
    CatalogToolChildMeaningfulSideEffectAdmissionHook,
)
from intergrax.applications._shared.harness_auth import HarnessAuthState
from intergrax.applications._shared.mcp_harness_principal import resolve_mcp_run_agent_identity
from intergrax.applications._shared.mcp_identity_mode import McpIdentityMode
from intergrax.applications._shared.mcp_invocation_id import (
    MCP_INVOCATION_ID_METADATA_KEY,
    mint_mcp_invocation_id,
)
from intergrax.applications._shared.mcp_wire_errors import (
    bound_cross_loop_catalog_payload,
    bound_mcp_result_or_raise,
    mcp_code_for_legacy,
    mcp_tool_error,
)
from intergrax.contracts.agent_run import RequestIdentity, canonical_principal_id_from_request_identity
from intergrax.contracts.execution_bound_catalog_tool_invocation import (
    ExecutionBoundCatalogToolInvoker,
    ExecutionBoundCatalogToolInvokeRequest,
)
from intergrax.contracts.execution_identity import (
    peek_active_execution_id,
    peek_active_execution_identity,
    peek_active_execution_task_id,
    validate_run_id,
    validate_task_id,
)
from intergrax.contracts.mcp_server_definition import McpServerDefinitionErrorCode
from intergrax.contracts.meaningful_side_effect_authorization import (
    MeaningfulSideEffectAuthorizationPort,
)
from intergrax.contracts.root_execution_child_work_ingress import (
    RootExecutionChildWorkIngressPort,
)
from intergrax.runtime.cancellation.coordinator import CancellationCoordinator
from intergrax.runtime.execution.catalog_tool_child_work_port import (
    CatalogToolChildExecutionPort,
    CatalogToolChildInvokeWork,
)
from intergrax.runtime.execution.root_execution_child_work_ingress import (
    RootCatalogChildWorkTicket,
)
from intergrax.runtime.governance.active_execution_authority import (
    peek_active_execution_authority,
)
from intergrax.runtime.governance.active_execution_governance_identity import (
    peek_active_execution_governance_identity,
)
from intergrax.runtime.governance.control_plane_mutation_authorization import (
    ControlPlaneMutationAuthorizationBoundary,
)
from intergrax.runtime.governance.governance_identity_projection import (
    validate_governance_identity_projection,
)
from intergrax.runtime.task.active_task_registry import ActiveTaskBinding, ActiveTaskRegistry
from intergrax.runtime.task.task import Task
from intergrax.runtime.task.task_state import task_state_requires_authoritative_exposure
from intergrax.tools.registry.runtime import ToolRegistry
from intergrax.utils import attribute_access

_METADATA_STEP_ID = "mcp_catalog_invoke_step_id"
_METADATA_AGENT_ID = "mcp_catalog_invoke_agent_id"


@dataclass(frozen=True, slots=True)
class McpCatalogInvocationComposition:
    """Sanctioned host composition inputs for MCP catalog Tool invoke (no new authority)."""

    catalog_invoker: ExecutionBoundCatalogToolInvoker
    registry: ToolRegistry
    tool_enablement: ToolEnablementProfile | None = None
    task_control_mutation_boundary: ControlPlaneMutationAuthorizationBoundary | None = None
    meaningful_side_effect_authorization: MeaningfulSideEffectAuthorizationPort | None = None
    catalog_tool_child_execution: CatalogToolChildExecutionPort | None = None
    root_child_work_ingress: RootExecutionChildWorkIngressPort | None = None
    enable_cross_loop_catalog_child: bool = False
    default_tenant_id: str = "mcp"
    default_user_id: str = "mcp-user"
    identity_mode: McpIdentityMode = McpIdentityMode.HARNESS_BOUND
    fails_closed: bool = False
    harness_auth: HarnessAuthState | None = None
    invoke_timeout_s: float | None = None
    """Optional bound for one catalog invoke (OD-MCP-RC-02); a synchronous tool thread cannot be killed."""
    cross_loop_wait_timeout_s: float = 120.0


def _tool_error(code: str, detail: str) -> ToolError:
    return mcp_tool_error(mcp_code_for_legacy(code), f"{code}: {detail}")


def _deadline_error(seconds: float) -> ToolError:
    return mcp_tool_error(
        McpServerDefinitionErrorCode.MCP_DEADLINE_EXCEEDED,
        f"catalog tool call exceeded {seconds}s; outcome=outcome_unknown "
        "(a non-cooperative tool thread may still be running)",
    )


def _bound_error_payload(code: str, detail: str, **extra: object) -> dict[str, object]:
    payload: dict[str, object] = {"error": code, "mcp_code": mcp_code_for_legacy(code).value, "detail": detail}
    payload.update(extra)
    return bound_mcp_result_or_raise(payload)


async def resolve_mcp_catalog_execution_binding(
    *,
    task_id: str,
    asserted_run_id: str | None,
    resolved_tenant_id: str,
) -> ActiveTaskBinding:
    """Fail-closed admission: active registry binding is the only execution identity source."""
    try:
        validated_task_id = validate_task_id(task_id)
    except (TypeError, ValueError) as exc:
        raise _tool_error("invalid_task_id", str(exc)) from exc

    binding = await ActiveTaskRegistry.get(validated_task_id)
    if binding is None:
        raise _tool_error(
            "missing_execution_binding",
            f"no active execution binding for task_id={validated_task_id!r}",
        )

    if binding.task.tenant_id != resolved_tenant_id:
        raise _tool_error(
            "wrong_tenant",
            "caller tenant does not match active execution binding",
        )

    if asserted_run_id is not None:
        try:
            asserted = validate_run_id(asserted_run_id)
        except (TypeError, ValueError) as exc:
            raise _tool_error("invalid_run_id", str(exc)) from exc
        if str(asserted) != str(binding.run_id):
            raise _tool_error(
                "stale_run_binding",
                "asserted run_id does not match active execution binding",
            )

    return binding


def _assert_caller_authorized_for_execution(
    caller: RequestIdentity,
    task: Task,
) -> None:
    """Verified MCP principal must own the active execution (tenant match is insufficient)."""
    owner = (task.user_id or "").strip()
    caller_user = (caller.user_id or "").strip() or (caller.auth_subject or "").strip()
    if not owner:
        raise _tool_error(
            "missing_execution_binding",
            "active execution binding missing owner user_id",
        )
    if not caller_user:
        raise _tool_error(
            "missing_caller_identity",
            "verified caller missing user identity",
        )
    if owner != caller_user:
        raise _tool_error(
            "unauthorized_execution_caller",
            "verified caller is not the active execution owner",
        )


def _resolve_invoke_step_id(binding: Task, asserted_step_id: str | None) -> str:
    bound_step = binding.metadata.get(_METADATA_STEP_ID)
    if isinstance(bound_step, str) and bound_step.strip():
        canonical = bound_step.strip()
        if asserted_step_id is not None and asserted_step_id.strip() != canonical:
            raise _tool_error(
                "stale_step_binding",
                "asserted step_id does not match execution-bound catalog step",
            )
        return canonical
    raise _tool_error(
        "missing_execution_binding",
        "catalog invoke step_id not bound on active execution",
    )


def _resolve_invoke_agent_id(binding: Task) -> str:
    bound_agent = binding.metadata.get(_METADATA_AGENT_ID)
    if isinstance(bound_agent, str) and bound_agent.strip():
        return bound_agent.strip()
    if binding.agent_id and str(binding.agent_id).strip():
        return str(binding.agent_id).strip()
    raise _tool_error(
        "missing_execution_binding",
        "catalog invoke agent_id not bound on active execution",
    )


def _assert_catalog_tool_admitted(
    composition: McpCatalogInvocationComposition,
    tool_id: str,
) -> BaseModel:
    registry = composition.registry
    if not registry.has(tool_id):
        raise _tool_error("unknown_tool", tool_id)
    if composition.tool_enablement is not None and not composition.tool_enablement.is_tool_enabled(
        tool_id,
    ):
        raise _tool_error("tool_disabled", tool_id)
    return registry.get(tool_id).contract


def _assert_execution_invoke_admitted(task: Task) -> None:
    if task_state_requires_authoritative_exposure(task.state):
        raise _tool_error(
            "execution_terminal",
            "catalog invoke refused for terminal active execution binding",
        )


def _assert_invoker_agent_scope(
    composition: McpCatalogInvocationComposition,
    resolved_agent_id: str,
) -> None:
    invoker = composition.catalog_invoker
    configured = attribute_access.optional(invoker, "caller_agent_id", None)
    if configured is None:
        return
    configured_agent = str(configured).strip()
    if configured_agent and configured_agent != resolved_agent_id.strip():
        raise _tool_error(
            "unauthorized_execution_caller",
            "catalog invoker agent_id does not match execution-bound agent",
        )


def _in_process_parent_matches_binding(
    binding: ActiveTaskBinding,
    caller: RequestIdentity,
) -> bool:
    """Active Execution context on this task must match the registry binding (fail-closed)."""
    active_identity = peek_active_execution_identity()
    parent_execution_id = peek_active_execution_id()
    if active_identity is None or parent_execution_id is None:
        return False
    active_run_id, _active_attempt_id = active_identity
    if str(active_run_id) != str(binding.run_id):
        return False
    active_task_id = peek_active_execution_task_id()
    if active_task_id is None:
        return False
    if str(active_task_id) != str(binding.task_id):
        return False
    if peek_active_execution_authority() is None:
        return False
    governance_identity = peek_active_execution_governance_identity()
    if governance_identity is None:
        return False
    if governance_identity.tenant_id != binding.task.tenant_id:
        return False
    try:
        validate_governance_identity_projection(
            governance_identity,
            tenant_id=binding.task.tenant_id,
        )
    except (TypeError, ValueError):
        return False
    owner_principal = canonical_principal_id_from_request_identity(caller)
    if governance_identity.principal_id != owner_principal:
        return False
    return True


def _parse_tool_input(contract: object, input_payload: dict[str, Any] | None) -> BaseModel:
    schema = attribute_access.optional(contract, "input_schema", None)
    if schema is None or not isinstance(schema, type) or not issubclass(schema, BaseModel):
        raise _tool_error("invalid_tool_contract", "catalog tool input_schema missing")
    try:
        return schema.model_validate(input_payload or {})
    except ValidationError as exc:
        raise _tool_error("invalid_tool_input", str(exc)) from exc


def _serialize_tool_result(result: object) -> dict[str, object]:
    from intergrax.contracts.tool_execution_outcome import ToolExecutionResult

    if not isinstance(result, ToolExecutionResult):
        return _bound_error_payload("internal_error", "unexpected invoker result type")
    payload: dict[str, object] = {
        "tool_id": None,
        "success": result.success,
        "effect_certainty": result.effect_certainty.value,
    }
    if result.success:
        output = result.output
        if output is None:
            return _bound_error_payload("internal_error", "successful invoke missing output")
        payload["output"] = output.model_dump(mode="json")
    else:
        err = result.error
        payload["error_code"] = err.error_code if err is not None else "tool_failed"
        payload["error_message"] = err.error_message if err is not None else "tool_failed"
    return bound_mcp_result_or_raise(payload)


async def execute_mcp_catalog_tool_invocation(
    composition: McpCatalogInvocationComposition,
    *,
    tool_id: str,
    input_payload: dict[str, Any] | None = None,
    task_id: str,
    run_id: str | None = None,
    step_id: str | None = None,
    asserted_tenant_id: str | None = None,
) -> dict[str, object]:
    """
    Invoke one catalog Tool through the host-injected ExecutionBoundCatalogToolInvoker.

    Execution identity (tenant, run, step, agent) is taken from the active task binding
    and bound metadata — not synthesized from untrusted MCP fields alone.
    """
    invocation_id = mint_mcp_invocation_id()
    identity = resolve_mcp_run_agent_identity(
        harness_auth=composition.harness_auth,
        asserted_tenant_id=asserted_tenant_id,
        asserted_user_id=None,
        default_tenant_id=composition.default_tenant_id,
        default_user_id=composition.default_user_id,
        identity_mode=composition.identity_mode,
        fails_closed=composition.fails_closed,
    )
    if identity.request_identity is None:
        raise _tool_error(
            "missing_caller_identity",
            "authenticated harness principal required for catalog tool invoke",
        )

    assert identity.request_identity is not None
    binding = await resolve_mcp_catalog_execution_binding(
        task_id=task_id,
        asserted_run_id=run_id,
        resolved_tenant_id=identity.tenant_id,
    )
    _assert_caller_authorized_for_execution(identity.request_identity, binding.task)
    _assert_execution_invoke_admitted(binding.task)
    if CancellationCoordinator.is_requested(dict(binding.task.metadata)):
        return _bound_error_payload(
            "execution_cancelled",
            "active execution already has cooperative cancellation requested",
        )
    contract = _assert_catalog_tool_admitted(composition, tool_id)
    parsed_input = _parse_tool_input(contract, input_payload)
    resolved_step = _resolve_invoke_step_id(binding.task, step_id)
    resolved_agent = _resolve_invoke_agent_id(binding.task)
    _assert_invoker_agent_scope(composition, resolved_agent)

    cross_loop_ingress = composition.root_child_work_ingress
    if not _in_process_parent_matches_binding(binding, identity.request_identity):
        if not (composition.enable_cross_loop_catalog_child and cross_loop_ingress is not None):
            return _bound_error_payload(
                "execution_admission_denied",
                "catalog tool invoke requires in-process parent execution child admission; "
                "external HTTP catalog invoke is not enabled",
            )

    invoke_request = ExecutionBoundCatalogToolInvokeRequest(
        tool_id=tool_id,
        input=parsed_input,
        tenant_id=identity.tenant_id,
        task_id=str(binding.task_id),
        run_id=str(binding.run_id),
        agent_id=resolved_agent,
        step_id=resolved_step,
    )

    side_effects = bool(attribute_access.optional(contract, "side_effects", False))
    work = CatalogToolChildInvokeWork(
        invoke_request=invoke_request,
        governed_task=binding.task,
        catalog_invoker=composition.catalog_invoker,
        tool_id=tool_id,
        step_id=resolved_step,
        side_effects=side_effects,
        caller=identity.request_identity,
        resolved_agent_id=resolved_agent,
    )
    child_port = composition.catalog_tool_child_execution
    if child_port is None:
        return _bound_error_payload(
            "execution_admission_denied",
            "catalog child execution port not configured at host composition root",
        )
    mse_hook = CatalogToolChildMeaningfulSideEffectAdmissionHook(
        meaningful_side_effect_authorization=composition.meaningful_side_effect_authorization,
        binding=binding,
        caller=identity.request_identity,
        tool_id=tool_id,
        step_id=resolved_step,
        resolved_agent_id=resolved_agent,
        side_effects=side_effects,
    )
    if not _in_process_parent_matches_binding(binding, identity.request_identity):
        assert cross_loop_ingress is not None
        ticket = RootCatalogChildWorkTicket(
            task_id=binding.task_id,
            run_id=binding.run_id,
            caller=identity.request_identity,
            work=work,
            admission_hooks=(mse_hook,),
        )
        cross_loop_wait_s = composition.cross_loop_wait_timeout_s
        if composition.invoke_timeout_s is not None:
            cross_loop_wait_s = min(cross_loop_wait_s, composition.invoke_timeout_s)
        try:
            terminal = await cross_loop_ingress.submit_catalog_child_work(
                ticket,
                wait_timeout_s=cross_loop_wait_s,
            )
        except TimeoutError as exc:
            raise _deadline_error(cross_loop_wait_s) from exc
        if not terminal.success:
            return bound_cross_loop_catalog_payload(terminal.payload)
        if CancellationCoordinator.is_requested(dict(work.governed_task.metadata)):
            return _bound_error_payload(
                "execution_cancelled",
                "active execution cooperative cancellation observed after catalog invoke",
            )
        return {
            **bound_cross_loop_catalog_payload(terminal.payload),
            MCP_INVOCATION_ID_METADATA_KEY: invocation_id,
        }

    try:
        execution = child_port.execute(work=work, admission_hooks=(mse_hook,))
        if composition.invoke_timeout_s is None:
            tool_result = await execution
        else:
            tool_result = await asyncio.wait_for(execution, timeout=composition.invoke_timeout_s)
    except TimeoutError as exc:
        raise _deadline_error(composition.invoke_timeout_s or 0.0) from exc
    except ToolError:
        raise
    if CancellationCoordinator.is_requested(dict(binding.task.metadata)):
        return _bound_error_payload(
            "execution_cancelled",
            "active execution cooperative cancellation observed after catalog invoke",
        )
    serialized = _serialize_tool_result(tool_result)
    if isinstance(serialized.get("tool_id"), type(None)):
        serialized = {**serialized, "tool_id": tool_id}
    return {**serialized, MCP_INVOCATION_ID_METADATA_KEY: invocation_id}


__all__ = [
    "McpCatalogInvocationComposition",
    "execute_mcp_catalog_tool_invocation",
    "resolve_mcp_catalog_execution_binding",
]
