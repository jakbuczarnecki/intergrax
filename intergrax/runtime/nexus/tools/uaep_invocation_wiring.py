# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""UAEP adapter: project ``RuntimeExecutionContext`` into tool invocation wiring."""

from __future__ import annotations

from intergrax.contracts.runtime_execution_context import RuntimeExecutionContext
from intergrax.runtime.architecture.cost_budget import BudgetEnvelope
from intergrax.runtime.architecture.cost_quota import ResourceQuota
from intergrax.runtime.nexus.budget.budget_models import RunBudget
from intergrax.runtime.sandbox.contracts import SandboxExecCapable
from intergrax.runtime.workspace.execution_port import WorkspaceExecutionPort
from intergrax.tools.invocation_wiring import (
    ToolInvocationContext,
    ToolInvocationWiring,
    ToolRegistrationWiringView,
)
from intergrax.tools.registry.runtime_bindings import RunTraceReaderBinding, TaskMemoryViewBinding


def _budget_envelope_tuple(raw: object) -> tuple[BudgetEnvelope, ...]:
    if not isinstance(raw, (list, tuple)):
        return ()
    envelopes: list[BudgetEnvelope] = []
    for item in raw:
        if isinstance(item, BudgetEnvelope):
            envelopes.append(item)
    return tuple(envelopes)


def _resource_quota_tuple(raw: object) -> tuple[ResourceQuota, ...]:
    if not isinstance(raw, (list, tuple)):
        return ()
    quotas: list[ResourceQuota] = []
    for item in raw:
        if isinstance(item, ResourceQuota):
            quotas.append(item)
    return tuple(quotas)


def build_uaep_invocation_wiring(exec_ctx: RuntimeExecutionContext) -> ToolInvocationWiring:
    workspace_raw = exec_ctx.metadata.get("shadow_workspace")
    workspace: WorkspaceExecutionPort | None = (
        workspace_raw if isinstance(workspace_raw, WorkspaceExecutionPort) else None
    )
    trace_reader: RunTraceReaderBinding | None = None
    for key in ("trace_reader", "trace_store"):
        candidate = exec_ctx.metadata.get(key)
        if isinstance(candidate, RunTraceReaderBinding):
            trace_reader = candidate
            break
    run_budget = exec_ctx.metadata.get("run_budget")
    budget: RunBudget | None = run_budget if isinstance(run_budget, RunBudget) else None
    memory_view = exec_ctx.memory_view
    memory: TaskMemoryViewBinding | None = memory_view if isinstance(memory_view, TaskMemoryViewBinding) else None
    sandbox_raw = exec_ctx.metadata.get("sandbox_session")
    sandbox: SandboxExecCapable | None = sandbox_raw if isinstance(sandbox_raw, SandboxExecCapable) else None
    task_metadata: dict[str, str] | None = None
    request = exec_ctx.request
    if request is not None and request.metadata:
        task_metadata = {str(k): str(v) for k, v in request.metadata.items()}
    # None keeps the registration quotas; an empty tuple would erase the host-wired ones.
    quotas_raw = exec_ctx.metadata.get("cost_quotas")
    return ToolInvocationWiring(
        workspace=workspace,
        memory_view=memory,
        trace_reader=trace_reader,
        run_budget=budget,
        cost_envelopes=_budget_envelope_tuple(exec_ctx.metadata.get("cost_envelopes", ())),
        cost_quotas=None if quotas_raw is None else _resource_quota_tuple(quotas_raw),
        sandbox_session=sandbox,
        task_metadata=task_metadata,
    )


build_uaep_wiring_overlay = build_uaep_invocation_wiring


class UAEPToolInvocationWiringResolver:
    """Composition-owned UAEP resolver (not imported by shared Tool Engine contracts)."""

    __slots__ = ("_exec_ctx",)

    def __init__(self, exec_ctx: RuntimeExecutionContext) -> None:
        self._exec_ctx = exec_ctx

    def resolve(
        self,
        *,
        tool_id: str,
        invocation_context: ToolInvocationContext,
        registration_wiring: ToolRegistrationWiringView,
    ) -> ToolInvocationWiring:
        return build_uaep_invocation_wiring(self._exec_ctx)
