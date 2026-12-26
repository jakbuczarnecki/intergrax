# © Artur Czarnecki. All rights reserved.

"""Graph delegation spec (architecture §42.14.3, Phase R-Delegate)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from intergrax.contracts.context_assembly import TaskContextAssemblyOptions
from intergrax.contracts.run_budget import RunBudget


class ExploreDelegationProfile(BaseModel):
    """Explore / discovery delegation — synthesis-only return (Phase MEM-DEPTH-4.1)."""

    model_config = ConfigDict(extra="forbid")

    parallel_search_budget: int = Field(default=4, ge=1, le=16)
    max_child_context_tokens: int = Field(default=8_000, ge=512)
    synthesis_only_return: bool = True
    enable_hybrid_retrieval: bool = True


class DelegationSpec(BaseModel):
    """Nexus graph child run — subagent-equivalent semantics without nested harness."""

    model_config = ConfigDict(extra="forbid")

    child_agent_id: str
    objective: str = ""
    permission_scopes: tuple[str, ...] = ()
    isolated_memory_namespace: str = ""
    context_assembly: TaskContextAssemblyOptions | None = None
    inherit_tool_policy: bool = False
    parent_run_id: str | None = None
    parent_node_id: str | None = None
    max_llm_calls: int | None = Field(default=None, ge=0)
    max_tool_calls: int | None = Field(default=None, ge=0)
    max_cost_micros: int | None = Field(default=None, ge=0)
    explore: ExploreDelegationProfile | None = None

    def resolved_memory_namespace(self, *, task_id: str, node_id: str) -> str:
        if self.isolated_memory_namespace.strip():
            return self.isolated_memory_namespace.strip()
        return f"{task_id}/delegation/{node_id}"

    def requested_budget(self) -> RunBudget | None:
        """The child's own reservation; ``None`` leaves it inside the parent's pool."""
        if self.max_llm_calls is None and self.max_tool_calls is None and self.max_cost_micros is None:
            return None
        return RunBudget(
            max_llm_calls=self.max_llm_calls,
            max_tool_calls=self.max_tool_calls,
            max_cost_micros=self.max_cost_micros,
        )


def delegation_topology_error(
    spec: DelegationSpec,
    *,
    node_id: str,
    node_agent_id: str | None,
    depends_on: tuple[str, ...],
    run_id: str,
) -> str | None:
    """Why a declared delegation does not fit the accepted plan topology, or ``None``.

    The declared parent is an assertion to check, never the source of the parent's authority.
    """
    if spec.parent_node_id is not None and (spec.parent_node_id == node_id or spec.parent_node_id not in depends_on):
        return f"delegation_forged_parent_node: {spec.parent_node_id!r} is not a parent of {node_id!r}"
    if spec.parent_run_id is not None and spec.parent_run_id != run_id:
        return f"delegation_foreign_parent_run: {spec.parent_run_id!r}"
    if node_agent_id is not None and spec.child_agent_id != node_agent_id:
        return f"delegation_foreign_child_agent: {spec.child_agent_id!r} is not the agent of {node_id!r}"
    return None
