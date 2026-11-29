# © Artur Czarnecki. All rights reserved.

"""Typed host dependency injection after authoritative AC3 factory materialization (R3-F01)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from intergrax.contracts.agent_run import RuntimeRequest
from intergrax.contracts.sanctioned_external_work_operation import (
    SanctionedExternalWorkOperationPort,
)
from intergrax.contracts.tier2_agent import Tier2Agent
from intergrax.integrations.contracts.external_work import ExternalWorkIntegration
from intergrax.runtime.execution.agent_runtime_context import RuntimeContext
from intergrax.runtime.llm.llm_adapter import LLMAdapter
from intergrax.runtime.policy.meaningful_side_effect_authorization import (
    MeaningfulSideEffectAuthorizationBoundary,
)

from external_contractor_adapter.external_contractor_adapter_agent import (
    ExternalContractorAdapterAgent,
)

_STRICT_HOST_RUNTIME_CONTEXT_BUILDER: (
    Callable[[RuntimeRequest, StrictExternalWorkHostRuntimeMaterialization, LLMAdapter | None], RuntimeContext] | None
) = None


class StrictExternalWorkHostAgentInjectionError(TypeError):
    """Authoritative materialization cannot receive strict host injection."""


@dataclass(frozen=True, slots=True)
class StrictExternalWorkHostRuntimeMaterialization:
    """Qualified host factory inputs for strict Tier-2 runtime materialization."""

    build_context: object
    environment: object
    composition: object | None = None


def materialize_with_strict_external_work_host_dependencies(
    agent: Tier2Agent,
    *,
    external_work: ExternalWorkIntegration,
    authorization_boundary: MeaningfulSideEffectAuthorizationBoundary | None,
    sanctioned_operation_port: SanctionedExternalWorkOperationPort,
    require_sanctioned_external_work_mutations: bool,
    runtime_materialization: StrictExternalWorkHostRuntimeMaterialization | None = None,
) -> ExternalContractorAdapterAgent:
    """Apply frozen host ports to an artifact-authorized external contractor agent."""
    if not isinstance(agent, ExternalContractorAdapterAgent):
        raise StrictExternalWorkHostAgentInjectionError(
            "strict external work host injection requires ExternalContractorAdapterAgent "
            f"from authoritative factory; got {type(agent).__name__}",
        )
    if not require_sanctioned_external_work_mutations:
        raise StrictExternalWorkHostAgentInjectionError(
            "strict external work host injection requires require_sanctioned_external_work_mutations=True",
        )
    injected = agent.inject_sanctioned_external_work_host_dependencies(
        external_work=external_work,
        authorization_boundary=authorization_boundary,
        sanctioned_operation_port=sanctioned_operation_port,
        require_sanctioned_external_work_mutations=True,
    )
    if runtime_materialization is not None:
        return injected.inject_strict_external_work_host_runtime_materialization(
            runtime_materialization,
        )
    return injected


def register_strict_external_work_host_runtime_context_builder(
    builder: Callable[
        [RuntimeRequest, StrictExternalWorkHostRuntimeMaterialization, LLMAdapter | None],
        RuntimeContext,
    ],
) -> None:
    """Host tier registers production runtime-context materialization (applications-only)."""
    global _STRICT_HOST_RUNTIME_CONTEXT_BUILDER
    _STRICT_HOST_RUNTIME_CONTEXT_BUILDER = builder


def build_strict_external_work_host_runtime_context(
    request: RuntimeRequest,
    materialization: StrictExternalWorkHostRuntimeMaterialization,
    llm_adapter: LLMAdapter | None,
) -> RuntimeContext:
    if _STRICT_HOST_RUNTIME_CONTEXT_BUILDER is None:
        raise StrictExternalWorkHostAgentInjectionError(
            "strict external work host runtime context builder is not registered",
        )
    return _STRICT_HOST_RUNTIME_CONTEXT_BUILDER(request, materialization, llm_adapter)


__all__ = [
    "StrictExternalWorkHostAgentInjectionError",
    "StrictExternalWorkHostRuntimeMaterialization",
    "build_strict_external_work_host_runtime_context",
    "materialize_with_strict_external_work_host_dependencies",
    "register_strict_external_work_host_runtime_context_builder",
]
