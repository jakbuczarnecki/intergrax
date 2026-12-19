# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from collections.abc import Sequence

from intergrax.agents.authoring.patterns.reflex import ReflexAgent
from intergrax.agents.authoring.patterns.types import (
    AgentEvaluation,
    CognitiveEvaluation,
    Observation,
    ReasoningResult,
)
from intergrax.contracts.agent_contract_meta import AgentContract, AgentRiskLevel
from intergrax.contracts.agent_step_context import AgentStepContext
from intergrax.contracts.sanctioned_external_work_operation import (
    SanctionedExternalWorkOperationPort,
)
from intergrax.integrations.contracts.external_work import ExternalWorkIntegration
from intergrax.llm_adapters._shared.adapter_response_builders import build_adapter_response
from intergrax.llm_adapters.base.base_llm_adapter import BaseLLMAdapter
from intergrax.llm_adapters.contracts.adapter_response import LLMAdapterResponse
from intergrax.memory.conversational_memory import ChatMessage
from intergrax.runtime.execution.agent_runtime_context import RuntimeContext
from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest
from intergrax.runtime.execution.lab_reference_agent_runtime import build_stub_agent_runtime_context
from intergrax.runtime.policy.meaningful_side_effect_authorization import (
    MeaningfulSideEffectAuthorizationBoundary,
)

from external_contractor_adapter.capabilities import CAPABILITIES
from external_contractor_adapter.contract import build_agent_contract

# LLM / catalog (Tier-3 host): intergrax/llm_adapters/USAGE.md — LLMProfile, ModelCatalog,
# optional LLMRoutingProfile on ApplicationEnvironmentProfile; agents use stub LLM below only in tests.


class _ExternalContractorAdapterStubLLM(BaseLLMAdapter):
    provider = "external_contractor_adapter"
    model = "external_contractor_adapter-stub"

    @property
    def context_window_tokens(self) -> int:
        return 128_000

    def generate_messages(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        run_id: str | None = None,
    ) -> LLMAdapterResponse:
        for msg in reversed(messages):
            if msg.content:
                return build_adapter_response(content=msg.content[:200])
        return build_adapter_response(content="external_contractor_adapter: (empty)")


class ExternalContractorAdapterAgent(ReflexAgent):
    """Tier-2 domain adapter — maps external work via injected ExternalWorkIntegration."""

    contract_id = "external_contractor_adapter"
    capabilities = tuple(CAPABILITIES)
    agent_name = "ExternalContractorAdapterAgent"
    agent_description = "Tier-2 adapter for governed external contractor agents (GEC)"
    risk_level = AgentRiskLevel.LOW
    max_steps = 10

    def __init__(
        self,
        *,
        external_work: ExternalWorkIntegration | None = None,
        authorization_boundary: MeaningfulSideEffectAuthorizationBoundary | None = None,
        sanctioned_operation_port: SanctionedExternalWorkOperationPort | None = None,
        require_sanctioned_external_work_mutations: bool = False,
    ) -> None:
        # Host / tests inject Protocol implementations — never constructed here.
        self._external_work = external_work
        self._authorization_boundary = authorization_boundary
        self._sanctioned_operation_port = sanctioned_operation_port
        self._require_sanctioned_external_work_mutations = require_sanctioned_external_work_mutations
        self._strict_host_runtime_materialization = None

    def get_contract(self) -> AgentContract:
        """Expose the declarative contract the host authority registers (``contract.py``)."""
        return build_agent_contract()

    def inject_sanctioned_external_work_host_dependencies(
        self,
        *,
        external_work: ExternalWorkIntegration,
        authorization_boundary: MeaningfulSideEffectAuthorizationBoundary | None,
        sanctioned_operation_port: SanctionedExternalWorkOperationPort,
        require_sanctioned_external_work_mutations: bool,
    ) -> ExternalContractorAdapterAgent:
        """Apply strict GCA host ports to this artifact-authorized instance (same identity)."""
        self._external_work = external_work
        self._authorization_boundary = authorization_boundary
        self._sanctioned_operation_port = sanctioned_operation_port
        self._require_sanctioned_external_work_mutations = require_sanctioned_external_work_mutations
        return self

    def inject_strict_external_work_host_runtime_materialization(
        self,
        materialization: object,
    ) -> ExternalContractorAdapterAgent:
        from external_contractor_adapter.strict_host_dependency_injection import (
            StrictExternalWorkHostRuntimeMaterialization,
        )

        if not isinstance(materialization, StrictExternalWorkHostRuntimeMaterialization):
            raise TypeError(
                "strict external work runtime materialization requires StrictExternalWorkHostRuntimeMaterialization",
            )
        self._strict_host_runtime_materialization = materialization
        return self

    def build_context(self, request: RuntimeRequest) -> RuntimeContext:
        if self._require_sanctioned_external_work_mutations:
            binding = self._strict_host_runtime_materialization
            if binding is None:
                from external_contractor_adapter.strict_host_dependency_injection import (
                    StrictExternalWorkHostAgentInjectionError,
                )

                raise StrictExternalWorkHostAgentInjectionError(
                    "strict production requires host runtime materialization binding",
                )
            return binding.materialize_runtime_context(
                request,
                _ExternalContractorAdapterStubLLM(),
            )
        return build_stub_agent_runtime_context(
            request,
            _ExternalContractorAdapterStubLLM(),
            enable_rag=False,
            production_mode=False,
        )

    async def perceive(self, step_ctx: AgentStepContext) -> Observation:
        has_integration = self._external_work is not None
        return Observation(
            summary=("external_work_ready" if has_integration else "external_work_integration_missing"),
            data={
                "task_id": step_ctx.task_id,
                "run_id": step_ctx.run_id,
                "has_external_work_integration": has_integration,
            },
        )

    async def reason(
        self,
        step_ctx: AgentStepContext,
        observation: Observation,
    ) -> ReasoningResult:
        _ = step_ctx
        return ReasoningResult(thought=observation.summary)

    async def act(
        self,
        step_ctx: AgentStepContext,
        reasoning: ReasoningResult,
    ) -> dict[str, object]:
        _ = reasoning
        from external_contractor_adapter.steps.domain_job import run_domain_job

        return await run_domain_job(
            step_ctx,
            external_work=self._external_work,
            authorization_boundary=self._authorization_boundary,
            sanctioned_operation_port=self._sanctioned_operation_port,
            require_sanctioned_external_work_mutations=(self._require_sanctioned_external_work_mutations),
        )

    def evaluate(
        self,
        step_ctx: AgentStepContext,
        output: dict[str, object],
    ) -> AgentEvaluation:
        _ = step_ctx
        domain = output.get("domain_summary")
        reason = "external_work_mapped"
        if isinstance(domain, dict):
            reason = str(domain.get("reason") or reason)
        return AgentEvaluation(
            verdict=CognitiveEvaluation.COMPLETE,
            reason=reason,
            confidence=0.9,
        )
