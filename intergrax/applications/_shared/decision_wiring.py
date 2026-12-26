# © Artur Czarnecki. All rights reserved.

"""Tier-3 Decision flow wiring (DS-MIG-01 / DS-MIG-02 / P0-A)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial
from json import dumps

from intergrax.applications._shared.application_decision_composition import (
    ApplicationDecisionComposition,
    ApplicationDecisionCompositionError,
    ApplicationDecisionWiringSpec,
    compose_application_decision,
    compose_application_decision_exposure_selection,
)
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.environment_profile.sub_profiles import DecisionProfile
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.concurrent_execution_work import ConcurrentExecutionWorkPolicy
from intergrax.contracts.council_strategy import (
    CouncilDeliberationResult,
    CouncilDisagreementAnalyzer,
    CouncilResolutionDisposition,
    CouncilStrategy,
    CouncilSynthesizer,
)
from intergrax.contracts.decision_flow_gate import (
    DecisionFlowGate,
    DecisionFlowIdentitySeed,
    DecisionFlowRequest,
    DecisionFlowResult,
    DecisionFlowScope,
)
from intergrax.contracts.decision_verification_stage import VerificationStageRegistration
from intergrax.contracts.host_orchestration_application_wiring_target import (
    HostOrchestrationApplicationWiringTarget,
)
from intergrax.core.plugins.admission import PluginProvenanceAdmission
from intergrax.llm.messages import ChatMessage
from intergrax.runtime.decision_flow_host import evaluate_agent_execution_flow
from intergrax.runtime.decision_verification_composition import ToolWiringEvalVerificationBridge
from intergrax.runtime.execution.council_deliberation import (
    EvidenceAdmission,
    execute_council_deliberation,
)
from intergrax.runtime.execution.execution_work_port import ExecutionWorkPort
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead


def application_decision_wiring_spec(
    *,
    verify_graph_final: bool = True,
    verify_uaep_step: bool = False,
    max_revisions: int = 0,
) -> ApplicationDecisionWiringSpec:
    """Build and validate one immutable Decision wiring spec."""
    if max_revisions < 0:
        raise ValueError("ApplicationDecisionWiringSpec.max_revisions must be >= 0")
    if not verify_graph_final and not verify_uaep_step:
        raise ValueError(
            "ApplicationDecisionWiringSpec requires at least one supported scope",
        )
    return ApplicationDecisionWiringSpec(
        verify_graph_final=verify_graph_final,
        verify_uaep_step=verify_uaep_step,
        max_revisions=max_revisions,
    )


DEFAULT_APPLICATION_DECISION_WIRING_SPEC = application_decision_wiring_spec()


def application_decision_wiring_spec_from_profile(
    profile: DecisionProfile,
) -> ApplicationDecisionWiringSpec:
    """Translate host ``DecisionProfile`` into immutable Decision wiring spec."""
    return application_decision_wiring_spec(
        verify_graph_final=profile.flow.verify_graph_final,
        verify_uaep_step=profile.flow.verify_uaep_step,
        max_revisions=profile.flow.max_revisions,
    )


def application_decision_wiring_spec_from_environment(
    env: ApplicationEnvironmentProfile,
) -> ApplicationDecisionWiringSpec:
    """Resolve Decision wiring spec from the host environment profile."""
    return application_decision_wiring_spec_from_profile(env.decision_profile)


# Bound Council: call with ``deliberation_input`` and, when the host has one, ``budget_ledger``.
ApplicationCouncil = Callable[..., Awaitable[CouncilDeliberationResult[AgentExecutionResult]]]


def agent_result_position_key(result: AgentExecutionResult) -> object:
    """Position of an agent answer: status, summary, structured data and artifacts.

    Identity, cost, duration, confidence, tool lists and remarks are not the answer. A failed or
    empty result, or content without a canonical JSON form, has no key and agrees with nothing.
    """
    summary = result.summary.strip()
    if result.status is AgentExecutionStatus.FAILED:
        return None
    if not (summary or result.structured_data or result.artifacts):
        return None
    try:
        content = dumps([result.structured_data, result.artifacts], sort_keys=True, allow_nan=False)
    except (TypeError, ValueError):
        return None
    return (result.status.value, summary, content)


def compose_application_council(
    *,
    strategy: CouncilStrategy,
    work_port: ExecutionWorkPort[tuple[ChatMessage, ...], AgentExecutionResult, AgentExecutionResult],
    concurrent_work_policy: ConcurrentExecutionWorkPolicy,
    disagreement_analyzer: CouncilDisagreementAnalyzer[AgentExecutionResult],
    synthesizer: CouncilSynthesizer[AgentExecutionResult],
    admit_evidence: EvidenceAdmission | None = None,
    escalation_authority: str | None = None,
    position_key: Callable[[AgentExecutionResult], object] = agent_result_position_key,
) -> ApplicationCouncil:
    """Bind the existing Council to host ports; without ``admit_evidence`` a conflict only escalates.

    Failed participants are recorded as absent instead of failing the whole deliberation.
    """
    return partial(
        execute_council_deliberation,
        strategy=strategy,
        work_port=work_port,
        concurrent_work_policy=concurrent_work_policy,
        disagreement_analyzer=disagreement_analyzer,
        synthesizer=synthesizer,
        resilient_participant_failures=True,
        admit_evidence=admit_evidence,
        escalation_authority=escalation_authority,
        position_key=position_key,
    )


@dataclass(frozen=True, slots=True)
class ApplicationDecisionWiring:
    """Resolved Decision flow artifacts for a Tier-3 host."""

    gate: DecisionFlowGate[AgentExecutionResult]
    verify_graph_final: bool
    verify_uaep_step: bool
    composition: ApplicationDecisionComposition | None = None
    plugin_provenance: PluginProvenanceAdmission | None = None
    council: ApplicationCouncil | None = None


@dataclass(frozen=True, slots=True)
class CouncilDecisionOutcome:
    """A Council deliberation after the host gate; a deadlock has no verdict and is escalated."""

    deliberation: CouncilDeliberationResult[AgentExecutionResult]
    flow: DecisionFlowResult[AgentExecutionResult] | None

    @property
    def escalated(self) -> bool:
        return self.deliberation.disposition is CouncilResolutionDisposition.DEADLOCK


async def deliberate_through_decision_gate(
    wiring: ApplicationDecisionWiring,
    *,
    deliberation_input: object,
    budget_ledger: object | None = None,
) -> CouncilDecisionOutcome:
    """Run the composed Council; only the host gate can accept a synthesized candidate."""
    if wiring.council is None:
        raise ApplicationDecisionCompositionError("this host composed no Council")
    arguments: dict[str, object] = {"deliberation_input": deliberation_input}
    if budget_ledger is not None:
        arguments["budget_ledger"] = budget_ledger
    deliberation = await wiring.council(**arguments)
    if deliberation.disposition is CouncilResolutionDisposition.DEADLOCK:
        return CouncilDecisionOutcome(deliberation, None)
    candidate = deliberation.candidate
    if candidate is None:
        raise ApplicationDecisionCompositionError("synthesized Council result without a candidate")
    flow = await evaluate_agent_execution_flow(
        wiring.gate,
        DecisionFlowRequest(
            identity_seed=DecisionFlowIdentitySeed(
                scope=candidate.identity.scope,
                tenant_id=candidate.identity.tenant_id,
                execution=candidate.identity.execution,
                decision_id=candidate.identity.decision_id,
            ),
            artifact_kind=candidate.artifact.kind,
            payload=candidate.artifact.content,
            flow_scope=DecisionFlowScope.GRAPH_FINAL,
        ),
    )
    return CouncilDecisionOutcome(deliberation, flow)


def resolve_application_decision_agent_id(
    registry: AgentRegistryRead,
    env: ApplicationEnvironmentProfile,
) -> str:
    """Resolve the primary agent id used for Decision verification pipeline wiring."""
    graph_spec = env.graph_spec
    if graph_spec is not None and graph_spec.nodes:
        return graph_spec.nodes[0].agent_id
    agent_ids = registry.list_agent_ids()
    if not agent_ids:
        raise ValueError("registry must contain at least one agent for decision wiring")
    return agent_ids[0]


def wire_application_decision(
    *,
    registry: AgentRegistryRead,
    agent_id: str,
    spec: ApplicationDecisionWiringSpec,
    environment: ApplicationEnvironmentProfile,
    capability: str | None = None,
    eval_bridge: ToolWiringEvalVerificationBridge | None = None,
    extra_verification_stages: tuple[VerificationStageRegistration[AgentExecutionResult], ...] = (),
    plugin_provenance: PluginProvenanceAdmission | None = None,
    council: ApplicationCouncil | None = None,
) -> ApplicationDecisionWiring:
    """Materialize one reusable Decision flow gate from explicit composition spec.

    ``council`` is off unless the host declares it; the gate is composed the same way either way.
    """
    contract = registry.get_contract(agent_id)
    composed = compose_application_decision(
        environment=environment,
        contract=contract,
        spec=spec,
        capability=capability,
        eval_bridge=eval_bridge,
        extra_verification_stages=extra_verification_stages,
        plugin_provenance=plugin_provenance,
    )
    return ApplicationDecisionWiring(
        gate=composed.gate,
        verify_graph_final=composed.verify_graph_final,
        verify_uaep_step=composed.verify_uaep_step,
        composition=composed,
        plugin_provenance=plugin_provenance,
        council=council,
    )


def wire_application_decision_flow(
    *,
    registry: AgentRegistryRead,
    agent_id: str,
    environment: ApplicationEnvironmentProfile,
    capability: str | None = None,
    verify_graph_final: bool = True,
    verify_uaep_step: bool = False,
    max_revisions: int = 0,
    eval_bridge: ToolWiringEvalVerificationBridge | None = None,
    plugin_provenance: PluginProvenanceAdmission | None = None,
) -> ApplicationDecisionWiring:
    """Materialize Decision flow wiring from explicit scope and revision flags."""
    spec = application_decision_wiring_spec(
        verify_graph_final=verify_graph_final,
        verify_uaep_step=verify_uaep_step,
        max_revisions=max_revisions,
    )
    return wire_application_decision(
        registry=registry,
        agent_id=agent_id,
        spec=spec,
        environment=environment,
        capability=capability,
        eval_bridge=eval_bridge,
        plugin_provenance=plugin_provenance,
    )


def apply_application_decision_wiring(
    target: HostOrchestrationApplicationWiringTarget,
    wiring: ApplicationDecisionWiring,
    *,
    environment: ApplicationEnvironmentProfile | None = None,
) -> None:
    """Attach resolved Decision flow gate to an existing orchestration host target."""
    target.apply_decision_flow_gate(
        wiring.gate,
        verify_uaep_step=wiring.verify_uaep_step,
        verify_graph_final=wiring.verify_graph_final,
    )
    if environment is not None:
        exposure_selection = compose_application_decision_exposure_selection(
            environment,
            plugin_provenance=wiring.plugin_provenance,
        )
        target.apply_decision_exposure_selection(exposure_selection)
