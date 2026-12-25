# © Artur Czarnecki. All rights reserved.

"""Investigator agent — lifecycle via UAEP; model-owned reasoning with bounded tool loop."""

from __future__ import annotations

from intergrax.agents.agent_contract import Agent
from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.contracts.agent_decision import AgentDecision, AgentDecisionType
from intergrax.contracts.agent_run import AgentRunError, AgentRunRequest, AgentRunResult
from intergrax.contracts.agent_run_enums import AgentRunErrorCode, AgentRunStatus, TerminalReason
from intergrax.contracts.agent_step import AgentStep, StepOutput
from intergrax.contracts.capability import CapabilityMatchResult
from intergrax.contracts.evidence_claims import ClaimResolution
from intergrax.contracts.runtime_execution_context import RuntimeExecutionContext
from intergrax.runtime.diagnostics.investigation_contracts import IncidentInvestigationInput
from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest
from intergrax.runtime.nexus.context.metadata_keys import AgentContextMetadataKey
from intergrax.runtime.nexus.engine.runtime_context import RuntimeContext
from intergrax.runtime.nexus.engine.runtime_state import RuntimeState
from intergrax.runtime.nexus.tracing.trace_models import TraceComponent, TraceLevel
from platform_proofs.scenarios.ai_incident_investigation.application.completion_alignment import (
    CompletionAlignmentState,
    CompletionAlignmentStatus,
    assess_completion_alignment,
)
from platform_proofs.scenarios.ai_incident_investigation.application.completion_alignment_correction import (
    correction_decision_for_domain_alignment,
    primary_alignment_validation_error,
)
from platform_proofs.scenarios.ai_incident_investigation.application.completion_alignment_telemetry import (
    emit_completion_alignment_diag_v1,
)
from platform_proofs.scenarios.ai_incident_investigation.application.completion_revision_context import (
    CompletionAlignmentRevisionContext,
    build_completion_alignment_revision_context,
)
from platform_proofs.scenarios.ai_incident_investigation.application.evidence_gathering import (
    gather_incident_evidence,
)
from platform_proofs.scenarios.ai_incident_investigation.application.evidence_phase_context import (
    derive_evidence_phase_context,
)
from platform_proofs.scenarios.ai_incident_investigation.application.incident_reasoning import (
    PriorInvestigationState,
    build_investigation_summary,
    completion_mode_from_intent,
    completion_mode_from_proposal,
    convert_proposal_to_pending_claims,
    emit_reasoning_observability,
    extract_prior_investigation_state,
    propose_incident_reasoning,
)
from platform_proofs.scenarios.ai_incident_investigation.application.incident_scope import IncidentScope
from platform_proofs.scenarios.ai_incident_investigation.application.investigator_contract import (
    INVESTIGATOR_AGENT_ID,
    INVESTIGATOR_CAPABILITY,
    incident_investigator_contract,
)
from platform_proofs.scenarios.ai_incident_investigation.application.observability import (
    IncidentCompletionAlignmentDiagV1,
)
from platform_proofs.scenarios.ai_incident_investigation.application.runtime_composition import (
    INVESTIGATOR_NODE_ID,
    ScenarioRuntimeComposition,
    build_agent_runtime_context,
)
from platform_proofs.scenarios.ai_incident_investigation.application.scenario_contract import (  # noqa: F401
    COMPARISON_EVIDENCE_ID,
    COMPLETION_SUPPORTED_DIAGNOSIS,
    COMPLETION_UNRESOLVED,
    DIAGNOSIS_KIND,
    H2_CLAIM_ID,
    H3_CLAIM_ID,
    INCIDENT_EVIDENCE_IDS,
    INITIAL_CLAIM_ID,
    REVISED_CLAIM_ID,
    STAFFING_ATTENDANCE_EVIDENCE_ID,
    STAFFING_PRELIMINARY_EVIDENCE_ID,
    TELEMETRY_EVIDENCE_ID,
    THROUGHPUT_EVIDENCE_ID,
    WORKLOAD_EVIDENCE_ID,
)
from platform_proofs.scenarios.ai_incident_investigation.application.tools import SCENARIO_TOOL_IDS
from platform_proofs.scenarios.ai_incident_investigation.application.validation import (
    apply_critic_claim_resolutions,
    authoritative_supported_diagnosis_present,
)

_COMPLETION_ALIGNMENT_CORRECTION_BUDGET = 1


def _extract_critic_feedback(ctx: RuntimeExecutionContext, is_revision: bool) -> list[str]:
    if not is_revision:
        return []
    request_feedback = (ctx.request.metadata or {}).get("critic_feedback")
    if isinstance(request_feedback, list):
        return [str(item) for item in request_feedback]
    raw_feedback = ctx.metadata.get("critic_feedback")
    if isinstance(raw_feedback, list):
        return [str(item) for item in raw_feedback]
    return []


def _is_revision(ctx: RuntimeExecutionContext) -> bool:
    if (ctx.request.metadata or {}).get("critic_feedback"):
        return True
    raw_feedback = ctx.metadata.get("critic_feedback")
    return isinstance(raw_feedback, list) and bool(raw_feedback)


def _alignment_correction_budget_remaining(is_revision: bool) -> int:
    if is_revision:
        return 0
    return _COMPLETION_ALIGNMENT_CORRECTION_BUDGET


def _build_alignment_revision_context_from_prior(
    prior_state: PriorInvestigationState,
    *,
    critic_feedback: tuple[str, ...],
    is_revision: bool,
) -> CompletionAlignmentRevisionContext | None:
    if not is_revision:
        return None
    if primary_alignment_validation_error(critic_feedback) is None:
        return None
    if prior_state.claim_set is None or prior_state.completion_intent is None:
        return None
    prior_completion_mode = completion_mode_from_intent(prior_state.completion_intent)
    domain_payload = {
        "claim_set": prior_state.claim_set.model_dump(mode="json"),
        "claim_hypothesis_bindings": [
            binding.model_dump(mode="json") for binding in prior_state.claim_hypothesis_bindings
        ],
        "evidence_nodes": list(prior_state.evidence_nodes),
        "completion_mode": prior_completion_mode,
    }
    resolved_claim_set = apply_critic_claim_resolutions(
        prior_state.claim_set,
        domain_payload,
        bindings=prior_state.claim_hypothesis_bindings,
    )
    has_supported_diagnosis = any(claim.resolution is ClaimResolution.SUPPORTED for claim in resolved_claim_set.claims)
    semantic_decision = correction_decision_for_domain_alignment(
        completion_mode=prior_completion_mode,
        has_supported_diagnosis=has_supported_diagnosis,
        proposal_structurally_valid=True,
        evaluator_iterations_remaining=1,
    )
    if not semantic_decision.alignment_correctable:
        return None
    return build_completion_alignment_revision_context(
        resolved_claim_set=resolved_claim_set,
        bindings=prior_state.claim_hypothesis_bindings,
        prior_completion_mode=prior_completion_mode,
    )


def _prior_metadata(ctx: RuntimeExecutionContext) -> dict[str, object]:
    request_meta = dict(ctx.request.metadata or {}) if ctx.request is not None else {}
    if AgentContextMetadataKey.PRIOR_AGENT_OUTPUTS in request_meta:
        return request_meta
    prior = ctx.metadata.get(AgentContextMetadataKey.PRIOR_AGENT_OUTPUTS)
    if isinstance(prior, dict):
        return {AgentContextMetadataKey.PRIOR_AGENT_OUTPUTS: prior}
    return request_meta


class IncidentInvestigatorAgent(Agent):
    def __init__(
        self,
        station_id: str,
        runtime_composition: ScenarioRuntimeComposition,
        incident_scope: IncidentScope,
        evidence_store: object | None = None,
        investigation_input: IncidentInvestigationInput | None = None,
    ) -> None:
        from platform_proofs.scenarios.ai_incident_investigation.application.tools import ScenarioEvidenceStore

        self._station_id = station_id
        self._runtime_composition = runtime_composition
        self._incident_scope = incident_scope
        self._evidence_store = evidence_store if isinstance(evidence_store, ScenarioEvidenceStore) else None
        self._investigation_input = investigation_input

    async def run(self, request: AgentRunRequest) -> AgentRunResult:
        """Typed public run contract: this scenario agent executes through ``run_step`` only.

        The abstract ``Agent.run`` must exist for the class to be instantiable. The investigation is a
        graph step that needs a bound runtime state, so a direct ``run`` fails closed instead of
        pretending to investigate.
        """
        _ = request
        return AgentRunResult(
            status=AgentRunStatus.FAILED,
            errors=[
                AgentRunError(
                    code=AgentRunErrorCode.INTERNAL_ERROR,
                    message="incident_investigator_executes_through_run_step",
                )
            ],
            terminal_reason=TerminalReason.ERROR,
        )

    def get_contract(self) -> AgentContract:
        return incident_investigator_contract()

    def can_handle(self, task_context: object) -> CapabilityMatchResult:
        capability = getattr(task_context, "capability", None)
        if capability == INVESTIGATOR_CAPABILITY:
            return CapabilityMatchResult(
                matched=True,
                agent_id=INVESTIGATOR_AGENT_ID,
                matched_capabilities=[INVESTIGATOR_CAPABILITY],
                score=1.0,
            )
        return CapabilityMatchResult(matched=False)

    def build_context(self, request: RuntimeRequest) -> RuntimeContext:
        return build_agent_runtime_context(request, self._runtime_composition)

    def get_steps(self, context: RuntimeExecutionContext) -> list[AgentStep]:
        _ = context
        return [
            AgentStep(
                step_id="investigate",
                step_name="investigate",
                step_index=0,
                trace_label=INVESTIGATOR_CAPABILITY,
                allowed_tools=list(SCENARIO_TOOL_IDS),
            )
        ]

    async def run_step(self, step: AgentStep, ctx: RuntimeExecutionContext) -> StepOutput:
        _ = step
        is_revision = _is_revision(ctx)
        runtime_state = ctx.metadata.get("runtime_state")
        if not isinstance(runtime_state, RuntimeState):
            raise RuntimeError("runtime_state_not_bound_for_tool_runtime")

        node_id = str((ctx.request.metadata or {}).get("graph_node_id") or ctx.node_id or "")
        prior_state = extract_prior_investigation_state(
            _prior_metadata(ctx),
            node_id=node_id or None,
        )
        critic_feedback = _extract_critic_feedback(ctx, is_revision)
        alignment_revision_context = _build_alignment_revision_context_from_prior(
            prior_state,
            critic_feedback=tuple(critic_feedback),
            is_revision=is_revision,
        )

        gathering = await gather_incident_evidence(
            runtime_state=runtime_state,
            registry=self._runtime_composition.tool_registry,
            scope=self._incident_scope,
            is_revision=is_revision,
            critic_feedback=critic_feedback,
            prior_evidence=prior_state.evidence_nodes,
            evidence_store=self._evidence_store,
        )

        evidence_nodes = list(gathering.evidence_nodes)
        evidence_phase_context = derive_evidence_phase_context(gathering.stop_reason)
        proposal = propose_incident_reasoning(
            runtime_state=runtime_state,
            evidence_nodes=evidence_nodes,
            prior_state=prior_state,
            critic_feedback=critic_feedback,
            is_revision=is_revision,
            evidence_phase_context=evidence_phase_context,
            investigation_input=self._investigation_input,
            alignment_revision_context=alignment_revision_context,
        )
        pending_conversion = convert_proposal_to_pending_claims(
            proposal,
            evidence_nodes=evidence_nodes,
            prior_claim_set=prior_state.claim_set,
            prior_bindings=prior_state.claim_hypothesis_bindings,
            critic_feedback=critic_feedback,
        )
        pending_claim_set = pending_conversion.claim_set
        claim_bindings = pending_conversion.bindings
        completion_mode = completion_mode_from_proposal(proposal)
        preview_domain_payload = {
            "claim_set": pending_claim_set.model_dump(mode="json"),
            "claim_hypothesis_bindings": [binding.model_dump(mode="json") for binding in claim_bindings],
            "evidence_nodes": evidence_nodes,
            "completion_mode": completion_mode,
        }
        has_supported_diagnosis = authoritative_supported_diagnosis_present(
            pending_claim_set,
            preview_domain_payload,
            bindings=claim_bindings,
        )
        alignment = assess_completion_alignment(
            CompletionAlignmentState(
                completion_mode=completion_mode,
                has_supported_diagnosis=has_supported_diagnosis,
            )
        )
        budget_remaining = _alignment_correction_budget_remaining(is_revision)
        correction_decision = correction_decision_for_domain_alignment(
            completion_mode=completion_mode,
            has_supported_diagnosis=has_supported_diagnosis,
            proposal_structurally_valid=pending_claim_set is not None,
            evaluator_iterations_remaining=budget_remaining,
        )
        semantic_correction_decision = correction_decision_for_domain_alignment(
            completion_mode=completion_mode,
            has_supported_diagnosis=has_supported_diagnosis,
            proposal_structurally_valid=pending_claim_set is not None,
            evaluator_iterations_remaining=1,
        )
        alignment_correction_succeeded = (
            is_revision
            and alignment.status is CompletionAlignmentStatus.ALIGNED
            and primary_alignment_validation_error(tuple(critic_feedback)) is not None
        )
        emit_completion_alignment_diag_v1(
            runtime_state=runtime_state,
            node_id=INVESTIGATOR_NODE_ID,
            completion_mode=completion_mode,
            supported_state_present=has_supported_diagnosis,
            assessment=alignment,
            correctable=semantic_correction_decision.alignment_correctable,
            supported_hypothesis_id=(
                alignment_revision_context.supported_hypothesis_id.value
                if alignment_revision_context is not None
                and alignment_revision_context.supported_hypothesis_id is not None
                else None
            ),
            supported_resolution=(
                alignment_revision_context.supported_resolution.value
                if alignment_revision_context is not None
                and alignment_revision_context.supported_resolution is not None
                else None
            ),
        )
        runtime_state.trace_event(
            component=TraceComponent.PLANNER,
            step="incident_completion_alignment",
            message="Incident investigator completion alignment assessment",
            level=TraceLevel.INFO,
            payload=IncidentCompletionAlignmentDiagV1(
                completion_mode=completion_mode,
                has_supported_diagnosis=has_supported_diagnosis,
                alignment_status=alignment.status.value,
                mismatch_reason=(alignment.mismatch_reason.value if alignment.mismatch_reason is not None else None),
                revision_pass=is_revision,
                revision_authoritative_context_present=alignment_revision_context is not None,
                supported_hypothesis_id=(
                    alignment_revision_context.supported_hypothesis_id.value
                    if alignment_revision_context is not None
                    and alignment_revision_context.supported_hypothesis_id is not None
                    else None
                ),
                supported_resolution=(
                    alignment_revision_context.supported_resolution.value
                    if alignment_revision_context is not None
                    and alignment_revision_context.supported_resolution is not None
                    else None
                ),
                alignment_mismatch_detected=correction_decision.alignment_mismatch_detected,
                alignment_direction=(
                    correction_decision.direction.value if correction_decision.direction is not None else None
                ),
                alignment_correctable=semantic_correction_decision.alignment_correctable,
                alignment_correction_attempted=is_revision
                and primary_alignment_validation_error(tuple(critic_feedback)) is not None,
                alignment_correction_attempt_index=1 if is_revision else None,
                alignment_correction_succeeded=alignment_correction_succeeded,
                alignment_correction_exhausted=(
                    semantic_correction_decision.alignment_mismatch_detected
                    and semantic_correction_decision.alignment_correctable
                    and budget_remaining <= 0
                ),
            ),
        )
        emit_reasoning_observability(
            runtime_state=runtime_state,
            proposal=proposal,
            claim_set=pending_claim_set,
            bindings=claim_bindings,
            is_revision=is_revision,
            critic_feedback=critic_feedback,
        )

        summary = build_investigation_summary(proposal, is_revision=is_revision)
        domain_payload = {
            "claim_set": pending_claim_set.model_dump(mode="json"),
            "claim_hypothesis_bindings": [binding.model_dump(mode="json") for binding in claim_bindings],
            "evidence_nodes": evidence_nodes,
            "reasoning_proposal": proposal.model_dump(mode="json"),
            "active_hypothesis": proposal.preferred_hypothesis_id,
            "completion_mode": completion_mode,
            "tool_invocations": gathering.tool_invocations,
            "revision_pass": is_revision,
            "initial_evidence_ids": list(gathering.initial_evidence_ids),
            "evidence_gathering_stop_reason": gathering.stop_reason,
            "tool_execution_order": list(gathering.tool_execution_order),
            "planner_decisions": list(gathering.planner_decisions),
        }
        return StepOutput(
            step_id=step.step_id,
            summary=summary,
            data={"domain_summary": domain_payload},
        )

    def decide_after_step(
        self,
        step: AgentStep,
        output: StepOutput | None,
        ctx: RuntimeExecutionContext,
    ) -> AgentDecision:
        _ = step, output, ctx
        return AgentDecision(
            type=AgentDecisionType.COMPLETE,
            reason="incident investigation step complete",
        )
