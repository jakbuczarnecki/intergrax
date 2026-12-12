# © Artur Czarnecki. All rights reserved.

"""Incident investigation application entry — Nexus-backed execution via scenario runtime."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from intergrax.applications._shared.scenario_runtime_baseline import (
    ScenarioExecutionRequest,
    ScenarioLabAgentRegistration,
    ScenarioRuntimeExecutionResult,
    build_scenario_lab_agent_registry,
    execute_scenario_task,
)
from intergrax.contracts.evidence_claims import (
    ClaimResolution,
    EvidenceChallenge,
    EvidenceClaimSet,
    validate_evidence_claim_id,
)
from intergrax.contracts.execution_identity import validate_run_id
from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter
from intergrax.runtime.diagnostics import ProblemId
from intergrax.runtime.diagnostics.investigation_contracts import (
    IncidentInvestigationInput,
    InvestigationConclusion,
    InvestigationConclusionStatus,
    validate_investigation_conclusion,
)
from intergrax.runtime.migration.legacy_critic_contracts import LegacyCriticVerdict
from intergrax.runtime.nexus.tracing.execution.reconciliation_phase import (
    ReconciliationPhaseValue,
)
from intergrax.runtime.observability.qualification_runtime_trace import (
    DeferredPersistedTraceFinalize,
)
from intergrax.tools.registry import ToolRegistry
from platform_proofs.scenarios.ai_incident_investigation.application.completion_alignment_telemetry import (
    emit_completion_alignment_qualification_trace,
)
from platform_proofs.scenarios.ai_incident_investigation.application.completion_transition import (
    PreReconciliationTransitionState,
    PreReconciliationValidationError,
    decide_pre_reconciliation_transition,
)
from platform_proofs.scenarios.ai_incident_investigation.application.critic_adapter import (
    apply_challenge_lifecycle,
    legacy_verdict_from_validation_errors,
)
from platform_proofs.scenarios.ai_incident_investigation.application.decision_verification_stage import (
    COMPLETION_ALIGNMENT_REQUIREMENT_CODE,
    COMPLETION_ALIGNMENT_REQUIREMENT_CODES,
)
from platform_proofs.scenarios.ai_incident_investigation.application.execution_payload import (
    domain_payload_from_execution,
)
from platform_proofs.scenarios.ai_incident_investigation.application.incident_data_contracts import (
    IncidentOperationalData,
)
from platform_proofs.scenarios.ai_incident_investigation.application.incident_reasoning import (
    claim_id_for_hypothesis,
    parse_claim_hypothesis_bindings,
)
from platform_proofs.scenarios.ai_incident_investigation.application.incident_scope import IncidentScope
from platform_proofs.scenarios.ai_incident_investigation.application.investigator_agent import (
    COMPARISON_EVIDENCE_ID,
    INVESTIGATOR_CAPABILITY,
    STAFFING_ATTENDANCE_EVIDENCE_ID,
    TELEMETRY_EVIDENCE_ID,
    IncidentInvestigatorAgent,
)
from platform_proofs.scenarios.ai_incident_investigation.application.investigator_contract import (
    incident_investigator_contract,
)
from platform_proofs.scenarios.ai_incident_investigation.application.runtime_composition import (
    INVESTIGATOR_NODE_ID,
    ScenarioRuntimeComposition,
    build_scenario_environment_profile,
    build_scenario_runtime_composition,
    prepare_incident_execution_runtime,
)
from platform_proofs.scenarios.ai_incident_investigation.application.scenario_contract import (
    COMPLETION_SUPPORTED_DIAGNOSIS,
    COMPLETION_UNRESOLVED,
    INITIAL_CLAIM_ID,
    THROUGHPUT_EVIDENCE_ID,
    WORKLOAD_EVIDENCE_ID,
)
from platform_proofs.scenarios.ai_incident_investigation.application.scenario_execution_provenance import (
    ScenarioExecutionProvenance,
    scenario_execution_provenance,
)
from platform_proofs.scenarios.ai_incident_investigation.application.tools import (
    ScenarioEvidenceStore,
    register_scenario_tools,
)
from platform_proofs.scenarios.ai_incident_investigation.application.validation import (
    UNSUPPORTED_INFERENCE_ERROR,
    apply_critic_claim_resolutions,
)

OUTCOME_RESOLVED = "RESOLVED"
OUTCOME_UNRESOLVED = "UNRESOLVED"
STANDALONE_SCENARIO_TENANT_ID = "scenario-tenant"
SYNTHETIC_SCENARIO_TENANT_ID = STANDALONE_SCENARIO_TENANT_ID
TERMINAL_STATE_NOT_ACCEPTED = "incident_terminal_state_not_accepted"
EVALUATOR_LOOP_MAX_ITERATIONS = 0


def is_resolved_completion(
    *,
    decision_accepted: bool,
    has_supported_diagnosis: bool,
    completion_mode: str,
) -> bool:
    return decision_accepted and has_supported_diagnosis and completion_mode == COMPLETION_SUPPORTED_DIAGNOSIS


def is_epistemic_unresolved_completion(
    *,
    decision_accepted: bool,
    has_supported_diagnosis: bool,
    completion_mode: str,
) -> bool:
    return decision_accepted and not has_supported_diagnosis and completion_mode == COMPLETION_UNRESOLVED


def derive_terminal_outcome(
    *,
    decision_accepted: bool,
    has_supported_diagnosis: bool,
    completion_mode: str,
) -> str:
    """Project business RESOLVED/UNRESOLVED after platform Decision System acceptance."""
    if not decision_accepted:
        raise RuntimeError(TERMINAL_STATE_NOT_ACCEPTED)
    if is_resolved_completion(
        decision_accepted=decision_accepted,
        has_supported_diagnosis=has_supported_diagnosis,
        completion_mode=completion_mode,
    ):
        return OUTCOME_RESOLVED
    if is_epistemic_unresolved_completion(
        decision_accepted=decision_accepted,
        has_supported_diagnosis=has_supported_diagnosis,
        completion_mode=completion_mode,
    ):
        return OUTCOME_UNRESOLVED
    raise RuntimeError(TERMINAL_STATE_NOT_ACCEPTED)


def platform_decision_accepted(task_state_value: str) -> bool:
    """True when canonical execution + Decision flow completed without terminal block."""
    return task_state_value == "completed"


TERMINAL_ACCEPTANCE_DIAGNOSTIC_PATH_ENV = "INTERGRAX_TERMINAL_ACCEPTANCE_DIAGNOSTIC_PATH"


@dataclass(frozen=True, slots=True)
class TerminalAcceptanceDiagnostic:
    platform_decision_accepted: bool
    has_supported_diagnosis: bool
    completion_mode: str
    revision_pass: bool
    evidence_gathering_stop_reason: str

    def to_json_dict(self) -> dict[str, object]:
        return {
            "platform_decision_accepted": self.platform_decision_accepted,
            "has_supported_diagnosis": self.has_supported_diagnosis,
            "completion_mode": self.completion_mode,
            "revision_pass": self.revision_pass,
            "evidence_gathering_stop_reason": self.evidence_gathering_stop_reason,
        }


def build_terminal_acceptance_diagnostic(
    *,
    platform_decision_accepted: bool,
    has_supported_diagnosis: bool,
    completion_mode: str,
    revision_pass: bool,
    evidence_gathering_stop_reason: str,
) -> TerminalAcceptanceDiagnostic:
    return TerminalAcceptanceDiagnostic(
        platform_decision_accepted=platform_decision_accepted,
        has_supported_diagnosis=has_supported_diagnosis,
        completion_mode=completion_mode,
        revision_pass=revision_pass,
        evidence_gathering_stop_reason=evidence_gathering_stop_reason,
    )


def persist_terminal_acceptance_diagnostic(diagnostic: TerminalAcceptanceDiagnostic) -> None:
    path_raw = os.environ.get(TERMINAL_ACCEPTANCE_DIAGNOSTIC_PATH_ENV, "").strip()
    if not path_raw:
        return
    try:
        path = Path(path_raw)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(diagnostic.to_json_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    except OSError:
        return


@dataclass(frozen=True, slots=True)
class ScenarioExecutionResult:
    outcome: str
    terminal_summary: str
    claim_set: dict[str, Any]
    evidence_nodes: tuple[dict[str, Any], ...]
    initial_evidence_nodes: tuple[dict[str, Any], ...]
    tool_trace_count: int
    tool_invocations: int
    evaluator_loop_iterations: int
    critic_challenged: bool
    revision_used_tools: bool
    revision_pass: bool
    critic_verdict_passed: bool
    leak_scan_blob: str
    failed_critic_verdict: LegacyCriticVerdict | None
    evidence_challenge: EvidenceChallenge | None
    claim_hypothesis_bindings: tuple[dict[str, Any], ...] = ()
    challenged_claim_id: str | None = None
    planner_decisions: tuple[dict[str, Any], ...] = ()
    tool_execution_order: tuple[str, ...] = ()
    evidence_gathering_stop_reason: str = ""
    investigation_conclusion: InvestigationConclusion | None = None
    investigated_problem_ids: tuple[ProblemId, ...] = ()
    execution_tenant_id: str = STANDALONE_SCENARIO_TENANT_ID
    execution_provenance: ScenarioExecutionProvenance | None = None
    decision_pass_records: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True, slots=True)
class ScenarioRuntimeBundle:
    operational_data: IncidentOperationalData
    registry: ToolRegistry
    investigator: IncidentInvestigatorAgent
    runtime_composition: ScenarioRuntimeComposition
    evidence_store: ScenarioEvidenceStore
    investigation_input: IncidentInvestigationInput | None = None


def build_runtime_bundle(
    *,
    operational_data: IncidentOperationalData,
    runtime_composition: ScenarioRuntimeComposition | None = None,
    tenant_id: str = STANDALONE_SCENARIO_TENANT_ID,
    investigation_input: IncidentInvestigationInput | None = None,
    llm_adapter_override: LLMAdapter | None = None,
) -> ScenarioRuntimeBundle:
    environment = (
        runtime_composition.environment if runtime_composition is not None else build_scenario_environment_profile()
    )
    tool_registry = runtime_composition.tool_registry if runtime_composition is not None else ToolRegistry()
    evidence_store = register_scenario_tools(tool_registry, operational_data)
    composition = runtime_composition or ScenarioRuntimeComposition(
        environment=environment,
        tool_registry=tool_registry,
        llm_adapter_override=llm_adapter_override,
    )
    investigator = IncidentInvestigatorAgent(
        station_id=operational_data.station_id,
        runtime_composition=composition,
        incident_scope=IncidentScope.from_operational_defaults(
            station_id=operational_data.station_id,
        ),
        evidence_store=evidence_store,
        investigation_input=investigation_input,
    )
    if not composition.is_platform_attached:
        agent_registry = build_scenario_lab_agent_registry(
            ScenarioLabAgentRegistration(
                agent=investigator,
                contract=incident_investigator_contract(),
            )
        )
        composition = build_scenario_runtime_composition(
            registry=tool_registry,
            tenant_id=tenant_id,
            environment=composition.environment,
            composition=composition,
            agent_registry=agent_registry,
        )
    composition.tool_registry = composition.platform.env_wiring.tool_wiring.registry
    canonical_registry = composition.tool_registry
    return ScenarioRuntimeBundle(
        operational_data=operational_data,
        registry=canonical_registry,
        investigator=investigator,
        runtime_composition=composition,
        evidence_store=evidence_store,
        investigation_input=investigation_input,
    )


def investigation_conclusion_status_from_outcome(outcome: str) -> InvestigationConclusionStatus:
    if outcome == OUTCOME_RESOLVED:
        return InvestigationConclusionStatus.SUPPORTED
    if outcome == OUTCOME_UNRESOLVED:
        return InvestigationConclusionStatus.UNRESOLVED
    return InvestigationConclusionStatus.NOT_ACCEPTED


def build_investigation_conclusion(
    *,
    outcome: str,
    investigated_problem_ids: tuple[ProblemId, ...],
    claim_set: EvidenceClaimSet | None = None,
    summary: str | None = None,
) -> InvestigationConclusion | None:
    if not investigated_problem_ids:
        return None
    return validate_investigation_conclusion(
        InvestigationConclusion(
            status=investigation_conclusion_status_from_outcome(outcome),
            investigated_problem_ids=investigated_problem_ids,
            claim_set=claim_set,
            summary=summary or None,
        )
    )


def _leak_scan_blob(
    claim_set: dict[str, Any],
    evidence_nodes: tuple[dict[str, Any], ...],
) -> str:
    return json.dumps({"claim_set": claim_set, "evidence_nodes": evidence_nodes})


def _emit_reconciliation_phase_observation(
    deferred_trace: DeferredPersistedTraceFinalize | None,
    *,
    validation_invalid: bool,
    entered_reconciliation: bool,
    phase: ReconciliationPhaseValue,
) -> None:
    if deferred_trace is None:
        return
    deferred_trace.emit_reconciliation_phase_under_identity(
        validation_invalid=validation_invalid,
        entered_reconciliation=entered_reconciliation,
        phase=phase,
    )


def _decision_revision_records(task_result: Any) -> list[dict[str, Any]]:
    raw = task_result.metadata.get("decision_revision_records", [])
    return [dict(item) for item in raw if isinstance(item, dict)]


def _revision_gathered_follow_up_evidence(domain_payload: dict[str, Any]) -> bool:
    if not domain_payload.get("revision_pass"):
        return False
    raw_nodes = domain_payload.get("evidence_nodes")
    if not isinstance(raw_nodes, list):
        return False
    gathered = {
        str(node.get("evidence_id")) for node in raw_nodes if isinstance(node, dict) and node.get("evidence_id")
    }
    required = {
        str(COMPARISON_EVIDENCE_ID),
        str(STAFFING_ATTENDANCE_EVIDENCE_ID),
        str(TELEMETRY_EVIDENCE_ID),
    }
    return required.issubset(gathered)


async def execute_resolved_skeleton(
    bundle: ScenarioRuntimeBundle,
    *,
    semantic_verification_enabled: bool = False,
    max_decision_revisions: int = 1,
) -> ScenarioExecutionResult:
    composition = bundle.runtime_composition
    prepare_incident_execution_runtime(
        composition,
        semantic_verification_enabled=semantic_verification_enabled,
        max_decision_revisions=max_decision_revisions,
        completion_alignment_challenge=True,
    )
    platform = composition.platform

    execution_tenant_id = (
        bundle.investigation_input.tenant_id
        if bundle.investigation_input is not None
        else STANDALONE_SCENARIO_TENANT_ID
    )
    investigated_problem_ids: tuple[ProblemId, ...] = ()
    if bundle.investigation_input is not None:
        investigated_problem_ids = tuple(
            context.problem.problem_id for context in bundle.investigation_input.problem_contexts
        )

    platform_result = await execute_scenario_task(
        platform,
        ScenarioExecutionRequest(
            tenant_id=execution_tenant_id,
            message="Investigate Line 4 target attainment degradation",
            capability=INVESTIGATOR_CAPABILITY,
            hold_persisted_trace_finalize=True,
        ),
    )
    deferred_trace = platform_result.deferred_persisted_trace_finalize
    if not isinstance(deferred_trace, DeferredPersistedTraceFinalize):
        deferred_trace = None
    try:
        return await _complete_resolved_skeleton_after_platform_run(
            bundle=bundle,
            composition=composition,
            platform_result=platform_result,
            deferred_trace=deferred_trace,
            execution_tenant_id=execution_tenant_id,
            investigated_problem_ids=investigated_problem_ids,
        )
    finally:
        if isinstance(deferred_trace, DeferredPersistedTraceFinalize):
            await platform.orchestration_session.trace_lifecycle.finalize_deferred_persisted_trace(deferred_trace)


async def _complete_resolved_skeleton_after_platform_run(
    *,
    bundle: ScenarioRuntimeBundle,
    composition: ScenarioRuntimeComposition,
    platform_result: ScenarioRuntimeExecutionResult,
    deferred_trace: DeferredPersistedTraceFinalize | None,
    execution_tenant_id: str,
    investigated_problem_ids: tuple[ProblemId, ...],
) -> ScenarioExecutionResult:
    task_result = platform_result.task_result
    run_id = str(platform_result.run_id)
    final_execution = task_result.execution_result
    if final_execution is None:
        if task_result.state.value == "failed":
            raise RuntimeError(TERMINAL_STATE_NOT_ACCEPTED)
        raise RuntimeError("no agent executions produced")

    domain_payload = domain_payload_from_execution(final_execution)
    decision_records = _decision_revision_records(task_result)
    # Challenge and revision facts come from the persisted Decision records, not the agent flag.
    revision_pass = any(
        record.get("revision_disposition") == "allowed" and record.get("challenges") for record in decision_records
    )
    bindings = parse_claim_hypothesis_bindings(domain_payload.get("claim_hypothesis_bindings"))
    resolved_claim_set = apply_critic_claim_resolutions(
        EvidenceClaimSet.model_validate(dict(domain_payload.get("claim_set", {}))),
        domain_payload,
        bindings=bindings,
    )
    claim_set = resolved_claim_set.model_dump(mode="json")
    evidence_nodes = tuple(domain_payload.get("evidence_nodes", []))
    initial_ids_raw = domain_payload.get("initial_evidence_ids", [])
    if isinstance(initial_ids_raw, list) and initial_ids_raw:
        initial_id_set = {str(item) for item in initial_ids_raw}
        initial_evidence_nodes = tuple(
            node for node in evidence_nodes if str(node.get("evidence_id")) in initial_id_set
        )
    else:
        initial_evidence_nodes = evidence_nodes
    tool_invocations = int(domain_payload.get("tool_invocations", 0))
    planner_decisions_raw = domain_payload.get("planner_decisions", [])
    planner_decisions = tuple(dict(item) for item in planner_decisions_raw if isinstance(item, dict))
    tool_order_raw = domain_payload.get("tool_execution_order", [])
    tool_execution_order = tuple(str(item) for item in tool_order_raw if item)
    evidence_gathering_stop_reason = str(domain_payload.get("evidence_gathering_stop_reason", ""))

    claim_set_model = resolved_claim_set
    has_supported_diagnosis = any(claim.resolution is ClaimResolution.SUPPORTED for claim in claim_set_model.claims)
    completion_mode = str(domain_payload.get("completion_mode", COMPLETION_SUPPORTED_DIAGNOSIS))

    decision_accepted = platform_decision_accepted(task_result.state.value)
    if not decision_accepted and completion_mode == COMPLETION_SUPPORTED_DIAGNOSIS and not has_supported_diagnosis:
        terminal_record = decision_records[-1] if decision_records else {}
        challenge_codes = tuple(
            str(challenge["requirement_code"]) for challenge in terminal_record.get("challenges", ())
        ) or (COMPLETION_ALIGNMENT_REQUIREMENT_CODE,)
        raise PreReconciliationValidationError(
            decide_pre_reconciliation_transition(
                PreReconciliationTransitionState(
                    validation_valid=False,
                    validation_errors=challenge_codes,
                    revision_budget_remaining=int(terminal_record.get("revision_budget_remaining", 0)),
                    completion_mode=completion_mode,
                    has_supported_diagnosis=has_supported_diagnosis,
                )
            )
        )
    if not decision_accepted:
        raise RuntimeError(TERMINAL_STATE_NOT_ACCEPTED)

    failed_critic_verdict = None
    evidence_challenge = None
    if revision_pass:
        # The Decision System challenged the first pass (completion alignment); the revision
        # pass re-ran the final node with that challenge as critic feedback.
        challenged_codes = {
            str(challenge["requirement_code"])
            for record in decision_records
            for challenge in record.get("challenges", ())
        }
        if not challenged_codes.intersection(COMPLETION_ALIGNMENT_REQUIREMENT_CODES):
            raise RuntimeError("revision pass without a completion-alignment challenge record")
        failed_critic_verdict = legacy_verdict_from_validation_errors(
            [UNSUPPORTED_INFERENCE_ERROR],
            node_id=INVESTIGATOR_NODE_ID,
        )
        challenged_claim_id = claim_id_for_hypothesis(bindings, "H1")
        claim_set, evidence_challenge = apply_challenge_lifecycle(
            claim_set,
            failed_critic_verdict,
            claim_id=validate_evidence_claim_id(challenged_claim_id or str(INITIAL_CLAIM_ID)),
            initial_evidence_ids=(WORKLOAD_EVIDENCE_ID, THROUGHPUT_EVIDENCE_ID),
            resolving_evidence_ids=(
                TELEMETRY_EVIDENCE_ID,
                COMPARISON_EVIDENCE_ID,
                STAFFING_ATTENDANCE_EVIDENCE_ID,
            ),
            resolved=decision_accepted and has_supported_diagnosis,
            satisfied_description="Follow-up comparison, attendance, and telemetry gathered via platform tools",
        )

    diagnostic = build_terminal_acceptance_diagnostic(
        platform_decision_accepted=decision_accepted,
        has_supported_diagnosis=has_supported_diagnosis,
        completion_mode=completion_mode,
        revision_pass=revision_pass,
        evidence_gathering_stop_reason=evidence_gathering_stop_reason,
    )
    persist_terminal_acceptance_diagnostic(diagnostic)
    emit_completion_alignment_qualification_trace(
        deferred_trace,
        run_id=validate_run_id(run_id),
        completion_mode=completion_mode,
        has_supported_diagnosis=has_supported_diagnosis,
    )
    _emit_reconciliation_phase_observation(
        deferred_trace,
        validation_invalid=False,
        entered_reconciliation=True,
        phase=ReconciliationPhaseValue.ENTERED,
    )
    outcome = derive_terminal_outcome(
        decision_accepted=decision_accepted,
        has_supported_diagnosis=has_supported_diagnosis,
        completion_mode=completion_mode,
    )
    leak_blob = _leak_scan_blob(claim_set, evidence_nodes)
    investigation_conclusion = build_investigation_conclusion(
        outcome=outcome,
        investigated_problem_ids=investigated_problem_ids,
        claim_set=claim_set_model,
        summary=final_execution.summary or None,
    )

    return ScenarioExecutionResult(
        outcome=outcome,
        terminal_summary=final_execution.summary or "",
        claim_set=claim_set,
        evidence_nodes=evidence_nodes,
        initial_evidence_nodes=initial_evidence_nodes,
        tool_trace_count=tool_invocations,
        tool_invocations=tool_invocations,
        evaluator_loop_iterations=0,
        critic_challenged=failed_critic_verdict is not None,
        revision_used_tools=_revision_gathered_follow_up_evidence(domain_payload),
        revision_pass=revision_pass,
        critic_verdict_passed=decision_accepted,
        leak_scan_blob=leak_blob,
        failed_critic_verdict=failed_critic_verdict,
        evidence_challenge=evidence_challenge,
        claim_hypothesis_bindings=tuple(binding.model_dump(mode="json") for binding in bindings),
        challenged_claim_id=claim_id_for_hypothesis(bindings, "H1"),
        planner_decisions=planner_decisions,
        tool_execution_order=tool_execution_order,
        evidence_gathering_stop_reason=evidence_gathering_stop_reason,
        investigation_conclusion=investigation_conclusion,
        investigated_problem_ids=investigated_problem_ids,
        execution_tenant_id=execution_tenant_id,
        execution_provenance=scenario_execution_provenance(run_id, execution_tenant_id),
        decision_pass_records=tuple(decision_records),
    )


async def execute_with_completion_gate_blocked(bundle: ScenarioRuntimeBundle) -> ScenarioExecutionResult:
    """Execution path where Decision System revision budget is zero (platform-owned lifecycle)."""
    return await execute_resolved_skeleton(
        bundle,
        semantic_verification_enabled=True,
        max_decision_revisions=0,
    )
