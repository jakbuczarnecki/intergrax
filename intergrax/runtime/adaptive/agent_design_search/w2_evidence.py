# © Artur Czarnecki. All rights reserved.

"""Sealed candidate evidence of one W2 search (AHS-W2-06).

The same ``AgentCandidateEvidenceBundle`` format and archive functions as W1. Every value comes from
the run; a candidate whose evidence is incomplete gets no bundle.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime

from intergrax.contracts.canonical_payload_hash import canonical_json_bytes
from intergrax.runtime.adaptive.agent_design_search.archive import (
    AgentDesignArchive,
    validate_evidence_bundle_against_archive,
)
from intergrax.runtime.adaptive.agent_design_search.candidate_evaluator import (
    ComparativeEvaluation,
    ComparativeSelection,
)
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AdasExecutionReference,
    AdasJsonValue,
    AdasW1BaselineRetentionProvenance,
    AgentCandidateEvidenceBundle,
    AgentCandidateRecord,
    SearchSelectionOutcome,
    W2AgentDesignObjective,
    compute_evidence_bundle_digest,
    evidence_bundle_id_for_candidate,
    infer_w1_terminal_evidence_outcome,
)
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import ArmEvidence
from intergrax.runtime.adaptive.agent_design_search.resource_economics import AdasTaskTrial
from intergrax.runtime.adaptive.agent_design_search.static_gate import StaticGateDecision
from intergrax.runtime.adaptive.agent_design_search.w2_store import W2ResourceAccounting


@dataclass(frozen=True, slots=True)
class W2EvaluatedCandidate:
    """One evaluated candidate: its archived EVALUATED snapshot and the evidence it was judged on."""

    record: AgentCandidateRecord
    gate: StaticGateDecision
    evaluation: ComparativeEvaluation
    selection: ComparativeSelection
    arm: ArmEvidence
    trials: tuple[AdasTaskTrial, ...]
    composite: bool = False


def bundle_outcome(
    item: W2EvaluatedCandidate, search_outcome: SearchSelectionOutcome, selected_id: str | None
) -> SearchSelectionOutcome:
    """What the search concluded about this candidate."""
    if search_outcome is SearchSelectionOutcome.SELECT_CANDIDATE and item.record.candidate_id == selected_id:
        return SearchSelectionOutcome.SELECT_CANDIDATE
    if item.selection.outcome is SearchSelectionOutcome.RETAIN_BASELINE:
        return SearchSelectionOutcome.RETAIN_BASELINE
    return SearchSelectionOutcome.ABSTAIN


def seal_w2_bundle(
    *,
    archive: AgentDesignArchive,
    objective: W2AgentDesignObjective,
    item: W2EvaluatedCandidate,
    outcome: SearchSelectionOutcome,
    accounting: W2ResourceAccounting,
    selection_policy: dict[str, AdasJsonValue] | None,
    now: datetime,
) -> str | None:
    """Seal and archive the bundle; ``None`` when the run does not hold complete evidence for it."""
    record = item.record
    evaluation = item.evaluation
    candidate = evaluation.candidate_result
    baseline_execution_id = evaluation.baseline_result.execution_ref
    if baseline_execution_id is None or candidate.execution_ref is None:
        return None
    cost_report: dict[str, AdasJsonValue] | None = None
    retention: AdasW1BaselineRetentionProvenance | None = None
    if outcome is SearchSelectionOutcome.SELECT_CANDIDATE:
        if accounting.tokens_consumed is None or accounting.monetary_consumed is None:
            return None
        cost_report = {
            "accounting_evidence_ref": f"acct_{record.search_run_id}",
            "completeness": "complete",
            "tokens_consumed": accounting.tokens_consumed,
            "monetary_consumed": accounting.monetary_consumed,
            "root_executions_consumed": accounting.root_executions_consumed,
            "candidate_id": record.candidate_id,
            "objective_id": objective.objective_id,
            "search_run_id": record.search_run_id,
            "tenant_id": record.tenant_id,
            "workspace_id": record.workspace_id,
            "baseline_execution_ref": {"execution_id": baseline_execution_id},
            "candidate_execution_ref": {"execution_id": candidate.execution_ref},
            "aggregate_limits": objective.aggregate_limits.model_dump(mode="json"),
            "accepted_scope_ref": objective.envelope.accepted_scope_ref,
        }
    elif outcome is SearchSelectionOutcome.RETAIN_BASELINE:
        retention = AdasW1BaselineRetentionProvenance(
            baseline_version_id=objective.baseline.baseline_version_id,
            baseline_configuration_digest=objective.baseline.baseline_configuration_digest,
            candidate_id=record.candidate_id,
            objective_id=objective.objective_id,
            search_run_id=record.search_run_id,
            tenant_id=record.tenant_id,
            workspace_id=record.workspace_id,
            baseline_execution_ref=AdasExecutionReference(execution_id=baseline_execution_id),
            evaluation_ref=evaluation.baseline_run.result_digest,
        )
    bundle = AgentCandidateEvidenceBundle(
        bundle_id=evidence_bundle_id_for_candidate(record.candidate_id),
        candidate_id=record.candidate_id,
        objective_id=objective.objective_id,
        search_run_id=record.search_run_id,
        tenant_id=record.tenant_id,
        workspace_id=record.workspace_id,
        created_by=objective.created_by,
        created_at=now,
        assembled_at=now,
        candidate_record=record,
        baseline_configuration_digest=objective.baseline.baseline_configuration_digest,
        candidate_configuration_digest=record.candidate_configuration_digest,
        selection_outcome=outcome,
        baseline_evaluation_result=evaluation.baseline_result,
        evaluation_result=candidate,
        cost_report=cost_report,
        w1_baseline_retention_provenance=retention,
        terminal_evidence_outcome=infer_w1_terminal_evidence_outcome(record, has_evaluation=True, gate_passed=True),
        sealed=True,
        selection_policy=selection_policy,
        static_gate_result=dict(item.gate.as_record_payload()),
        objective_digest=hashlib.sha256(canonical_json_bytes(objective.model_dump(mode="json"))).hexdigest(),
        dataset_content_digest=objective.dataset_content_digest,
        eval_dataset=evaluation.dataset,
        baseline_eval_run=evaluation.baseline_run,
        candidate_eval_run=evaluation.candidate_run,
        objective=objective,
        baseline_scenario_outputs=evaluation.baseline_outputs,
        candidate_scenario_outputs=evaluation.candidate_outputs,
        eval_thresholds=evaluation.sealed_thresholds,
    )
    bundle = bundle.model_copy(update={"bundle_digest": compute_evidence_bundle_digest(bundle)})
    validate_evidence_bundle_against_archive(bundle, record)
    archive.append_sealed_evidence_bundle(bundle, tenant_id=record.tenant_id, workspace_id=record.workspace_id)
    return bundle.bundle_id
