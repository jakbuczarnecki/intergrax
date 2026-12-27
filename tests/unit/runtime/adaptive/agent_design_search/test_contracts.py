# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta, timezone
from types import ModuleType
from typing import Any

import pytest
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.eval.eval_comparison import compare_eval_runs
from intergrax.runtime.adaptive.agent_design_search import contracts as adas_contracts
from intergrax.runtime.adaptive.agent_design_search.candidate_evaluator import (
    AdasArmOutput,
    ComparativeEvaluation,
)
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    ADAS_CONTRACT_SCHEMA_VERSION,
    AdasEvalComparisonReference,
    AdasEvalRunReference,
    AdasExecutionReference,
    AdasJsonValue,
    AdasOperationalEnvelope,
    AdasW1LabStopEvidence,
    AgentCandidateDraft,
    AgentCandidateEvaluationResult,
    AgentCandidateEvidenceBundle,
    AgentCandidateRecord,
    AgentCandidateStatus,
    AgentDesignObjective,
    AgentDesignSearchRun,
    AggregateResourceLimits,
    BaselineConfigurationRef,
    ConfigurationDelta,
    ResourceAccountingEvidence,
    SearchSelectionOutcome,
    W1TerminalEvidenceOutcome,
    _FrozenAdasJsonObject,
    adas_eval_comparison_id,
    canonical_record_json,
    compute_evidence_bundle_digest,
    verify_evidence_bundle_digest,
)
from intergrax.runtime.adaptive.agent_design_search.static_gate import merge_strategy_configuration_digest
from intergrax.runtime.adaptive.contracts import ProfileArtifactType
from intergrax.utils.attribute_access import optional
from pydantic import ValidationError
from tests.unit.runtime.adaptive.agent_design_search.lab_eval import LAB_DATASET, LAB_DATASET_DIGEST, lab_evaluator

_DIGEST = "a" * 64
_NOW = datetime.now(UTC)


def sample_envelope(**overrides: Any) -> AdasOperationalEnvelope:
    payload = {
        "created_at": _NOW,
        "created_by": "operator",
        "tenant_id": "tenant-a",
        "workspace_id": "ws-a",
        "accepted_scope_ref": "scope/lab",
        "retention_policy": "lab-default",
        "correlation_id": "corr-1",
        "trace_id": "trace-1",
        "policy_context_id": "policy-1",
        **overrides,
    }
    return AdasOperationalEnvelope.model_validate(payload)


def sample_baseline() -> BaselineConfigurationRef:
    return BaselineConfigurationRef(
        baseline_version_id="baseline-v1",
        baseline_configuration_digest=_DIGEST,
        artifact_type=ProfileArtifactType.ORCHESTRATION,
    )


def sample_limits() -> AggregateResourceLimits:
    return AggregateResourceLimits(
        aggregate_token_allowance=1000.0,
        aggregate_monetary_allowance=5.0,
        deadline_at=_NOW + timedelta(hours=1),
    )


def sample_objective() -> AgentDesignObjective:
    return AgentDesignObjective(
        objective_id="obj-1",
        tenant_id="tenant-a",
        workspace_id="ws-a",
        task_class="merge-lab",
        target_capability="orchestration.profile",
        envelope=sample_envelope(),
        baseline=sample_baseline(),
        goal_summary="Improve merge strategy",
        success_metric="utility",
        dataset_id="ds-1",
        dataset_content_digest=_DIGEST,
        acceptance_criteria_ref="crit-1",
        aggregate_limits=sample_limits(),
        created_by="operator",
        created_at=_NOW,
    )


def sample_delta() -> ConfigurationDelta:
    return ConfigurationDelta(prior_value=MergeStrategy.CONCAT, replacement_value=MergeStrategy.LAST_WINS)


def sample_w1_cost_report(**overrides: Any) -> dict[str, AdasJsonValue]:
    base: dict[str, AdasJsonValue] = {
        "accounting_evidence_ref": "acct-ref-1",
        "completeness": "complete",
        "tokens_consumed": 100.0,
        "monetary_consumed": 0.0,
        "root_executions_consumed": 2,
        "candidate_id": "cand-1",
        "objective_id": "obj-1",
        "search_run_id": "run-1",
        "tenant_id": "tenant-a",
        "workspace_id": "ws-a",
        "baseline_execution_ref": {"execution_id": "base-exec-1"},
        "candidate_execution_ref": {"execution_id": "exec-1"},
        "aggregate_limits": sample_limits().model_dump(mode="json"),
        "accepted_scope_ref": "scope/lab",
    }
    base.update(overrides)
    return base


def sample_w1_baseline_retention_provenance(**overrides: Any) -> dict[str, object]:
    base = {
        "baseline_version_id": "baseline-v1",
        "baseline_configuration_digest": _DIGEST,
        "candidate_id": "cand-1",
        "objective_id": "obj-1",
        "search_run_id": "run-1",
        "tenant_id": "tenant-a",
        "workspace_id": "ws-a",
        "baseline_execution_ref": {"execution_id": "base-exec-1"},
        "evaluation_ref": "base-eval-1",
    }
    base.update(overrides)
    return base


def sample_w1_lab_stop_pre_execution(record: AgentCandidateRecord) -> dict[str, AdasJsonValue]:
    return {
        "kind": "pre_execution_rejection",
        "candidate_id": record.candidate_id,
        "search_run_id": record.search_run_id,
        "tenant_id": record.tenant_id,
        "workspace_id": record.workspace_id,
        "detail": "budget admission refused",
    }


def sample_w1_execution_stop_gate(
    record: AgentCandidateRecord,
    *,
    kind: str = "execution_failure",
) -> dict[str, Any]:
    return {
        "passed": True,
        "w1_lab_stop_evidence": {
            "kind": kind,
            "candidate_id": record.candidate_id,
            "search_run_id": record.search_run_id,
            "tenant_id": record.tenant_id,
            "workspace_id": record.workspace_id,
            "execution_ref": {"execution_id": "exec-fail-1"},
            "structured_stop_reason": {"reason_code": "execution_failed", "detail": "worker stopped"},
        },
    }


def sample_arm_evaluation(
    *,
    baseline_response: str = "ADAS_MARKER_B",
    candidate_response: str = "ADAS_MARKER_A ADAS_MARKER_B",
    baseline_tokens: float | None = None,
) -> ComparativeEvaluation:
    """Real canonical runs for the execution ids and configuration digests of the sample record."""
    return lab_evaluator().evaluate(
        tenant_id="tenant-a",
        candidate_id="cand-1",
        baseline=AdasArmOutput(
            execution_id="base-exec-1",
            final_response=baseline_response,
            configuration_digest=_DIGEST,
            tokens_consumed=baseline_tokens,
        ),
        candidate=AdasArmOutput(
            execution_id="exec-1",
            final_response=candidate_response,
            configuration_digest="b" * 64,
            tokens_consumed=100.0,
        ),
    )


def _binding(evaluation: ComparativeEvaluation) -> dict[str, Any]:
    return {
        "objective_digest": "c" * 64,
        "dataset_content_digest": LAB_DATASET_DIGEST,
        "eval_dataset": LAB_DATASET,
        "baseline_eval_run": evaluation.baseline_run,
    }


def sample_selection_binding(evaluation: ComparativeEvaluation | None = None) -> dict[str, Any]:
    evaluation = evaluation or sample_arm_evaluation()
    return {
        **_binding(evaluation),
        "baseline_evaluation_result": evaluation.baseline_result,
        "candidate_eval_run": evaluation.candidate_run,
    }


def sample_baseline_retention(*, baseline_response: str = "ADAS_MARKER_A ADAS_MARKER_B") -> dict[str, Any]:
    """Retention without an evaluated candidate: the real baseline run compared with itself."""
    evaluation = sample_arm_evaluation(baseline_response=baseline_response, baseline_tokens=1.0)
    run = evaluation.baseline_run
    result = AgentCandidateEvaluationResult.model_validate(
        {
            **evaluation.baseline_result.model_dump(mode="json"),
            "eval_comparison_ref": {"comparison_id": adas_eval_comparison_id(compare_eval_runs(run, run))},
        }
    )
    return {
        **_binding(evaluation),
        "baseline_evaluation_result": result,
        "w1_baseline_retention_provenance": sample_w1_baseline_retention_provenance(
            evaluation_ref=str(result.evaluation_ref),
        ),
    }


def sample_result_mapping(result: AgentCandidateEvaluationResult) -> dict[str, Any]:
    return result.model_dump(mode="json", exclude={"candidate_id"})


def sample_evaluation_mapping(
    *,
    passed: bool = False,
) -> dict[str, Any]:
    if not passed:
        return {
            "passed": False,
            "execution_ref": "exec-1",
            "evaluation_ref": "eval-1",
            "failure_reasons": ["policy"],
        }
    return sample_result_mapping(sample_arm_evaluation().candidate_result)


def sample_record(
    *,
    sequence: int = 0,
    status: AgentCandidateStatus = AgentCandidateStatus.DRAFT,
    candidate_id: str = "cand-1",
    snapshot_id: str | None = None,
    static_gate_result: dict[str, AdasJsonValue] | None = None,
    evaluation_result: dict[str, AdasJsonValue] | None = None,
    rejection_reason: str | None = None,
    archived_at: datetime | None = None,
    w1_lab_stop_evidence: AdasW1LabStopEvidence | None = None,
) -> AgentCandidateRecord:
    return AgentCandidateRecord(
        snapshot_id=snapshot_id or f"snap-{candidate_id}-{sequence}",
        sequence=sequence,
        candidate_id=candidate_id,
        objective_id="obj-1",
        search_run_id="run-1",
        tenant_id="tenant-a",
        workspace_id="ws-a",
        lineage_id="line-1",
        status=status,
        envelope=sample_envelope(),
        baseline=sample_baseline(),
        candidate_configuration_digest="b" * 64,
        configuration_delta=sample_delta(),
        created_by="operator",
        created_at=_NOW,
        static_gate_result=static_gate_result,
        evaluation_result=evaluation_result,
        rejection_reason=rejection_reason,
        archived_at=archived_at,
        w1_lab_stop_evidence=w1_lab_stop_evidence,
    )


def test_candidate_status_canonical_values() -> None:
    for member in AgentCandidateStatus:
        assert isinstance(member.value, str)
        assert member.value == member.value.lower()


def test_schema_version_and_objective_canonical_fields() -> None:
    objective = sample_objective()
    assert ADAS_CONTRACT_SCHEMA_VERSION == "1.0"
    assert objective.max_candidates == objective.aggregate_limits.max_candidates == 1
    assert objective.max_iterations == objective.aggregate_limits.max_search_iterations == 1
    assert objective.max_generation_cost is None
    assert objective.baseline_agent_id is None


def test_invalid_scope_and_aggregate_limit_contradiction() -> None:
    envelope = sample_envelope(tenant_id="tenant-b")
    with pytest.raises(ValidationError):
        AgentDesignObjective(
            objective_id="obj-1",
            tenant_id="tenant-a",
            workspace_id="ws-a",
            task_class="merge-lab",
            target_capability="cap",
            envelope=envelope,
            baseline=sample_baseline(),
            goal_summary="g",
            success_metric="m",
            dataset_id="ds",
            dataset_content_digest=_DIGEST,
            acceptance_criteria_ref="c",
            aggregate_limits=sample_limits(),
            created_by="op",
            created_at=_NOW,
        )
    with pytest.raises(ValidationError):
        AgentDesignObjective(
            objective_id="obj-1",
            tenant_id="tenant-a",
            workspace_id="ws-a",
            task_class="merge-lab",
            target_capability="cap",
            envelope=sample_envelope(),
            baseline=sample_baseline(),
            goal_summary="g",
            success_metric="m",
            dataset_id="ds",
            dataset_content_digest=_DIGEST,
            acceptance_criteria_ref="c",
            aggregate_limits=sample_limits(),
            max_iterations=5,
            created_by="op",
            created_at=_NOW,
        )


def test_invalid_digest_and_no_op_delta() -> None:
    with pytest.raises(ValidationError):
        ConfigurationDelta(prior_value=MergeStrategy.CONCAT, replacement_value=MergeStrategy.CONCAT)
    with pytest.raises(ValidationError):
        BaselineConfigurationRef(
            baseline_version_id="v",
            baseline_configuration_digest="BAD",
            artifact_type=ProfileArtifactType.ORCHESTRATION,
        )
    with pytest.raises(ValidationError):
        BaselineConfigurationRef(
            baseline_version_id="v",
            baseline_configuration_digest="A" * 64,
            artifact_type=ProfileArtifactType.ORCHESTRATION,
        )


def test_deep_immutability_and_input_alias_isolation() -> None:
    alias: dict[str, AdasJsonValue] = {"items": [{"k": "v"}], "mapping": {"x": 1}}
    payload = sample_record().model_dump(mode="python")
    payload["agent_contract_snapshot"] = alias
    record = AgentCandidateRecord.model_validate(payload)
    assert isinstance(record.agent_contract_snapshot, _FrozenAdasJsonObject)
    with pytest.raises(TypeError):
        record.agent_contract_snapshot["items"][0]["k"] = "mutated"  # type: ignore[index]
    alias_items = alias["items"]
    assert isinstance(alias_items, list)
    alias_mapping = alias_items[0]
    assert isinstance(alias_mapping, dict)
    alias_mapping["k"] = "external"
    assert canonical_record_json(record)["agent_contract_snapshot"]["items"][0]["k"] == "v"
    serialized = record.model_dump_json()
    import json as _json

    detached = _json.loads(serialized)
    detached["agent_contract_snapshot"]["mapping"]["x"] = 99
    assert canonical_record_json(record)["agent_contract_snapshot"]["mapping"]["x"] == 1


def test_evaluation_unknown_metrics_and_passed_requires_evidence() -> None:
    with pytest.raises(ValidationError):
        AgentCandidateEvaluationResult(candidate_id="cand-1", passed=True)
    with pytest.raises(ValidationError):
        AgentCandidateEvaluationResult(
            candidate_id="cand-1",
            passed=True,
            quality_score=0.9,
            cost_normalized=0.1,
            latency_ms=10,
            total_tokens=100,
            utility_score=0.8,
            golden_pass_rate=1.5,
            negative_pass_rate=1.0,
            adversarial_pass_rate=1.0,
            execution_ref="exec-1",
            evaluation_ref="eval-1",
            evidence_complete=True,
        )
    result = AgentCandidateEvaluationResult(
        candidate_id="cand-1",
        passed=True,
        quality_score=0.9,
        cost_normalized=0.1,
        latency_ms=10,
        total_tokens=100,
        utility_score=0.8,
        golden_pass_rate=1.0,
        negative_pass_rate=1.0,
        adversarial_pass_rate=1.0,
        execution_ref="exec-1",
        evaluation_ref="eval-1",
        baseline_execution_ref=AdasExecutionReference(execution_id="exec-base"),
        eval_run_ref=AdasEvalRunReference(eval_run_id="eval-run-1"),
        eval_comparison_ref=AdasEvalComparisonReference(comparison_id="cmp-1"),
        evidence_complete=True,
    )
    assert result.tool_calls is None


def test_evidence_digest_and_rejected_after_evaluation_preservation() -> None:
    record = sample_record(
        status=AgentCandidateStatus.REJECTED,
        rejection_reason="policy",
        static_gate_result={"passed": False, "reason": "rejected"},
    )
    bundle = AgentCandidateEvidenceBundle(
        bundle_id="bundle-1",
        candidate_id=record.candidate_id,
        objective_id=record.objective_id,
        tenant_id=record.tenant_id,
        workspace_id=record.workspace_id,
        created_at=_NOW,
        created_by="operator",
        baseline_configuration_digest=_DIGEST,
        candidate_configuration_digest="b" * 64,
        candidate_record=record,
        static_gate_result={"passed": False, "reason": "rejected"},
        terminal_evidence_outcome=W1TerminalEvidenceOutcome.STATIC_PRE_EXECUTION_REJECTION,
        assembled_at=_NOW,
        sealed=True,
    )
    digest = compute_evidence_bundle_digest(bundle)
    sealed = bundle.model_copy(update={"bundle_digest": digest})
    verify_evidence_bundle_digest(sealed)
    post_eval = AgentCandidateEvaluationResult(
        candidate_id=record.candidate_id,
        passed=False,
        failure_reasons=("cost",),
        execution_ref="exec-2",
        evaluation_ref="eval-2",
    )
    preserved = sealed.model_copy(update={"evaluation_result": post_eval})
    assert preserved.evaluation_result is not None
    with pytest.raises(ValueError):
        verify_evidence_bundle_digest(sealed.model_copy(update={"bundle_digest": "c" * 64}))


def test_draft_w1_absent_scaffold_fields() -> None:
    draft = AgentCandidateDraft(
        candidate_id="cand-1",
        objective_id="obj-1",
        search_run_id="run-1",
        tenant_id="tenant-a",
        workspace_id="ws-a",
        lineage_id="line-1",
        generated_by="lab",
        generation_strategy="rule",
        design_rationale="test",
        baseline=sample_baseline(),
        candidate_configuration_digest="b" * 64,
        configuration_delta=sample_delta(),
        created_at=_NOW,
    )
    assert draft.scaffold_pattern is None
    assert draft.scaffold_output_ref is None
    with pytest.raises(ValidationError):
        AgentCandidateDraft(
            candidate_id="cand-1",
            objective_id="obj-1",
            search_run_id="run-1",
            tenant_id="tenant-a",
            workspace_id="ws-a",
            lineage_id="line-1",
            generated_by="lab",
            generation_strategy="rule",
            design_rationale="test",
            baseline=sample_baseline(),
            candidate_configuration_digest="b" * 64,
            configuration_delta=sample_delta(),
            created_at=_NOW,
            contract_draft={"tool": "deny"},
        )


def test_search_run_terminal_rules_and_unknown_costs() -> None:
    with pytest.raises(ValidationError):
        AgentDesignSearchRun(
            search_run_id="run-1",
            objective_id="obj-1",
            tenant_id="tenant-a",
            workspace_id="ws-a",
            task_class="t",
            envelope=sample_envelope(),
            strategy_name="rule",
            status="completed",
            baseline=sample_baseline(),
            resource_accounting=ResourceAccountingEvidence(),
            started_at=_NOW,
        )
    run = AgentDesignSearchRun(
        search_run_id="run-1",
        objective_id="obj-1",
        tenant_id="tenant-a",
        workspace_id="ws-a",
        task_class="t",
        envelope=sample_envelope(),
        strategy_name="rule",
        status="running",
        baseline=sample_baseline(),
        resource_accounting=ResourceAccountingEvidence(),
        started_at=_NOW,
    )
    assert run.promoted_candidate_id is None
    assert run.total_generation_cost is None


def test_q01_selection_outcome_separate_from_candidate_status() -> None:
    assert SearchSelectionOutcome.SELECT_CANDIDATE.value == "select_candidate"
    assert AgentCandidateStatus.PROMOTED.value == "promoted"


def test_q02_rejects_invalid_admitted_field() -> None:
    with pytest.raises(ValidationError):
        ConfigurationDelta(
            admitted_field="tools",
            prior_value=MergeStrategy.CONCAT,
            replacement_value=MergeStrategy.LAST_WINS,
        )


def test_q02_requires_human_approval() -> None:
    with pytest.raises(ValidationError):
        AgentDesignObjective(
            **{**sample_objective().model_dump(), "require_human_approval": False},
        )


def test_q02_min_utility_delta_default() -> None:
    assert sample_objective().min_utility_delta == 0.05


def test_q03_rejects_negative_generation_cost() -> None:
    with pytest.raises(ValidationError):
        AgentCandidateRecord(**{**sample_record().model_dump(), "generation_cost": -0.1})


def test_q03_rejects_whitespace_padded_digest() -> None:
    with pytest.raises(ValidationError):
        BaselineConfigurationRef(
            baseline_version_id="v",
            baseline_configuration_digest=f" {_DIGEST} ",
            artifact_type=ProfileArtifactType.ORCHESTRATION,
        )


def test_q04_search_run_terminal_requires_structured_stop_reason() -> None:
    with pytest.raises(ValidationError):
        AgentDesignSearchRun(
            search_run_id="run-1",
            objective_id="obj-1",
            tenant_id="tenant-a",
            workspace_id="ws-a",
            task_class="t",
            envelope=sample_envelope(),
            strategy_name="rule",
            status="completed",
            baseline=sample_baseline(),
            resource_accounting=ResourceAccountingEvidence(),
            started_at=_NOW,
            completed_at=_NOW + timedelta(seconds=1),
            stop_reason="done",
            selection_outcome=SearchSelectionOutcome.RETAIN_BASELINE,
        )


def test_q10_rejects_contradictory_bundle_configuration_digest() -> None:
    record = sample_record()
    with pytest.raises(ValidationError):
        AgentCandidateEvidenceBundle(
            bundle_id="bundle-1",
            candidate_id=record.candidate_id,
            objective_id=record.objective_id,
            tenant_id=record.tenant_id,
            workspace_id=record.workspace_id,
            created_at=_NOW,
            created_by="operator",
            baseline_configuration_digest=_DIGEST,
            candidate_configuration_digest="c" * 64,
            candidate_record=record,
            static_gate_result={"passed": True},
            assembled_at=_NOW,
        )


def test_q10_rejects_foreign_evaluation_candidate_id() -> None:
    record = sample_record()
    foreign_eval = AgentCandidateEvaluationResult(
        candidate_id="other-cand",
        passed=False,
        failure_reasons=("mismatch",),
    )
    with pytest.raises(ValidationError):
        AgentCandidateEvidenceBundle(
            bundle_id="bundle-1",
            candidate_id=record.candidate_id,
            objective_id=record.objective_id,
            tenant_id=record.tenant_id,
            workspace_id=record.workspace_id,
            created_at=_NOW,
            created_by="operator",
            baseline_configuration_digest=_DIGEST,
            candidate_configuration_digest=record.candidate_configuration_digest,
            candidate_record=record,
            evaluation_result=foreign_eval,
            static_gate_result={"passed": True},
            assembled_at=_NOW,
        )


def test_q12_evidence_digest_key_order_invariant() -> None:
    record = sample_record(
        status=AgentCandidateStatus.STATIC_GATE_FAILED,
        rejection_reason="x",
        static_gate_result={"passed": False, "reason": "x"},
    )
    gate_a: dict[str, AdasJsonValue] = {}
    gate_a["passed"] = False
    gate_a["reason"] = "x"
    gate_b: dict[str, AdasJsonValue] = {}
    gate_b["reason"] = "x"
    gate_b["passed"] = False
    common = {
        "bundle_id": "bundle-1",
        "candidate_id": record.candidate_id,
        "objective_id": record.objective_id,
        "tenant_id": record.tenant_id,
        "workspace_id": record.workspace_id,
        "created_at": _NOW,
        "created_by": "operator",
        "baseline_configuration_digest": _DIGEST,
        "candidate_configuration_digest": record.candidate_configuration_digest,
        "candidate_record": record,
        "terminal_evidence_outcome": W1TerminalEvidenceOutcome.STATIC_PRE_EXECUTION_REJECTION,
        "assembled_at": _NOW,
        "sealed": True,
    }
    bundle_a = AgentCandidateEvidenceBundle(**common, static_gate_result=gate_a)
    bundle_b = AgentCandidateEvidenceBundle(**common, static_gate_result=gate_b)
    assert compute_evidence_bundle_digest(bundle_a) == compute_evidence_bundle_digest(bundle_b)
    instant = datetime(2025, 6, 1, 12, 0, 0, tzinfo=UTC)
    offset_equiv = instant.astimezone(UTC)
    bundle_t1 = AgentCandidateEvidenceBundle(
        **{**common, "static_gate_result": gate_a, "created_at": instant, "assembled_at": instant}
    )
    bundle_t2 = AgentCandidateEvidenceBundle(
        **{**common, "static_gate_result": gate_b, "created_at": offset_equiv, "assembled_at": offset_equiv}
    )
    assert compute_evidence_bundle_digest(bundle_t1) == compute_evidence_bundle_digest(bundle_t2)


def test_c02_duplicate_allowed_merge_alternatives_rejected() -> None:
    with pytest.raises(ValidationError, match="duplicate merge strategy"):
        AgentDesignObjective(
            **{
                **sample_objective().model_dump(),
                "allowed_merge_strategies": (
                    MergeStrategy.LAST_WINS,
                    MergeStrategy.CONCAT,
                    MergeStrategy.CONCAT,
                ),
            },
        )


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("max_generation_cost", -1.0),
        ("max_generation_cost", float("inf")),
        ("max_eval_cost", -0.01),
        ("max_eval_cost", float("nan")),
    ],
)
def test_c02_invalid_optional_objective_budgets(field_name: str, bad_value: float) -> None:
    with pytest.raises(ValidationError):
        AgentDesignObjective(**{**sample_objective().model_dump(), field_name: bad_value})


def test_c02_mutable_json_wrapper_backing_blocked() -> None:
    payload = sample_record().model_dump(mode="python")
    payload["agent_contract_snapshot"] = {"marker": {"k": "v"}}
    record = AgentCandidateRecord.model_validate(payload)
    wrapper = record.agent_contract_snapshot
    assert isinstance(wrapper, _FrozenAdasJsonObject)
    with pytest.raises(TypeError):
        wrapper["marker"] = {"k": "z"}  # type: ignore[index]
    with pytest.raises(TypeError):
        wrapper.marker = {}


def test_c02_invalid_bundle_digest_rejected_at_construction() -> None:
    record = sample_record(
        status=AgentCandidateStatus.STATIC_GATE_FAILED,
        rejection_reason="x",
        static_gate_result={"passed": False, "reason": "x"},
    )
    bundle = AgentCandidateEvidenceBundle(
        bundle_id="bundle-x",
        candidate_id=record.candidate_id,
        objective_id=record.objective_id,
        tenant_id=record.tenant_id,
        workspace_id=record.workspace_id,
        created_at=_NOW,
        created_by="operator",
        baseline_configuration_digest=_DIGEST,
        candidate_configuration_digest=record.candidate_configuration_digest,
        candidate_record=record,
        static_gate_result={"passed": False, "reason": "x"},
        terminal_evidence_outcome=W1TerminalEvidenceOutcome.STATIC_PRE_EXECUTION_REJECTION,
        assembled_at=_NOW,
        sealed=True,
    )
    with pytest.raises(ValidationError, match="bundle_digest mismatch"):
        AgentCandidateEvidenceBundle(**{**bundle.model_dump(), "bundle_digest": "c" * 64})


def test_c02_search_run_mismatch_in_sealed_bundle() -> None:
    record = sample_record(
        status=AgentCandidateStatus.STATIC_GATE_FAILED,
        rejection_reason="x",
        static_gate_result={"passed": False, "reason": "x"},
    )
    with pytest.raises(ValidationError, match="search_run_id"):
        AgentCandidateEvidenceBundle(
            bundle_id="bundle-sr",
            candidate_id=record.candidate_id,
            objective_id=record.objective_id,
            tenant_id=record.tenant_id,
            workspace_id=record.workspace_id,
            search_run_id="other-run",
            created_at=_NOW,
            created_by="operator",
            baseline_configuration_digest=_DIGEST,
            candidate_configuration_digest=record.candidate_configuration_digest,
            candidate_record=record,
            static_gate_result={"passed": False, "reason": "x"},
            terminal_evidence_outcome=W1TerminalEvidenceOutcome.STATIC_PRE_EXECUTION_REJECTION,
            assembled_at=_NOW,
            sealed=True,
        )


def test_c02_incomplete_terminal_static_gate_shape() -> None:
    record = sample_record(status=AgentCandidateStatus.STATIC_GATE_FAILED, rejection_reason="x")
    with pytest.raises(ValidationError, match="passed"):
        AgentCandidateEvidenceBundle(
            bundle_id="bundle-shape",
            candidate_id=record.candidate_id,
            objective_id=record.objective_id,
            tenant_id=record.tenant_id,
            workspace_id=record.workspace_id,
            created_at=_NOW,
            created_by="operator",
            baseline_configuration_digest=_DIGEST,
            candidate_configuration_digest=record.candidate_configuration_digest,
            candidate_record=record,
            static_gate_result={"detail": "missing passed"},
            assembled_at=_NOW,
            sealed=True,
        )


def test_q03_rejects_negative_min_utility_delta() -> None:
    with pytest.raises(ValidationError):
        AgentDesignObjective(**{**sample_objective().model_dump(), "min_utility_delta": -0.01})


def test_q03_accepts_valid_signed_utility_delta_on_record() -> None:
    record = sample_record().model_copy(update={"utility_delta": -0.02})
    assert record.utility_delta == -0.02


def test_q01_all_candidate_status_values() -> None:
    expected = {
        "DRAFT": "draft",
        "SCAFFOLDED": "scaffolded",
        "STATIC_GATE_FAILED": "static_gate_failed",
        "STATIC_GATE_PASSED": "static_gate_passed",
        "EVALUATED": "evaluated",
        "REJECTED": "rejected",
        "SHADOW": "shadow",
        "CANARY": "canary",
        "PROMOTED": "promoted",
        "RETIRED": "retired",
        "ARCHIVED": "archived",
    }
    assert len(AgentCandidateStatus) == 11
    for name, value in expected.items():
        assert AgentCandidateStatus[name].value == value


def test_q01_selection_outcome_values() -> None:
    expected = {
        "SELECT_CANDIDATE": "select_candidate",
        "RETAIN_BASELINE": "retain_baseline",
        "ABSTAIN": "abstain",
    }
    assert len(SearchSelectionOutcome) == 3
    for name, value in expected.items():
        assert SearchSelectionOutcome[name].value == value


def test_c06_eight_adas_contract_field_inventories() -> None:
    from intergrax.runtime.adaptive.agent_design_search.contracts import (
        AdasOperationalEnvelope,
        AdasW1SelectionAccountingEvidence,
        AggregateResourceLimits,
        BaselineConfigurationRef,
        ConfigurationDelta,
    )

    expected_fields: dict[type, set[str]] = {
        AdasOperationalEnvelope: {
            "schema_version",
            "created_at",
            "updated_at",
            "created_by",
            "tenant_id",
            "workspace_id",
            "accepted_scope_ref",
            "lab_only_posture",
            "approved_by",
            "approval_id",
            "policy_context_id",
            "correlation_id",
            "trace_id",
            "idempotency_key",
            "artifact_hash",
            "source_hash",
            "evaluation_bundle_id",
            "risk_class",
            "retention_policy",
        },
        AggregateResourceLimits: {
            "max_candidates",
            "max_search_iterations",
            "max_root_executions",
            "aggregate_token_allowance",
            "aggregate_monetary_allowance",
            "deadline_at",
        },
        BaselineConfigurationRef: {
            "baseline_version_id",
            "baseline_configuration_digest",
            "artifact_type",
        },
        ConfigurationDelta: {
            "admitted_field",
            "prior_value",
            "replacement_value",
        },
        ResourceAccountingEvidence: {
            "tokens_consumed",
            "monetary_consumed",
            "root_executions_consumed",
        },
        AgentDesignObjective: {
            "objective_id",
            "tenant_id",
            "workspace_id",
            "application_id",
            "task_class",
            "target_capability",
            "envelope",
            "baseline",
            "baseline_agent_id",
            "baseline_candidate_id",
            "goal_summary",
            "success_metric",
            "dataset_id",
            "dataset_content_digest",
            "acceptance_criteria_ref",
            "allowed_patterns",
            "allowed_tools",
            "forbidden_tools",
            "admitted_configuration_surface",
            "allowed_merge_strategies",
            "max_candidates",
            "max_iterations",
            "max_generation_cost",
            "max_eval_cost",
            "min_utility_delta",
            "aggregate_limits",
            "require_human_approval",
            "external_effects_prohibited",
            "created_by",
            "created_at",
        },
        AgentDesignSearchRun: {
            "search_run_id",
            "objective_id",
            "tenant_id",
            "workspace_id",
            "task_class",
            "envelope",
            "strategy_name",
            "status",
            "baseline",
            "generated_candidate_ids",
            "promoted_candidate_id",
            "selection_outcome",
            "total_generation_cost",
            "total_evaluation_cost",
            "resource_accounting",
            "accounting_evidence",
            "baseline_execution_ref",
            "candidate_execution_ref",
            "eval_run_ref",
            "eval_comparison_ref",
            "stop_reason",
            "structured_stop_reason",
            "started_at",
            "completed_at",
        },
        AgentCandidateDraft: {
            "candidate_id",
            "objective_id",
            "search_run_id",
            "tenant_id",
            "workspace_id",
            "lineage_id",
            "parent_candidate_id",
            "generated_by",
            "generation_strategy",
            "design_rationale",
            "baseline",
            "candidate_configuration_digest",
            "configuration_delta",
            "scaffold_pattern",
            "scaffold_output_ref",
            "source_artifact_ref",
            "contract_draft",
            "prompt_assets",
            "tool_policy",
            "state_schema",
            "capabilities",
            "created_at",
        },
        AgentCandidateRecord: {
            "snapshot_id",
            "sequence",
            "candidate_id",
            "objective_id",
            "search_run_id",
            "tenant_id",
            "workspace_id",
            "lineage_id",
            "parent_candidate_id",
            "envelope",
            "status",
            "baseline",
            "candidate_configuration_digest",
            "configuration_delta",
            "scaffold_pattern",
            "scaffold_output_ref",
            "source_artifact_ref",
            "agent_contract_snapshot",
            "static_gate_result",
            "eval_suite_id",
            "evaluation_result",
            "utility_score",
            "baseline_utility_score",
            "utility_delta",
            "novelty_score",
            "complexity_score",
            "generation_cost",
            "evaluation_cost",
            "rejection_reason",
            "w1_lab_stop_evidence",
            "promotion_request_id",
            "created_by",
            "created_at",
            "archived_at",
        },
        AgentCandidateEvaluationResult: {
            "candidate_id",
            "baseline_agent_id",
            "passed",
            "quality_score",
            "cost_normalized",
            "latency_ms",
            "total_tokens",
            "step_count",
            "tool_calls",
            "llm_calls",
            "hitl_interventions",
            "regression_flags",
            "utility_score",
            "baseline_utility_score",
            "utility_delta",
            "golden_pass_rate",
            "negative_pass_rate",
            "adversarial_pass_rate",
            "failure_reasons",
            "execution_ref",
            "evaluation_ref",
            "baseline_execution_ref",
            "eval_run_ref",
            "eval_comparison_ref",
            "evidence_complete",
        },
        AgentCandidateEvidenceBundle: {
            "bundle_id",
            "candidate_id",
            "objective_id",
            "tenant_id",
            "workspace_id",
            "search_run_id",
            "schema_version",
            "created_at",
            "created_by",
            "correlation_id",
            "trace_id",
            "evaluation_bundle_id",
            "risk_class",
            "retention_policy",
            "bundle_digest",
            "artifact_hash",
            "baseline_configuration_digest",
            "candidate_configuration_digest",
            "selection_outcome",
            "terminal_evidence_outcome",
            "w1_lab_stop_evidence",
            "candidate_record",
            "baseline_evaluation_result",
            "w1_baseline_retention_provenance",
            "evaluation_result",
            "static_gate_result",
            "policy_gate_result",
            "cost_report",
            "selection_policy",
            "security_adversarial_result",
            "approval_record",
            "promotion_decision",
            "rollback_pointer",
            "assembled_at",
            "objective_digest",
            "dataset_content_digest",
            "eval_dataset",
            "baseline_eval_run",
            "candidate_eval_run",
            "objective",
            "baseline_scenario_outputs",
            "candidate_scenario_outputs",
            "eval_thresholds",
            "sealed",
        },
        AdasW1SelectionAccountingEvidence: {
            "accounting_evidence_ref",
            "completeness",
            "tokens_consumed",
            "monetary_consumed",
            "root_executions_consumed",
            "candidate_id",
            "objective_id",
            "search_run_id",
            "tenant_id",
            "workspace_id",
            "baseline_execution_ref",
            "candidate_execution_ref",
            "aggregate_limits",
            "accepted_scope_ref",
        },
    }
    for model_cls, expected in expected_fields.items():
        assert set(model_cls.model_fields) == expected
    assert AgentCandidateStatus.DRAFT.value == "draft"


@pytest.mark.parametrize(
    "bad",
    [
        {"tokens_consumed": True},
        {"monetary_consumed": False},
        {"root_executions_consumed": "2"},
        {"root_executions_consumed": 2.0},
    ],
    ids=["tokens_bool", "monetary_bool", "roots_str", "roots_float"],
)
def test_ia21_strict_accounting_model_and_json_boundaries(bad: dict[str, object]) -> None:
    import json

    from intergrax.runtime.adaptive.agent_design_search.contracts import (
        AdasW1SelectionAccountingEvidence,
        parse_w1_selection_accounting,
    )

    payload = sample_w1_cost_report(**bad)
    with pytest.raises((ValidationError, ValueError)):
        AdasW1SelectionAccountingEvidence.model_validate(payload)
    with pytest.raises((ValidationError, ValueError)):
        AdasW1SelectionAccountingEvidence.model_validate_json(json.dumps(payload))
    with pytest.raises((ValidationError, ValueError)):
        parse_w1_selection_accounting(payload)
    with pytest.raises((ValidationError, ValueError)):
        ResourceAccountingEvidence.model_validate(bad)


def test_ia21_strict_limits_reject_bool_and_coerced_counts() -> None:
    for bad in (
        {"max_candidates": True},
        {"max_search_iterations": "1"},
        {"max_root_executions": 2.0},
        {"aggregate_token_allowance": True},
        {"aggregate_monetary_allowance": "10.0"},
    ):
        with pytest.raises((ValidationError, ValueError)):
            sample_limits().model_copy()
            from intergrax.runtime.adaptive.agent_design_search.contracts import AggregateResourceLimits

            AggregateResourceLimits.model_validate({**sample_limits().model_dump(mode="json"), **bad})


def test_ia21_baseline_consumption_reconciliation_and_no_double_count() -> None:
    from intergrax.runtime.adaptive.agent_design_search.contracts import validate_w1_selection_cost_report

    record = sample_record(
        sequence=2,
        status=AgentCandidateStatus.EVALUATED,
        static_gate_result={"passed": True},
        evaluation_result=sample_evaluation_mapping(passed=True),
    )
    cand_eval = AgentCandidateEvaluationResult(
        candidate_id=record.candidate_id, **sample_evaluation_mapping(passed=True)
    )
    base_eval = AgentCandidateEvaluationResult(
        candidate_id=record.candidate_id,
        baseline_agent_id="baseline-1",
        passed=True,
        quality_score=0.8,
        cost_normalized=0.0,
        latency_ms=10,
        total_tokens=20,
        utility_score=0.8,
        golden_pass_rate=1.0,
        negative_pass_rate=1.0,
        adversarial_pass_rate=1.0,
        execution_ref="base-exec-1",
        evaluation_ref="base-eval-1",
        baseline_execution_ref=AdasExecutionReference(execution_id="base-exec-1"),
        eval_run_ref=AdasEvalRunReference(eval_run_id="base-run-1"),
        eval_comparison_ref=AdasEvalComparisonReference(comparison_id="base-cmp-1"),
        evidence_complete=True,
    )
    # sample_evaluation_mapping has total_tokens=100; 100 (cand) + 20 (base) = 120
    with pytest.raises(ValueError, match="aggregate"):
        validate_w1_selection_cost_report(
            sample_w1_cost_report(tokens_consumed=110.0, root_executions_consumed=2),
            record=record,
            evaluation=cand_eval,
            baseline_evaluation=base_eval,
        )
    validate_w1_selection_cost_report(
        sample_w1_cost_report(tokens_consumed=120.0, root_executions_consumed=2),
        record=record,
        evaluation=cand_eval,
        baseline_evaluation=base_eval,
    )


def test_q12_utc_offset_equivalence_on_timestamp() -> None:
    instant = datetime(2025, 6, 1, 12, 0, 0, tzinfo=UTC)
    offset_equiv = instant.astimezone(timezone(timedelta(hours=2)))
    assert instant == offset_equiv
    assert instant.utcoffset() != offset_equiv.utcoffset()
    record = sample_record(
        status=AgentCandidateStatus.STATIC_GATE_FAILED,
        rejection_reason="x",
        static_gate_result={"passed": False, "reason": "x"},
    )
    gate_payload: dict[str, AdasJsonValue] = {"passed": False, "reason": "x"}
    common = {
        "bundle_id": "bundle-offset",
        "candidate_id": record.candidate_id,
        "objective_id": record.objective_id,
        "tenant_id": record.tenant_id,
        "workspace_id": record.workspace_id,
        "created_at": instant,
        "created_by": "operator",
        "baseline_configuration_digest": _DIGEST,
        "candidate_configuration_digest": record.candidate_configuration_digest,
        "candidate_record": record,
        "terminal_evidence_outcome": W1TerminalEvidenceOutcome.STATIC_PRE_EXECUTION_REJECTION,
        "static_gate_result": gate_payload,
        "assembled_at": instant,
        "sealed": True,
    }
    bundle_a = AgentCandidateEvidenceBundle(**common)
    bundle_b = AgentCandidateEvidenceBundle.model_validate(
        {**common, "created_at": offset_equiv, "assembled_at": offset_equiv}
    )
    dumped_a = canonical_record_json(bundle_a)
    dumped_b = canonical_record_json(bundle_b)
    assert dumped_a["created_at"] == dumped_b["created_at"]
    assert compute_evidence_bundle_digest(bundle_a) == compute_evidence_bundle_digest(bundle_b)


# --- C10 qualification witness corrections (Q01.04, Q02, Q03, Q12.08) ---


@pytest.mark.parametrize(
    "field",
    [
        "created_at",
        "created_by",
        "tenant_id",
        "workspace_id",
        "accepted_scope_ref",
        "policy_context_id",
        "correlation_id",
        "trace_id",
        "retention_policy",
    ],
)
def test_q01_04_envelope_mandatory_field_omission_rejected(field: str) -> None:
    from intergrax.runtime.adaptive.agent_design_search.contracts import AdasOperationalEnvelope

    payload = sample_envelope().model_dump()
    del payload[field]
    with pytest.raises(ValidationError):
        AdasOperationalEnvelope.model_validate(payload)


def test_q01_04_envelope_schema_version_defaults_to_canonical() -> None:
    from intergrax.runtime.adaptive.agent_design_search.contracts import AdasOperationalEnvelope

    payload = sample_envelope().model_dump()
    del payload["schema_version"]
    env = AdasOperationalEnvelope.model_validate(payload)
    assert env.schema_version == ADAS_CONTRACT_SCHEMA_VERSION == "1.0"


def test_q02_03_unsupported_merge_strategy_rejected() -> None:
    with pytest.raises(ValidationError):
        AgentDesignObjective.model_validate(
            {
                **sample_objective().model_dump(),
                "allowed_merge_strategies": (
                    MergeStrategy.LAST_WINS,
                    MergeStrategy.STRUCTURED_JSON,
                ),
            }
        )


def test_q02_06_lab_only_posture_false_rejected() -> None:
    with pytest.raises(ValidationError):
        AdasOperationalEnvelope.model_validate({**sample_envelope().model_dump(), "lab_only_posture": False})


def test_q02_07_external_effects_prohibited_false_rejected() -> None:
    with pytest.raises(ValidationError):
        AgentDesignObjective.model_validate(
            {
                **sample_objective().model_dump(),
                "external_effects_prohibited": False,
            }
        )


def _w1_draft_valid_payload() -> dict[str, Any]:
    draft = AgentCandidateDraft(
        candidate_id="cand-1",
        objective_id="obj-1",
        search_run_id="run-1",
        tenant_id="tenant-a",
        workspace_id="ws-a",
        lineage_id="line-1",
        generated_by="lab",
        generation_strategy="rule",
        design_rationale="test",
        baseline=sample_baseline(),
        candidate_configuration_digest="b" * 64,
        configuration_delta=sample_delta(),
        created_at=_NOW,
    )
    return draft.model_dump()


def test_q02_08_draft_valid_fixture_serializes_and_validates() -> None:
    AgentCandidateDraft.model_validate(_w1_draft_valid_payload())


@pytest.mark.parametrize(
    "field,value",
    [
        ("contract_draft", {"tool": "x"}),
        ("prompt_assets", {"system": "x"}),
        ("tool_policy", {"allow": ["t"]}),
        ("capabilities", ["cap-x"]),
    ],
)
def test_q02_08_draft_nonempty_w1_scaffold_field_rejected(field: str, value: object) -> None:
    payload = _w1_draft_valid_payload()
    payload[field] = value
    with pytest.raises(ValidationError):
        AgentCandidateDraft.model_validate(payload)


def _running_search_run_valid_payload() -> dict[str, Any]:
    run = AgentDesignSearchRun(
        search_run_id="run-1",
        objective_id="obj-1",
        tenant_id="tenant-a",
        workspace_id="ws-a",
        task_class="t",
        envelope=sample_envelope(),
        strategy_name="rule",
        status="running",
        baseline=sample_baseline(),
        resource_accounting=ResourceAccountingEvidence(),
        started_at=_NOW,
    )
    return run.model_dump()


def test_q03_06_running_search_run_fixture_validates() -> None:
    AgentDesignSearchRun.model_validate(_running_search_run_valid_payload())


@pytest.mark.parametrize(
    "field",
    [
        "search_run_id",
        "objective_id",
        "tenant_id",
        "workspace_id",
        "task_class",
        "strategy_name",
        "status",
    ],
)
def test_q03_06_blank_reference_identities_rejected(field: str) -> None:
    payload = _running_search_run_valid_payload()
    payload[field] = "   "
    with pytest.raises(ValidationError):
        AgentDesignSearchRun.model_validate(payload)


@pytest.mark.parametrize(
    "field",
    ["tenant_id", "workspace_id", "created_by", "policy_context_id"],
)
def test_q03_06_blank_supplied_envelope_reference_identities_rejected(field: str) -> None:
    payload = _running_search_run_valid_payload()
    AgentDesignSearchRun.model_validate(payload)
    payload["envelope"] = {**payload["envelope"], field: "   "}
    with pytest.raises(ValidationError):
        AgentDesignSearchRun.model_validate(payload)


def test_q03_06_blank_generated_candidate_id_rejected() -> None:
    payload = _running_search_run_valid_payload()
    payload["generated_candidate_ids"] = ("cand-1", "   ")
    with pytest.raises(ValidationError):
        AgentDesignSearchRun.model_validate(payload)


def test_q03_07_timezone_naive_datetime_rejected() -> None:
    naive = datetime(2025, 6, 1, 12, 0, 0)
    from intergrax.runtime.adaptive.agent_design_search.contracts import AdasOperationalEnvelope

    envelope_payload = sample_envelope().model_dump()
    envelope_payload["created_at"] = naive
    with pytest.raises(ValidationError):
        AdasOperationalEnvelope.model_validate(envelope_payload)
    with pytest.raises(ValidationError):
        AgentDesignSearchRun.model_validate(
            {
                "search_run_id": "run-1",
                "objective_id": "obj-1",
                "tenant_id": "tenant-a",
                "workspace_id": "ws-a",
                "task_class": "t",
                "envelope": sample_envelope().model_dump(),
                "strategy_name": "rule",
                "status": "running",
                "baseline": sample_baseline().model_dump(),
                "resource_accounting": ResourceAccountingEvidence().model_dump(),
                "started_at": naive,
            }
        )


@pytest.mark.parametrize(
    "bad",
    [
        {"nested": {"x": float("nan")}},
        {"nested": {"x": float("inf")}},
        {"nested": {"x": float("-inf")}},
        {"items": [float("nan")]},
        {"items": [float("inf")]},
        {"items": [float("-inf")]},
        {"items": [object()]},
    ],
    ids=[
        "map_nan",
        "map_pos_inf",
        "map_neg_inf",
        "array_nan",
        "array_pos_inf",
        "array_neg_inf",
        "array_non_json_object",
    ],
)
def test_q12_08_nested_nonfinite_json_rejected(bad: dict[str, object]) -> None:
    payload = sample_record().model_dump(mode="python")
    payload["agent_contract_snapshot"] = bad
    with pytest.raises((ValidationError, ValueError, TypeError)):
        AgentCandidateRecord.model_validate(payload)


def test_q12_04_canonical_optional_null_preserved() -> None:
    record = sample_record(sequence=0, status=AgentCandidateStatus.DRAFT).model_copy(
        update={"parent_candidate_id": None}
    )
    dumped = canonical_record_json(record)
    assert "parent_candidate_id" in dumped
    assert dumped["parent_candidate_id"] is None

    gate_failed = sample_record(
        sequence=1,
        status=AgentCandidateStatus.STATIC_GATE_FAILED,
        static_gate_result={"passed": False},
        rejection_reason="static gate rejected",
    )
    bundle = AgentCandidateEvidenceBundle(
        bundle_id="bundle-null-eval",
        candidate_id=gate_failed.candidate_id,
        objective_id=gate_failed.objective_id,
        tenant_id=gate_failed.tenant_id,
        workspace_id=gate_failed.workspace_id,
        created_at=_NOW,
        created_by="operator",
        baseline_configuration_digest=_DIGEST,
        candidate_configuration_digest=gate_failed.candidate_configuration_digest,
        candidate_record=gate_failed,
        static_gate_result={"passed": False},
        evaluation_result=None,
        terminal_evidence_outcome=W1TerminalEvidenceOutcome.STATIC_PRE_EXECUTION_REJECTION,
        assembled_at=_NOW,
        sealed=True,
    )
    bundle_dumped = canonical_record_json(bundle)
    assert "evaluation_result" in bundle_dumped
    assert bundle_dumped["evaluation_result"] is None


def test_q12_06_canonical_round_trip() -> None:
    import json as json_mod

    record = sample_record(
        sequence=1,
        status=AgentCandidateStatus.STATIC_GATE_FAILED,
        static_gate_result={"passed": False},
        rejection_reason="static gate rejected",
    )
    bundle = AgentCandidateEvidenceBundle(
        bundle_id="bundle-roundtrip",
        candidate_id=record.candidate_id,
        objective_id=record.objective_id,
        tenant_id=record.tenant_id,
        workspace_id=record.workspace_id,
        created_at=_NOW,
        created_by="operator",
        baseline_configuration_digest=_DIGEST,
        candidate_configuration_digest=record.candidate_configuration_digest,
        candidate_record=record,
        static_gate_result={"passed": False},
        evaluation_result=None,
        terminal_evidence_outcome=W1TerminalEvidenceOutcome.STATIC_PRE_EXECUTION_REJECTION,
        assembled_at=_NOW,
        sealed=True,
    )
    digest = compute_evidence_bundle_digest(bundle)
    bundle = bundle.model_copy(update={"bundle_digest": digest})
    for model in (record, bundle):
        first = canonical_record_json(model)
        serialized = json_mod.dumps(first, sort_keys=True)
        restored = type(model).model_validate(json_mod.loads(serialized))
        second = canonical_record_json(restored)
        assert first == second
    verify_evidence_bundle_digest(bundle.model_validate(json_mod.loads(json_mod.dumps(bundle.model_dump(mode="json")))))


def test_q12_07_meaningful_payload_mutation_changes_digest() -> None:
    record = sample_record(
        sequence=1,
        status=AgentCandidateStatus.STATIC_GATE_FAILED,
        static_gate_result={"passed": False},
        rejection_reason="static",
    )
    base = AgentCandidateEvidenceBundle(
        bundle_id="bundle-sensitive",
        candidate_id=record.candidate_id,
        objective_id=record.objective_id,
        tenant_id=record.tenant_id,
        workspace_id=record.workspace_id,
        created_at=_NOW,
        created_by="operator",
        baseline_configuration_digest=_DIGEST,
        candidate_configuration_digest=record.candidate_configuration_digest,
        candidate_record=record,
        static_gate_result={"passed": False},
        terminal_evidence_outcome=W1TerminalEvidenceOutcome.STATIC_PRE_EXECUTION_REJECTION,
        assembled_at=_NOW,
        sealed=True,
    )
    digest_a = compute_evidence_bundle_digest(base)
    changed = base.model_copy(update={"created_by": "auditor"})
    digest_b = compute_evidence_bundle_digest(changed)
    assert digest_a != digest_b
    forged_only = base.model_copy(update={"bundle_digest": "c" * 64})
    assert compute_evidence_bundle_digest(forged_only) == digest_a
    sealed = base.model_copy(update={"bundle_digest": digest_a})
    verify_evidence_bundle_digest(sealed)
    with pytest.raises(ValueError):
        verify_evidence_bundle_digest(sealed.model_copy(update={"bundle_digest": "d" * 64}))


_PIN_TIME = datetime(2026, 1, 1, tzinfo=UTC)


def _pinned_w1_dumps() -> dict[str, str]:
    envelope = sample_envelope(created_at=_PIN_TIME)
    delta = ConfigurationDelta(prior_value=MergeStrategy.LAST_WINS, replacement_value=MergeStrategy.CONCAT)
    limits = AggregateResourceLimits(
        aggregate_token_allowance=10.0,
        aggregate_monetary_allowance=1.0,
        deadline_at=_PIN_TIME,
    )
    objective = AgentDesignObjective(
        objective_id="obj-pin",
        tenant_id="tenant-a",
        workspace_id="ws-a",
        task_class="merge-lab",
        target_capability="orchestration.profile",
        envelope=envelope,
        baseline=sample_baseline(),
        goal_summary="goal",
        success_metric="utility",
        dataset_id="ds-1",
        dataset_content_digest=_DIGEST,
        acceptance_criteria_ref="crit-1",
        aggregate_limits=limits,
        created_by="operator",
        created_at=_PIN_TIME,
    )
    draft = AgentCandidateDraft(
        candidate_id="cand-pin",
        objective_id="obj-pin",
        search_run_id="run-pin",
        tenant_id="tenant-a",
        workspace_id="ws-a",
        lineage_id="lineage-pin",
        generated_by="rule_based_variant",
        generation_strategy="rule_based_w1_merge",
        design_rationale="pin",
        baseline=sample_baseline(),
        candidate_configuration_digest=_DIGEST,
        configuration_delta=delta,
        created_at=_PIN_TIME,
    )
    record = AgentCandidateRecord(
        snapshot_id="snap-pin",
        sequence=0,
        candidate_id="cand-pin",
        objective_id="obj-pin",
        search_run_id="run-pin",
        tenant_id="tenant-a",
        workspace_id="ws-a",
        lineage_id="lineage-pin",
        status=AgentCandidateStatus.DRAFT,
        envelope=envelope,
        baseline=sample_baseline(),
        candidate_configuration_digest=_DIGEST,
        configuration_delta=delta,
        created_by="operator",
        created_at=_PIN_TIME,
    )
    models = {"objective": objective, "draft": draft, "record": record}
    dumps = {name: model.model_dump_json() for name, model in models.items()}
    assert AgentCandidateRecord.model_validate_json(dumps["record"]).model_dump_json() == dumps["record"]
    return {name: hashlib.sha256(text.encode("utf-8")).hexdigest() for name, text in dumps.items()}


def test_w1_profile_records_validate_unchanged() -> None:
    assert _pinned_w1_dumps() == {
        "objective": "8c8cbd19a4c58adc4f6f80c5575bf673e6562f893c98af2652dbdd94c1e28202",
        "draft": "4c1d1c4241b94ff7edf6e4cd52c3c479cd4fd81a6a7e79caa671653c76ecb658",
        "record": "ee95357b7757fd5c138e2560aff82d6e299db10a79a957731ca91a48b537a22d",
    }
    assert (
        merge_strategy_configuration_digest(MergeStrategy.CONCAT)
        == "6a7094a3bb1db2c000682245062a177edc448e1da2b2a3eae89752b55e68e47d"
    )
    assert (
        merge_strategy_configuration_digest(MergeStrategy.LAST_WINS)
        == "57f6bb3723b966ade7c6943381ab16d61bd2a10919544f38f3fef20194d86831"
    )


def _w2(module: ModuleType, name: str) -> Any:
    symbol = optional(module, name, None)
    assert symbol is not None, f"W2 interface missing: {module.__name__}.{name}"
    return symbol


def _w2_limit_values(**overrides: Any) -> dict[str, Any]:
    return {
        "max_candidates": 3,
        "max_search_iterations": 1,
        "max_root_executions": 4,
        "max_parallel_trials": 2,
        "aggregate_token_allowance": 1000.0,
        "aggregate_monetary_allowance": 10.0,
        "deadline_at": _NOW + timedelta(hours=1),
        **overrides,
    }


def test_w2_delta_requires_declared_change_scope() -> None:
    delta_type = _w2(adas_contracts, "W2ConfigurationDelta")
    values = {"admitted_field": "max_parallel_nodes", "prior_value": None, "replacement_value": 2}
    with pytest.raises(ValidationError, match="change_scope"):
        delta_type.model_validate(values)
    with pytest.raises(ValidationError, match="change_scope"):
        delta_type.model_validate({**values, "change_scope": "global"})
    delta = delta_type.model_validate({**values, "change_scope": "invariant"})
    assert delta.change_scope.value == "invariant"


def test_w2_unbounded_or_over_cap_limits_rejected() -> None:
    limits_type = _w2(adas_contracts, "W2AggregateResourceLimits")
    limits_type.model_validate(_w2_limit_values())
    rejected: tuple[dict[str, Any], ...] = (
        {"max_candidates": 4},
        {"max_candidates": 0},
        {"max_candidates": True},
        {"max_search_iterations": 2},
        {"max_root_executions": adas_contracts.W2_MAX_ROOT_EXECUTIONS + 1},
        {"max_root_executions": 1},
        {"max_parallel_trials": 3},
        {"max_parallel_trials": 0},
        {"aggregate_token_allowance": float("inf")},
        {"aggregate_token_allowance": None},
        {"aggregate_monetary_allowance": float("nan")},
        {"deadline_at": None},
        {"deadline_at": datetime(2026, 1, 1)},
    )
    for override in rejected:
        with pytest.raises(ValidationError):
            limits_type.model_validate(_w2_limit_values(**override))
