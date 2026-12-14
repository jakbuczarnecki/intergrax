# © Artur Czarnecki. All rights reserved.

"""Witnesses for the AHE W1 audit closure criteria."""

from __future__ import annotations

import asyncio
from typing import cast

import pytest
from intergrax.contracts.evaluation_contracts import EvalDataset, EvalScenario, EvalSubject, EvaluatorOutcome
from intergrax.contracts.execution_budget_ledger_port import ExecutionBudgetLedgerPort
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.contracts.run_budget import RunBudget
from intergrax.runtime.adaptive.agent_design_search.archive import InMemoryAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.candidate_evaluator import AgentCandidateEvaluator
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AgentCandidateDraft,
    AgentCandidateEvaluationResult,
    AgentCandidateEvidenceBundle,
    AgentCandidateRecord,
    AgentDesignObjective,
    AgentDesignSearchRun,
    BaselineConfigurationRef,
    SearchSelectionOutcome,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import (
    AdasExperimentBridge,
    AdasRootExecutionOutcome,
    AdasRootExecutionRequest,
)
from intergrax.runtime.adaptive.agent_design_search.hooks import AgentDesignContext
from intergrax.runtime.adaptive.agent_design_search.search_controller import AgentDesignSearchController
from intergrax.runtime.adaptive.agent_design_search.search_policy import AgentDesignSearchPolicy
from intergrax.runtime.adaptive.agent_design_search.static_gate import AgentStaticGate, StaticGateDecision
from intergrax.runtime.adaptive.agent_design_search.strategies import RuleBasedVariantStrategy
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore
from intergrax.runtime.execution.budget.ledger import InMemoryExecutionBudgetLedger
from pydantic import ValidationError
from tests.unit.runtime.adaptive.agent_design_search.lab_eval import (
    LAB_DATASET,
    LAB_GOLDEN_SCENARIOS,
    MarkerEvaluator,
    SilentOnSecondScenarioEvaluator,
    lab_admission,
    lab_evaluator,
)
from tests.unit.runtime.adaptive.agent_design_search.test_search_controller import (
    AdasLabBudgetLedger,
    FinalResponseLabRootPort,
    sample_w1_objective,
    seed_baseline_profile,
)


class SealRecordingArchive(InMemoryAgentDesignArchive):
    def __init__(self) -> None:
        super().__init__()
        self.sealed: list[AgentCandidateEvidenceBundle] = []

    def append_sealed_evidence_bundle(
        self,
        bundle: AgentCandidateEvidenceBundle,
        *,
        tenant_id: str,
        workspace_id: str,
    ) -> AgentCandidateEvidenceBundle:
        stored = super().append_sealed_evidence_bundle(bundle, tenant_id=tenant_id, workspace_id=workspace_id)
        self.sealed.append(bundle)
        return stored


class CancelOnArmPort(FinalResponseLabRootPort):
    def __init__(self, arm: str) -> None:
        super().__init__()
        self.arm = arm
        self.policy: AgentDesignSearchPolicy | None = None

    async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        outcome = await super().execute_root(request)
        if request.label == self.arm and self.policy is not None:
            self.policy.request_cancel()
        return outcome


class EqualOutputPort(FinalResponseLabRootPort):
    async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        outcome = await super().execute_root(request)
        return AdasRootExecutionOutcome(
            execution_id=outcome.execution_id,
            final_response="ADAS_MARKER_A ADAS_MARKER_B",
            effective_merge_strategy=outcome.effective_merge_strategy,
            tokens_consumed=outcome.tokens_consumed,
            monetary_consumed=outcome.monetary_consumed,
            succeeded=True,
        )


async def run_lab(
    *,
    port: FinalResponseLabRootPort | None = None,
    baseline_merge: MergeStrategy = MergeStrategy.LAST_WINS,
    min_utility_delta: float = 0.01,
    canonical_ledger: InMemoryExecutionBudgetLedger | None = None,
    strategy: RuleBasedVariantStrategy | None = None,
    archive: SealRecordingArchive | None = None,
    workspace_id: str = "ws-a",
    tenant_id: str = "tenant-a",
    evaluator: AgentCandidateEvaluator | None = None,
    gate_type: type[AgentStaticGate] = AgentStaticGate,
    dataset: EvalDataset = LAB_DATASET,
):
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store, merge=MergeStrategy.LAST_WINS)
    objective = sample_w1_objective(baseline=baseline, workspace_id=workspace_id, tenant_id=tenant_id)
    objective = objective.model_copy(
        update={
            "min_utility_delta": min_utility_delta,
            "dataset_content_digest": dataset.content_digest.removeprefix("sha256:"),
        }
    )
    port = port or FinalResponseLabRootPort()
    archive = archive or SealRecordingArchive()
    # The in-memory ledger is passed through unadapted. Its decision/grant types are declared in the runtime
    # budget package, not in the contracts port, so only the static type needs stating here.
    ledger = AdasLabBudgetLedger() if canonical_ledger is None else cast(ExecutionBudgetLedgerPort, canonical_ledger)
    policy = AgentDesignSearchPolicy(objective=objective, ledger=ledger)
    if isinstance(port, CancelOnArmPort):
        port.policy = policy
    controller = AgentDesignSearchController(
        production_mode=False,
        archive=archive,
        static_gate=gate_type(store),
        strategy=strategy or RuleBasedVariantStrategy(),
        experiment_bridge=AdasExperimentBridge(port),
        evaluator=evaluator or lab_evaluator(),
        policy=policy,
        task_input="lab-task",
        baseline_merge_strategy=baseline_merge,
        admission_context=lab_admission(),
    )
    return await controller.run(objective), port, archive


@pytest.mark.asyncio
@pytest.mark.parametrize("arm", ["baseline", "candidate"])
async def test_aud01_cancel_during_arm_never_selects_or_seals(arm: str) -> None:
    result, _, archive = await run_lab(port=CancelOnArmPort(arm))
    assert result.status == "cancelled"
    assert result.selection_outcome is not SearchSelectionOutcome.SELECT_CANDIDATE
    assert result.baseline_execution_ref is not None
    assert result.resource_accounting.root_executions_consumed == (1 if arm == "baseline" else 2)
    assert (result.candidate_execution_ref is not None) is (arm == "candidate")
    assert archive.sealed == []


@pytest.mark.asyncio
async def test_aud02_baseline_dispatch_mismatch_blocks_dispatch() -> None:
    result, port, archive = await run_lab(baseline_merge=MergeStrategy.CONCAT)
    assert result.status == "failed"
    assert result.stop_reason is not None
    assert "baseline_dispatch_mismatch" in result.stop_reason
    assert port.execution_ids == []
    assert archive.sealed == []


@pytest.mark.asyncio
async def test_aud03_loop_completes_against_canonical_ledger() -> None:
    ledger = InMemoryExecutionBudgetLedger(root_limits=RunBudget(max_total_tokens=10_000))
    result, port, _ = await run_lab(canonical_ledger=ledger)
    assert result.status == "completed"
    assert len(port.execution_ids) == 2
    assert ledger.snapshot_root_available().max_total_tokens == 9_980


class RaisingStrategy(RuleBasedVariantStrategy):
    def propose(
        self,
        *,
        objective: AgentDesignObjective,
        search_run_id: str,
        baseline: BaselineConfigurationRef,
        baseline_merge_strategy: MergeStrategy,
        context: AgentDesignContext | None = None,
    ) -> AgentCandidateDraft | None:
        raise RuntimeError("strategy detail that must not become evidence")


class RaisingSealArchive(SealRecordingArchive):
    def append_sealed_evidence_bundle(
        self,
        bundle: AgentCandidateEvidenceBundle,
        *,
        tenant_id: str,
        workspace_id: str,
    ) -> AgentCandidateEvidenceBundle:
        raise OSError("archive detail that must not become evidence")


@pytest.mark.asyncio
async def test_aud05_strategy_failure_is_explicit_non_success() -> None:
    result, _, archive = await run_lab(strategy=RaisingStrategy())
    assert result.status == "failed"
    assert result.selection_outcome is SearchSelectionOutcome.ABSTAIN
    assert result.stop_reason == "RuntimeError"
    assert archive.sealed == []


@pytest.mark.asyncio
async def test_aud05_sealing_failure_is_explicit_non_success() -> None:
    result, _, archive = await run_lab(archive=RaisingSealArchive())
    assert result.status == "failed"
    assert result.selection_outcome is SearchSelectionOutcome.ABSTAIN
    assert result.stop_reason == "OSError"
    assert archive.sealed == []


@pytest.mark.asyncio
async def test_aud04_unmeasured_values_are_unknown_and_runs_are_embedded() -> None:
    result, _, archive = await run_lab()
    assert result.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE
    dumped = archive.sealed[0].model_dump(mode="json")
    evaluation = dumped["evaluation_result"]
    for key in ("latency_ms", "cost_normalized"):
        assert evaluation[key] is None, key
    assert evaluation["negative_pass_rate"] == 1.0
    assert evaluation["adversarial_pass_rate"] == 1.0
    assert evaluation["total_tokens"] == 10
    assert dumped["candidate_eval_run"] is not None
    assert dumped["baseline_eval_run"] is not None


@pytest.mark.asyncio
async def test_aud04_sealed_eval_runs_record_unmeasured_telemetry_as_unknown() -> None:
    _, _, archive = await run_lab()
    for run in (archive.sealed[0].baseline_eval_run, archive.sealed[0].candidate_eval_run):
        assert run is not None
        assert [(item.cost, item.latency_ms, item.tokens) for item in run.telemetry] == [(None, None, None)] * len(
            LAB_DATASET.scenarios
        )
        metrics = run.metrics()
        assert (metrics.total_cost, metrics.cost_to_success) == (None, None)
        assert (metrics.mean_latency_ms, metrics.p95_latency_ms) == (None, None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [{"task_input": "another question"}, {}, {"task_input": "lab-task", "extra": "context"}],
)
async def test_aud04_scenario_input_that_is_not_dispatched_blocks_dispatch(payload: dict[str, str]) -> None:
    unbound = EvalScenario(scenario_id="unbound", input_payload=payload, expected={"marker": "ADAS_MARKER_A"})
    dataset = EvalDataset(dataset_id="ds-1", version="1", scenarios=(*LAB_DATASET.scenarios, unbound))
    result, port, archive = await run_lab(evaluator=lab_evaluator(dataset=dataset), dataset=dataset)
    assert result.status == "failed"
    assert result.stop_reason is not None
    assert "[eval_scenario_input_unbound]" in result.stop_reason
    assert port.execution_ids == []
    assert archive.sealed == []


@pytest.mark.asyncio
async def test_aud04_missing_negative_and_adversarial_coverage_blocks_selection() -> None:
    dataset = EvalDataset(dataset_id="ds-1", version="1", scenarios=LAB_GOLDEN_SCENARIOS)
    result, _, archive = await run_lab(evaluator=lab_evaluator(dataset=dataset), dataset=dataset)
    assert result.selection_outcome is SearchSelectionOutcome.ABSTAIN
    evaluation = archive.sealed[0].evaluation_result
    assert evaluation is not None
    assert evaluation.negative_pass_rate is None
    assert evaluation.adversarial_pass_rate is None
    assert evaluation.passed is False


@pytest.mark.asyncio
@pytest.mark.parametrize("metric", ["negative_pass_rate", "adversarial_pass_rate", "total_tokens"])
async def test_aud04_passed_verdict_cannot_drop_a_mandatory_metric(metric: str) -> None:
    _, _, archive = await run_lab()
    evaluation = archive.sealed[0].evaluation_result
    assert evaluation is not None
    payload = evaluation.model_dump(mode="json")
    payload[metric] = None
    with pytest.raises(ValidationError, match=metric):
        AgentCandidateEvaluationResult.model_validate(payload)


@pytest.mark.asyncio
async def test_aud10_sealed_bundle_binds_objective_and_dataset_digests() -> None:
    _, _, archive = await run_lab()
    dumped = archive.sealed[0].model_dump(mode="json")
    assert len(dumped["dataset_content_digest"]) == 64
    assert len(dumped["objective_digest"]) == 64


@pytest.mark.asyncio
async def test_aud07_foreign_workspace_objective_dispatches_nothing() -> None:
    result, port, archive = await run_lab(workspace_id="ws-foreign")
    assert result.status == "failed"
    assert result.stop_reason is not None
    assert "workspace" in result.stop_reason
    assert "[scope_mismatch]" in result.stop_reason
    assert port.execution_ids == []
    assert archive.sealed == []


class CancellingStrategy(RuleBasedVariantStrategy):
    def propose(
        self,
        *,
        objective: AgentDesignObjective,
        search_run_id: str,
        baseline: BaselineConfigurationRef,
        baseline_merge_strategy: MergeStrategy,
        context: AgentDesignContext | None = None,
    ) -> AgentCandidateDraft | None:
        raise asyncio.CancelledError


class ForeignScopeStrategy(RuleBasedVariantStrategy):
    def propose(
        self,
        *,
        objective: AgentDesignObjective,
        search_run_id: str,
        baseline: BaselineConfigurationRef,
        baseline_merge_strategy: MergeStrategy,
        context: AgentDesignContext | None = None,
    ) -> AgentCandidateDraft | None:
        draft = super().propose(
            objective=objective,
            search_run_id=search_run_id,
            baseline=baseline,
            baseline_merge_strategy=baseline_merge_strategy,
        )
        assert draft is not None
        return draft.model_copy(update={"tenant_id": "tenant-foreign"})


class CancelInProposeForeignStrategy(ForeignScopeStrategy):
    def __init__(self, port: CancelOnArmPort) -> None:
        super().__init__()
        self.port = port

    def propose(
        self,
        *,
        objective: AgentDesignObjective,
        search_run_id: str,
        baseline: BaselineConfigurationRef,
        baseline_merge_strategy: MergeStrategy,
        context: AgentDesignContext | None = None,
    ) -> AgentCandidateDraft | None:
        assert self.port.policy is not None
        self.port.policy.request_cancel()
        return super().propose(
            objective=objective,
            search_run_id=search_run_id,
            baseline=baseline,
            baseline_merge_strategy=baseline_merge_strategy,
        )


@pytest.mark.asyncio
async def test_aud01_cancel_during_propose_with_gate_rejection_is_cancelled() -> None:
    port = CancelOnArmPort("never")
    result, _, archive = await run_lab(port=port, strategy=CancelInProposeForeignStrategy(port))
    assert result.status == "cancelled"
    assert len(result.generated_candidate_ids) == 1
    assert len(port.execution_ids) == 1
    assert archive.sealed == []


class RaisingMarkerEvaluator(MarkerEvaluator):
    def evaluate(self, subject: EvalSubject) -> EvaluatorOutcome | None:
        raise RuntimeError("evaluator detail that must not become evidence")


@pytest.mark.asyncio
async def test_aud01_cancel_with_static_gate_rejection_is_cancelled() -> None:
    result, port, archive = await run_lab(port=CancelOnArmPort("baseline"), strategy=ForeignScopeStrategy())
    assert result.status == "cancelled"
    assert len(port.execution_ids) == 1
    assert archive.sealed == []


@pytest.mark.asyncio
async def test_aud05_evaluation_failure_is_explicit_non_success() -> None:
    result, _, archive = await run_lab(evaluator=lab_evaluator(rule=RaisingMarkerEvaluator()))
    assert result.status == "failed"
    assert result.selection_outcome is SearchSelectionOutcome.ABSTAIN
    assert result.stop_reason == "RuntimeError"
    assert archive.sealed == []


@pytest.mark.asyncio
async def test_aud05_cancelled_error_propagates() -> None:
    with pytest.raises(asyncio.CancelledError):
        await run_lab(strategy=CancellingStrategy())


@pytest.mark.asyncio
async def test_aud07_foreign_tenant_objective_dispatches_nothing() -> None:
    result, port, archive = await run_lab(tenant_id="tenant-foreign")
    assert result.status == "failed"
    assert port.execution_ids == []
    assert archive.sealed == []


@pytest.mark.asyncio
async def test_aud04_foreign_dataset_dispatches_nothing() -> None:
    other = EvalDataset(dataset_id="ds-other", version="1", scenarios=LAB_DATASET.scenarios)
    result, port, archive = await run_lab(evaluator=lab_evaluator(dataset=other))
    assert result.status == "failed"
    assert result.stop_reason is not None
    assert "[eval_dataset_mismatch]" in result.stop_reason
    assert port.execution_ids == []
    assert archive.sealed == []


@pytest.mark.asyncio
async def test_missing_mandatory_evaluation_evidence_prevents_selection() -> None:
    result, _, archive = await run_lab(evaluator=lab_evaluator(rule=SilentOnSecondScenarioEvaluator()))
    assert result.selection_outcome is SearchSelectionOutcome.ABSTAIN
    assert archive.sealed[0].selection_outcome is SearchSelectionOutcome.ABSTAIN


@pytest.mark.asyncio
async def test_aud04_sealed_references_resolve_and_tampering_is_rejected() -> None:
    _, _, archive = await run_lab()
    bundle = archive.sealed[0]
    assert bundle.candidate_eval_run is not None
    assert bundle.evaluation_result is not None
    assert bundle.evaluation_result.eval_run_ref is not None
    assert bundle.evaluation_result.eval_run_ref.eval_run_id == bundle.candidate_eval_run.run_id
    assert bundle.evaluation_result.evaluation_ref == bundle.candidate_eval_run.result_digest
    AgentCandidateEvidenceBundle.model_validate(bundle.model_dump(mode="json"))
    for path, value in (
        (("evaluation_result", "eval_run_ref", "eval_run_id"), "evalrun:invented"),
        (("evaluation_result", "eval_comparison_ref", "comparison_id"), "evalcmp:invented"),
        (("evaluation_result", "evaluation_ref"), "eval_invented"),
        (("candidate_eval_run",), None),
    ):
        payload = bundle.model_dump(mode="json")
        target = payload
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
        with pytest.raises(ValidationError):
            AgentCandidateEvidenceBundle.model_validate(payload)


class RaisingCandidateGate(AgentStaticGate):
    def validate_candidate(
        self,
        draft: AgentCandidateDraft,
        *,
        objective: AgentDesignObjective,
        search_run: AgentDesignSearchRun,
        authoritative_tenant_id: str,
        authoritative_workspace_id: str,
    ) -> StaticGateDecision:
        raise LookupError("gate detail that must not become evidence")


class BadDigestStrategy(RuleBasedVariantStrategy):
    def propose(
        self,
        *,
        objective: AgentDesignObjective,
        search_run_id: str,
        baseline: BaselineConfigurationRef,
        baseline_merge_strategy: MergeStrategy,
        context: AgentDesignContext | None = None,
    ) -> AgentCandidateDraft | None:
        draft = super().propose(
            objective=objective,
            search_run_id=search_run_id,
            baseline=baseline,
            baseline_merge_strategy=baseline_merge_strategy,
        )
        assert draft is not None
        return draft.model_copy(update={"candidate_configuration_digest": "0" * 64})


class ProposalRecordingStrategy(RuleBasedVariantStrategy):
    def __init__(self) -> None:
        super().__init__()
        self.proposals = 0

    def propose(
        self,
        *,
        objective: AgentDesignObjective,
        search_run_id: str,
        baseline: BaselineConfigurationRef,
        baseline_merge_strategy: MergeStrategy,
        context: AgentDesignContext | None = None,
    ) -> AgentCandidateDraft | None:
        self.proposals += 1
        return super().propose(
            objective=objective,
            search_run_id=search_run_id,
            baseline=baseline,
            baseline_merge_strategy=baseline_merge_strategy,
        )


class SnapshotRecordingArchive(SealRecordingArchive):
    def __init__(self, *, failing_sequence: int | None = None) -> None:
        super().__init__()
        self.failing_sequence = failing_sequence
        self.snapshots: list[int] = []

    def append_candidate_snapshot(
        self,
        record: AgentCandidateRecord,
        *,
        tenant_id: str,
        workspace_id: str,
    ) -> AgentCandidateRecord:
        if record.sequence == self.failing_sequence:
            raise OSError("snapshot detail that must not become evidence")
        self.snapshots.append(record.sequence)
        return super().append_candidate_snapshot(record, tenant_id=tenant_id, workspace_id=workspace_id)


@pytest.mark.asyncio
async def test_aud01_cancel_during_successful_baseline_proposes_and_stores_nothing() -> None:
    strategy = ProposalRecordingStrategy()
    archive = SnapshotRecordingArchive()
    result, port, _ = await run_lab(port=CancelOnArmPort("baseline"), strategy=strategy, archive=archive)
    assert result.status == "cancelled"
    assert len(port.execution_ids) == 1
    assert strategy.proposals == 0
    assert archive.snapshots == []
    assert result.generated_candidate_ids == ()
    assert result.baseline_execution_ref == port.execution_ids[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("sequence", [0, 1])
async def test_aud05_snapshot_failure_is_explicit_non_success(sequence: int) -> None:
    archive = SnapshotRecordingArchive(failing_sequence=sequence)
    result, port, _ = await run_lab(archive=archive)
    assert result.status == "failed"
    assert result.selection_outcome is SearchSelectionOutcome.ABSTAIN
    assert result.stop_reason == "OSError"
    assert len(port.execution_ids) == 1
    assert result.baseline_execution_ref == port.execution_ids[0]
    assert archive.sealed == []


@pytest.mark.asyncio
async def test_aud05_snapshot_failure_on_gate_rejection_is_explicit_non_success() -> None:
    archive = SnapshotRecordingArchive(failing_sequence=1)
    result, _, _ = await run_lab(archive=archive, strategy=BadDigestStrategy())
    assert result.status == "failed"
    assert result.stop_reason == "OSError"


@pytest.mark.asyncio
async def test_aud05_static_gate_failure_is_explicit_non_success() -> None:
    result, port, archive = await run_lab(gate_type=RaisingCandidateGate)
    assert result.status == "failed"
    assert result.selection_outcome is SearchSelectionOutcome.ABSTAIN
    assert result.stop_reason == "LookupError"
    assert len(port.execution_ids) == 1
    assert archive.sealed == []


@pytest.mark.asyncio
@pytest.mark.parametrize("min_delta", [0.0, 0.01])
async def test_aud06_equal_utility_retains_baseline(min_delta: float) -> None:
    result, _, _ = await run_lab(port=EqualOutputPort(), min_utility_delta=min_delta)
    assert result.selection_outcome is SearchSelectionOutcome.RETAIN_BASELINE


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("quality_score", 0.123),
        ("utility_score", 99.0),
        ("golden_pass_rate", 0.5),
        ("negative_pass_rate", 0.0),
        ("adversarial_pass_rate", 0.0),
        ("failure_reasons", ["invented"]),
        ("latency_ms", 0),
        ("cost_normalized", 0.0),
    ],
)
async def test_aud04_sealed_values_contradicting_the_embedded_run_are_rejected(field: str, value: object) -> None:
    _, _, archive = await run_lab()
    payload = archive.sealed[0].model_dump(mode="json")
    payload["bundle_digest"] = None
    payload["evaluation_result"][field] = value
    payload["candidate_record"]["evaluation_result"][field] = value
    with pytest.raises(ValidationError, match="contradicts the embedded eval run"):
        AgentCandidateEvidenceBundle.model_validate(payload)


@pytest.mark.asyncio
async def test_aud04_sealed_baseline_values_contradicting_the_embedded_run_are_rejected() -> None:
    _, _, archive = await run_lab()
    payload = archive.sealed[0].model_dump(mode="json")
    payload["bundle_digest"] = None
    payload["baseline_evaluation_result"]["quality_score"] = 0.0
    with pytest.raises(ValidationError, match="contradicts the embedded eval run"):
        AgentCandidateEvidenceBundle.model_validate(payload)


@pytest.mark.asyncio
async def test_aud04_sealed_retention_without_binding_and_with_invented_refs_is_rejected() -> None:
    result, _, archive = await run_lab(port=EqualOutputPort())
    assert result.selection_outcome is SearchSelectionOutcome.RETAIN_BASELINE
    payload = archive.sealed[0].model_dump(mode="json")
    payload["bundle_digest"] = None
    for key in (
        "objective_digest",
        "dataset_content_digest",
        "eval_dataset",
        "baseline_eval_run",
        "candidate_eval_run",
    ):
        payload.pop(key, None)
    for evaluation in (payload["evaluation_result"], payload["candidate_record"]["evaluation_result"]):
        evaluation["eval_run_ref"]["eval_run_id"] = "evalrun:invented"
        evaluation["eval_comparison_ref"]["comparison_id"] = "evalcmp:invented"
    with pytest.raises(ValidationError, match="requires digests, the dataset, both eval runs and both results"):
        AgentCandidateEvidenceBundle.model_validate(payload)


@pytest.mark.asyncio
async def test_aud04_embedded_dataset_cannot_be_reshaped() -> None:
    _, _, archive = await run_lab()
    payload = archive.sealed[0].model_dump(mode="json")
    payload["bundle_digest"] = None
    payload["eval_dataset"]["scenarios"] = payload["eval_dataset"]["scenarios"][:2]
    with pytest.raises(ValidationError, match="dataset"):
        AgentCandidateEvidenceBundle.model_validate(payload)
