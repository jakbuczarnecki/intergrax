# © Artur Czarnecki. All rights reserved.

"""Witnesses for the AHE W1 audit closure criteria."""

from __future__ import annotations

import pytest
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.contracts.run_budget import RunBudget
from intergrax.runtime.adaptive.agent_design_search.archive import InMemoryAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.candidate_evaluator import AgentCandidateEvaluator
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AgentCandidateDraft,
    AgentCandidateEvidenceBundle,
    AgentDesignObjective,
    BaselineConfigurationRef,
    SearchSelectionOutcome,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import (
    AdasExperimentBridge,
    AdasRootExecutionOutcome,
    AdasRootExecutionRequest,
)
from intergrax.runtime.adaptive.agent_design_search.search_controller import AgentDesignSearchController
from intergrax.runtime.adaptive.agent_design_search.search_policy import AgentDesignSearchPolicy
from intergrax.runtime.adaptive.agent_design_search.static_gate import AgentStaticGate
from intergrax.runtime.adaptive.agent_design_search.strategies import RuleBasedVariantStrategy
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore
from intergrax.runtime.execution.budget.ledger import InMemoryExecutionBudgetLedger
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
    ) -> None:
        super().append_sealed_evidence_bundle(bundle, tenant_id=tenant_id, workspace_id=workspace_id)
        self.sealed.append(bundle)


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
):
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store, merge=MergeStrategy.LAST_WINS)
    objective = sample_w1_objective(baseline=baseline, workspace_id=workspace_id)
    objective = objective.model_copy(update={"min_utility_delta": min_utility_delta})
    port = port or FinalResponseLabRootPort()
    archive = archive or SealRecordingArchive()
    policy = AgentDesignSearchPolicy(objective=objective, ledger=canonical_ledger or AdasLabBudgetLedger())
    if isinstance(port, CancelOnArmPort):
        port.policy = policy
    controller = AgentDesignSearchController(
        archive=archive,
        static_gate=AgentStaticGate(store),
        strategy=strategy or RuleBasedVariantStrategy(),
        experiment_bridge=AdasExperimentBridge(port),
        evaluator=AgentCandidateEvaluator(),
        policy=policy,
        task_input="lab-task",
        baseline_merge_strategy=baseline_merge,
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
    ) -> AgentCandidateDraft | None:
        raise RuntimeError("strategy detail that must not become evidence")


class RaisingSealArchive(SealRecordingArchive):
    def append_sealed_evidence_bundle(
        self,
        bundle: AgentCandidateEvidenceBundle,
        *,
        tenant_id: str,
        workspace_id: str,
    ) -> None:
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
    for key in ("latency_ms", "cost_normalized", "negative_pass_rate", "adversarial_pass_rate"):
        assert evaluation[key] is None, key
    assert dumped["candidate_eval_run"] is not None
    assert dumped["baseline_eval_run"] is not None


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
    assert port.execution_ids == []
    assert archive.sealed == []


@pytest.mark.asyncio
@pytest.mark.parametrize("min_delta", [0.0, 0.01])
async def test_aud06_equal_utility_retains_baseline(min_delta: float) -> None:
    result, _, _ = await run_lab(port=EqualOutputPort(), min_utility_delta=min_delta)
    assert result.selection_outcome is SearchSelectionOutcome.RETAIN_BASELINE
