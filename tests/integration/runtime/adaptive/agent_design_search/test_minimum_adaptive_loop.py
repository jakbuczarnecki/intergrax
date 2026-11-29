# Â© Artur Czarnecki. All rights reserved.

"""Â§5.30 positive and negative W1 LAB behavioral witnesses."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.execution_identity import mint_execution_id
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.contracts.run_budget import RunBudget
from intergrax.runtime.adaptive.agent_design_search.archive import InMemoryAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.candidate_evaluator import AgentCandidateEvaluator
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AdasOperationalEnvelope,
    AgentCandidateDraft,
    AgentDesignObjective,
    AgentDesignSearchRun,
    AggregateResourceLimits,
    BaselineConfigurationRef,
    ConfigurationDelta,
    ResourceAccountingEvidence,
    SearchSelectionOutcome,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import (
    AdasExperimentBridge,
    AdasRootExecutionOutcome,
    AdasRootExecutionRequest,
)
from intergrax.runtime.adaptive.agent_design_search.search_controller import AgentDesignSearchController
from intergrax.runtime.adaptive.agent_design_search.search_policy import (
    AgentDesignSearchPolicy,
    SearchAdmissionOutcome,
)
from intergrax.runtime.adaptive.agent_design_search.sqlite_archive import SQLiteAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.static_gate import (
    AgentStaticGate,
    merge_strategy_configuration_digest,
)
from intergrax.runtime.adaptive.agent_design_search.strategies import RuleBasedVariantStrategy
from intergrax.runtime.adaptive.contracts import ProfileArtifactType, ProfileVersionDraft, ProfileVersionStatus
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore
from intergrax.runtime.nexus.response.final_response_composer import FinalResponseComposer


class AdasLabBudgetLedger:
    """Minimal ledger for ADAS LAB qualification â€” admits and records consumption."""

    def snapshot_root_available(self) -> RunBudget:
        return RunBudget(max_total_tokens=1_000_000)

    def consume_budget(self, execution_id: object, amounts: object) -> None:
        _ = (execution_id, amounts)


class FinalResponseLabRootPort:
    """Canonical composition path via FinalResponseComposer (Â§5.30)."""

    def __init__(
        self,
        *,
        empty_response: bool = False,
        force_mismatch: bool = False,
    ) -> None:
        self._empty = empty_response
        self._force_mismatch = force_mismatch
        self.execution_ids: list[str] = []

    async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        if self._empty:
            return AdasRootExecutionOutcome(
                execution_id=mint_execution_id(),
                final_response="",
                effective_merge_strategy=request.merge_strategy,
                tokens_consumed=1.0,
                monetary_consumed=0.0,
                succeeded=True,
            )
        run_id = "run_0123456789abcdef0123456789abcdef"
        results = [
            AgentExecutionResult(
                agent_id="adas_lab_agent_a",
                run_id=run_id,
                status=AgentExecutionStatus.COMPLETED,
                summary="ADAS_MARKER_A",
            ),
            AgentExecutionResult(
                agent_id="adas_lab_agent_b",
                run_id=run_id,
                status=AgentExecutionStatus.COMPLETED,
                summary="ADAS_MARKER_B",
            ),
        ]
        composer = FinalResponseComposer(merge_strategy=request.merge_strategy)
        final = composer.compose_summary(results)
        execution_id = mint_execution_id()
        self.execution_ids.append(execution_id)
        effective = MergeStrategy.CONCAT if self._force_mismatch else request.merge_strategy
        return AdasRootExecutionOutcome(
            execution_id=execution_id,
            final_response=final,
            effective_merge_strategy=effective,
            tokens_consumed=10.0,
            monetary_consumed=0.01,
            succeeded=True,
        )


def _envelope(tenant_id: str = "tenant-a", workspace_id: str = "ws-a") -> AdasOperationalEnvelope:
    now = datetime.now(UTC)
    return AdasOperationalEnvelope.model_validate(
        {
            "created_at": now,
            "created_by": "operator",
            "tenant_id": tenant_id,
            "workspace_id": workspace_id,
            "accepted_scope_ref": "scope/lab",
            "retention_policy": "lab-default",
            "correlation_id": "corr-1",
            "trace_id": "trace-1",
            "policy_context_id": "policy-1",
        }
    )


def seed_baseline_profile(
    store: InMemoryProfileVersionStore,
    *,
    merge: MergeStrategy = MergeStrategy.LAST_WINS,
    tenant_id: str = "tenant-a",
    version_id: str = "baseline-v1",
) -> BaselineConfigurationRef:
    store.create_from_draft(
        ProfileVersionDraft(
            version_id=version_id,
            artifact_type=ProfileArtifactType.ORCHESTRATION,
            artifact_payload={"merge_strategy": merge.value},
            status=ProfileVersionStatus.ACTIVE,
            created_by="operator",
        ),
        tenant_id=tenant_id,
        task_class="merge-lab",
    )
    digest = merge_strategy_configuration_digest(merge)
    return BaselineConfigurationRef(
        baseline_version_id=version_id,
        baseline_configuration_digest=digest,
        artifact_type=ProfileArtifactType.ORCHESTRATION,
    )


def sample_w1_objective(
    *,
    baseline: BaselineConfigurationRef,
    tenant_id: str = "tenant-a",
    workspace_id: str = "ws-a",
    limits: AggregateResourceLimits | None = None,
) -> AgentDesignObjective:
    now = datetime.now(UTC)
    if limits is None:
        limits = AggregateResourceLimits(
            aggregate_token_allowance=10_000.0,
            aggregate_monetary_allowance=100.0,
            deadline_at=now + timedelta(hours=1),
        )
    return AgentDesignObjective(
        objective_id="obj-w1-lab",
        tenant_id=tenant_id,
        workspace_id=workspace_id,
        task_class="merge-lab",
        target_capability="orchestration.profile",
        envelope=_envelope(tenant_id, workspace_id),
        baseline=baseline,
        goal_summary="W1 merge_strategy LAB",
        success_metric="utility",
        dataset_id="ds-1",
        dataset_content_digest="b" * 64,
        acceptance_criteria_ref="crit-1",
        aggregate_limits=limits,
        created_by="operator",
        created_at=now,
        min_utility_delta=0.01,
    )


def _build_controller(
    archive,
    *,
    port: FinalResponseLabRootPort | None = None,
    policy: AgentDesignSearchPolicy | None = None,
    objective=None,
):
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store, merge=MergeStrategy.LAST_WINS)
    objective = objective or sample_w1_objective(baseline=baseline)
    policy = policy or AgentDesignSearchPolicy(objective=objective, ledger=AdasLabBudgetLedger())
    port = port or FinalResponseLabRootPort()
    return (
        AgentDesignSearchController(
            archive=archive,
            static_gate=AgentStaticGate(store),
            strategy=RuleBasedVariantStrategy(),
            experiment_bridge=AdasExperimentBridge(port),
            evaluator=AgentCandidateEvaluator(),
            policy=policy,
            task_input="lab-input",
            baseline_merge_strategy=MergeStrategy.LAST_WINS,
        ),
        objective,
        port,
        store,
        baseline,
    )


@pytest.mark.asyncio
async def test_positive_witness_select_candidate_and_archive_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "adas-w1.sqlite3"
    archive = SQLiteAgentDesignArchive(db_path)
    controller, objective, port, _, _ = _build_controller(archive)
    result = await controller.run(objective)
    assert result.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE
    assert result.baseline_execution_ref != result.candidate_execution_ref
    assert len(port.execution_ids) == 2

    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT bundle_id FROM adas_evidence_bundles LIMIT 1").fetchone()
    assert row is not None
    bundle_id = row[0]

    archive2 = SQLiteAgentDesignArchive(db_path)
    reloaded = archive2.get_sealed_evidence_bundle(
        bundle_id, tenant_id=objective.tenant_id, workspace_id=objective.workspace_id
    )
    assert reloaded is not None
    assert reloaded.sealed is True
    assert reloaded.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE


@pytest.mark.asyncio
async def test_foreign_tenant_rejected_before_dispatch() -> None:
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store)
    objective = sample_w1_objective(baseline=baseline, tenant_id="tenant-a")
    gate = AgentStaticGate(store)
    foreign = sample_w1_objective(baseline=baseline, tenant_id="tenant-foreign")
    decision = gate.validate_baseline_binding(
        baseline,
        objective=foreign,
        authoritative_tenant_id=objective.tenant_id,
        authoritative_workspace_id=objective.workspace_id,
        task_class=objective.task_class,
    )
    assert not decision.passed


@pytest.mark.asyncio
async def test_invalid_configuration_rejected_before_candidate_dispatch() -> None:
    archive = InMemoryAgentDesignArchive()
    controller, objective, _, store, baseline = _build_controller(archive)
    gate = AgentStaticGate(store)
    now = datetime.now(UTC)
    draft = AgentCandidateDraft(
        candidate_id="cand-bad",
        objective_id=objective.objective_id,
        search_run_id="run-x",
        tenant_id=objective.tenant_id,
        workspace_id=objective.workspace_id,
        lineage_id="lin-1",
        generated_by="test",
        generation_strategy="rule_based_w1_merge",
        design_rationale="bad",
        baseline=baseline,
        candidate_configuration_digest="f" * 64,
        configuration_delta=ConfigurationDelta(
            prior_value=MergeStrategy.LAST_WINS,
            replacement_value=MergeStrategy.CONCAT,
        ),
        created_at=now,
    )
    search_run = AgentDesignSearchRun(
        search_run_id="run-x",
        objective_id=objective.objective_id,
        tenant_id=objective.tenant_id,
        workspace_id=objective.workspace_id,
        task_class=objective.task_class,
        envelope=objective.envelope,
        strategy_name="rule_based_w1_merge",
        status="running",
        baseline=baseline,
        resource_accounting=ResourceAccountingEvidence(),
        started_at=now,
    )
    assert not gate.validate_candidate(
        draft,
        objective=objective,
        search_run=search_run,
        authoritative_tenant_id=objective.tenant_id,
        authoritative_workspace_id=objective.workspace_id,
    ).passed


@pytest.mark.asyncio
async def test_exhausted_budget_prevents_second_dispatch() -> None:
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store)
    now = datetime.now(UTC)
    limits = AggregateResourceLimits(
        aggregate_token_allowance=10_000.0,
        aggregate_monetary_allowance=100.0,
        deadline_at=now + timedelta(hours=1),
    )
    objective = sample_w1_objective(baseline=baseline, limits=limits)
    policy = AgentDesignSearchPolicy(objective=objective, ledger=AdasLabBudgetLedger())
    assert policy.admit_root_execution(search_run_id="run-1")[0] is SearchAdmissionOutcome.ADMITTED
    policy.mark_dispatched()
    policy.reconcile_execution(
        tokens=1.0,
        monetary=0.0,
        execution_id="exec_0123456789abcdef0123456789abcdef",
    )
    assert policy.admit_root_execution(search_run_id="run-1")[0] is SearchAdmissionOutcome.ADMITTED
    policy.mark_dispatched()
    policy.reconcile_execution(
        tokens=1.0,
        monetary=0.0,
        execution_id="exec_f123456789abcdef0123456789abcdef",
    )
    outcome, _ = policy.admit_root_execution(search_run_id="run-1", candidate_id="cand-1")
    assert outcome is SearchAdmissionOutcome.REJECTED_BUDGET


@pytest.mark.asyncio
async def test_abstain_unacceptable_baseline_and_candidate() -> None:
    port = FinalResponseLabRootPort(empty_response=True)
    archive = InMemoryAgentDesignArchive()
    controller, objective, _, _, _ = _build_controller(archive, port=port)
    result = await controller.run(objective)
    assert result.selection_outcome is SearchSelectionOutcome.ABSTAIN


@pytest.mark.asyncio
async def test_retain_baseline_no_improvement() -> None:
    port = FinalResponseLabRootPort()
    archive = InMemoryAgentDesignArchive()
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store, merge=MergeStrategy.CONCAT)
    objective = sample_w1_objective(baseline=baseline)
    policy = AgentDesignSearchPolicy(objective=objective, ledger=AdasLabBudgetLedger())
    controller = AgentDesignSearchController(
        archive=archive,
        static_gate=AgentStaticGate(store),
        strategy=RuleBasedVariantStrategy(),
        experiment_bridge=AdasExperimentBridge(port),
        evaluator=AgentCandidateEvaluator(),
        policy=policy,
        task_input="lab-input",
        baseline_merge_strategy=MergeStrategy.CONCAT,
    )
    result = await controller.run(objective)
    assert result.selection_outcome in {
        SearchSelectionOutcome.RETAIN_BASELINE,
        SearchSelectionOutcome.ABSTAIN,
    }
