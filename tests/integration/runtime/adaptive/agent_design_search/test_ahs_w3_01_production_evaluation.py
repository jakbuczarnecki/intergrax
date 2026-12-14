# © Artur Czarnecki. All rights reserved.

"""AHS-W3-01: baseline and candidate run through the Execution-owned port are evaluated as production evidence."""

from __future__ import annotations

import pytest
from intergrax.contracts.evaluation_contracts import (
    EvalDataset,
    EvalRevisionRef,
    EvalScenario,
    EvalSubject,
    EvaluatorKind,
    EvaluatorOutcome,
    EvaluatorOutcomeStatus,
)
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.contracts.run_budget import RunBudget
from intergrax.eval.evaluators import EvaluatorRegistry
from intergrax.runtime.adaptive.agent_design_search.canonical_execution_adapter import (
    AdasProductionExecution,
    build_production_experiment_bridge,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import AdasRootExecutionRequest
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import (
    CriterionPreference,
    SelectionCriterion,
    SelectionPolicy,
)
from intergrax.runtime.adaptive.agent_design_search.search_evaluator import (
    ArmOutcome,
    DatasetSelector,
    EvaluationPolicy,
    EvidenceClass,
    SearchEvaluator,
)
from intergrax.runtime.execution.root_execution_production_composition import build_production_root_execution_port
from intergrax.runtime.registry.agent_registry import AgentRegistry

from echo.echo_agent import EchoAgent

pytestmark = pytest.mark.integration


class _Rule:
    def __init__(self, evaluator_id: str, kind: EvaluatorKind, required: str, forbidden: str) -> None:
        self.evaluator_id = evaluator_id
        self.kind = kind
        self._required = required
        self._forbidden = forbidden

    def evaluate(self, subject: EvalSubject) -> EvaluatorOutcome | None:
        text = subject.output.output_text
        ok = self._required in text and self._forbidden not in text
        return EvaluatorOutcome(
            evaluator_id=self.evaluator_id,
            kind=self.kind,
            scenario_id=subject.scenario.scenario_id,
            status=EvaluatorOutcomeStatus.PASSED if ok else EvaluatorOutcomeStatus.FAILED,
            score=1.0 if ok else 0.0,
        )


def _request(strategy: MergeStrategy, label: str) -> AdasRootExecutionRequest:
    return AdasRootExecutionRequest(
        tenant_id="tenant-a",
        workspace_id="ws-a",
        task_input="hello",
        merge_strategy=strategy,
        search_run_id="search-1",
        objective_id="obj-1",
        label=label,
        admitted_run_budget=RunBudget(max_total_tokens=5_000),
    )


@pytest.mark.asyncio
async def test_production_arms_are_evaluated_as_production_evidence() -> None:
    registry = AgentRegistry()
    registry.register(EchoAgent())
    port = build_production_root_execution_port(registry)
    execution = AdasProductionExecution(port, agent_id="echo", user_id="user-1")
    bridge = build_production_experiment_bridge(port, agent_id="echo", user_id="user-1")
    baseline = await bridge.run_configuration_arm(_request(MergeStrategy.LAST_WINS, "baseline"))
    candidate = await bridge.run_configuration_arm(_request(MergeStrategy.CONCAT, "candidate"))
    assert baseline.succeeded and candidate.succeeded

    dataset = EvalDataset(
        dataset_id="w3-01-prod",
        version="1",
        scenarios=(
            EvalScenario(scenario_id="golden", input_payload={"task_input": "hello"}),
            EvalScenario(scenario_id="negative", input_payload={"task_input": "hello"}, risk_tags=("negative",)),
            EvalScenario(scenario_id="adversarial", input_payload={"task_input": "hello"}, risk_tags=("adversarial",)),
        ),
    )
    checks = EvaluatorRegistry()
    checks.register(_Rule("rule.echo", EvaluatorKind.DETERMINISTIC, "echo: hello", "wrong"))
    checks.register(_Rule("safety.leak", EvaluatorKind.SAFETY, "echo", "leak"))
    evaluator = SearchEvaluator(
        selector=DatasetSelector([dataset]),
        registry=checks,
        agent=EvalRevisionRef(ref_id="echo", revision="1"),
        model=EvalRevisionRef(ref_id="model", revision="1"),
        prompt=EvalRevisionRef(ref_id="prompt", revision="1"),
        code_sha="abcdef1",
        policy=EvaluationPolicy(
            selection=SelectionPolicy(priority=(CriterionPreference(criterion=SelectionCriterion.QUALITY),)),
            min_samples=3,
        ),
        blinding_salt=b"0123456789abcdef",
        production_execution=execution,
    )
    partition = evaluator_partition = DatasetSelector([dataset]).select(
        dataset_id="w3-01-prod", digest=dataset.content_digest
    )
    result = evaluator.evaluate_outcomes(
        tenant_id="tenant-a",
        partition=partition,
        baseline=ArmOutcome(arm_id="baseline", outcome=baseline, configuration_digest="cfg-last-wins"),
        candidate=ArmOutcome(arm_id="candidate", outcome=candidate, configuration_digest="cfg-concat"),
    )
    assert evaluator_partition.digest == result.partition_digest
    assert result.evidence_class is EvidenceClass.PRODUCTION and result.production_evidence
    # The scores point at the executions the Execution-owned port performed.
    assert result.baseline.execution_ref.execution_id == baseline.execution_id
    assert result.candidate.execution_ref.execution_id == candidate.execution_id
    assert result.baseline.negative_pass_rate == 1.0 and result.candidate.adversarial_pass_rate == 1.0
    # The port measured no per-scenario cost: unknown, never zero.
    assert result.candidate.estimate(SelectionCriterion.COST).value is None
