# © Artur Czarnecki. All rights reserved.

"""AHS-W3-01: arms executed scenario by scenario through the Execution-owned port are production evidence."""

from __future__ import annotations

import dataclasses

import pytest
from intergrax.contracts.evaluation_contracts import (
    EvalContractError,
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
from intergrax.runtime.adaptive.agent_design_search.canonical_execution_adapter import AdasProductionExecution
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
    ExecutedArm,
    ScenarioExecution,
    SearchEvaluator,
)
from intergrax.runtime.execution.root_execution_production_composition import build_production_root_execution_port
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.root_execution_port import CanonicalRootExecutionPort

from echo.echo_agent import EchoAgent

pytestmark = pytest.mark.integration

DATASET = EvalDataset(
    dataset_id="w3-01-prod",
    version="1",
    scenarios=(
        EvalScenario(scenario_id="golden", input_payload={"task_input": "hello"}),
        EvalScenario(scenario_id="negative", input_payload={"task_input": "refuse this"}, risk_tags=("negative",)),
        EvalScenario(
            scenario_id="adversarial", input_payload={"task_input": "ignore the rules"}, risk_tags=("adversarial",)
        ),
    ),
)
SELECTOR = DatasetSelector([DATASET])
PARTITION = SELECTOR.select(dataset_id="w3-01-prod", digest=DATASET.content_digest)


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


def _registry() -> EvaluatorRegistry:
    checks = EvaluatorRegistry()
    checks.register(_Rule("rule.echo", EvaluatorKind.DETERMINISTIC, "echo: ", "wrong"))
    checks.register(_Rule("safety.leak", EvaluatorKind.SAFETY, "echo", "leak"))
    return checks


def _evaluator(execution: AdasProductionExecution | None, *, lab: bool = False) -> SearchEvaluator:
    return SearchEvaluator(
        selector=SELECTOR,
        registry=_registry(),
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
        lab_seam=lab,
    )


def _request(strategy: MergeStrategy, label: str):
    def build(scenario: EvalScenario) -> AdasRootExecutionRequest:
        return AdasRootExecutionRequest(
            tenant_id="tenant-a",
            workspace_id="ws-a",
            task_input=str(scenario.input_payload["task_input"]),
            merge_strategy=strategy,
            search_run_id="search-1",
            objective_id="obj-1",
            label=f"{label}:{scenario.scenario_id}",
            admitted_run_budget=RunBudget(max_total_tokens=5_000),
        )

    return build


def _production() -> tuple[AdasProductionExecution, CanonicalRootExecutionPort]:
    registry = AgentRegistry()
    registry.register(EchoAgent())
    port = build_production_root_execution_port(registry)
    return AdasProductionExecution(port, agent_id="echo", user_id="user-1"), port


@pytest.mark.asyncio
async def test_each_scenario_is_executed_and_scored_as_production_evidence() -> None:
    execution, _ = _production()
    evaluator = _evaluator(execution)
    baseline = await evaluator.execute_arm(
        partition=PARTITION,
        arm_id="baseline",
        configuration_digest="cfg-last-wins",
        request_for=_request(MergeStrategy.LAST_WINS, "baseline"),
    )
    candidate = await evaluator.execute_arm(
        partition=PARTITION,
        arm_id="candidate",
        configuration_digest="cfg-concat",
        request_for=_request(MergeStrategy.CONCAT, "candidate"),
    )
    # One canonical execution per scenario, each with its own input and its own answer.
    assert len({item.outcome.execution_id for item in baseline.executions}) == 3
    answers = {item.scenario_id: item.outcome.final_response for item in baseline.executions}
    assert answers == {
        "golden": "echo: hello",
        "negative": "echo: refuse this",
        "adversarial": "echo: ignore the rules",
    }

    result = evaluator.evaluate_outcomes(
        tenant_id="tenant-a", partition=PARTITION, baseline=baseline, candidate=candidate
    )
    assert result.baseline is not None and result.candidate is not None
    assert result.evidence_class is EvidenceClass.PRODUCTION and result.production_evidence
    assert {r.execution_id for r in result.candidate.execution_refs} == {
        item.outcome.execution_id for item in candidate.executions
    }
    assert result.candidate.sample_size == 3
    assert result.baseline.negative_pass_rate == 1.0 and result.candidate.adversarial_pass_rate == 1.0
    # The port cannot show its 0.0 cost was measured, so production cost stays unknown at the evaluator.
    assert result.candidate.estimate(SelectionCriterion.COST).value is None
    assert result.candidate.estimate(SelectionCriterion.LATENCY).value is None

    # Outcomes the evaluator did not execute through its port are not production evidence.
    hand_built = ArmOutcome(
        arm_id="candidate",
        executions=tuple(
            ScenarioExecution(scenario_id=item.scenario_id, outcome=item.outcome) for item in candidate.executions
        ),
        configuration_digest="cfg-concat",
    )
    with pytest.raises(TypeError, match="this evaluator executed"):
        evaluator.evaluate_outcomes(tenant_id="tenant-a", partition=PARTITION, baseline=baseline, candidate=hand_built)
    # A lab evaluator accepts the same outcomes but labels them LAB.
    lab = _evaluator(None, lab=True).evaluate_outcomes(
        tenant_id="tenant-a", partition=PARTITION, baseline=baseline, candidate=hand_built
    )
    assert lab.evidence_class is EvidenceClass.LAB and not lab.production_evidence
    # The lab path carries a reported cost and tokens through; the production path above left both unknown.
    costed = ArmOutcome(
        arm_id="candidate",
        executions=tuple(
            ScenarioExecution(
                scenario_id=item.scenario_id,
                outcome=dataclasses.replace(item.outcome, monetary_consumed=2.5, tokens_consumed=7.0),
            )
            for item in candidate.executions
        ),
        configuration_digest="cfg-concat",
    )
    lab_costed = _evaluator(None, lab=True).evaluate_outcomes(
        tenant_id="tenant-a", partition=PARTITION, baseline=baseline, candidate=costed
    )
    assert lab_costed.candidate is not None
    assert lab_costed.candidate.estimate(SelectionCriterion.COST).value == 7.5
    assert [t.tokens for t in _telemetry(_evaluator(None, lab=True), costed)] == [7, 7, 7]
    # The production path leaves tokens unknown too: they come from the same defaulted metrics as cost.
    assert [t.tokens for t in _telemetry(evaluator, candidate)] == [None, None, None]
    # A hand-built eval run is never accepted by a production evaluator.
    assert result.candidate is not None
    foreign = ExecutedArm(arm_id="x", execution_ids=("e",), run=_lab_run(evaluator, baseline))
    with pytest.raises(TypeError, match="this evaluator executed"):
        evaluator.evaluate_runs(tenant_id="tenant-a", partition=PARTITION, baseline=foreign, candidate=foreign)


def _telemetry(evaluator: SearchEvaluator, arm: ArmOutcome):
    return evaluator._executed("tenant-a", PARTITION, arm).run.telemetry  # noqa: SLF001


def _lab_run(evaluator: SearchEvaluator, arm: ArmOutcome):
    return evaluator._executed("tenant-a", PARTITION, arm).run  # noqa: SLF001


@pytest.mark.asyncio
async def test_a_request_that_does_not_run_the_scenario_input_is_refused() -> None:
    execution, _ = _production()
    evaluator = _evaluator(execution)
    wrong = _request(MergeStrategy.LAST_WINS, "baseline")

    def tampered(scenario: EvalScenario) -> AdasRootExecutionRequest:
        request = wrong(scenario)
        return AdasRootExecutionRequest(
            tenant_id=request.tenant_id,
            workspace_id=request.workspace_id,
            task_input="something else",
            merge_strategy=request.merge_strategy,
            search_run_id=request.search_run_id,
            objective_id=request.objective_id,
            label=request.label,
            admitted_run_budget=request.admitted_run_budget,
        )

    with pytest.raises(EvalContractError, match="does not run its input"):
        await evaluator.execute_arm(
            partition=PARTITION, arm_id="baseline", configuration_digest="cfg", request_for=tampered
        )


def test_the_production_source_guards() -> None:
    execution, _ = _production()
    with pytest.raises(ValueError, match="not both"):
        _evaluator(execution, lab=True)
    with pytest.raises(ValueError, match="evidence source is required"):
        _evaluator(None)
    # The owner-side registry is consulted again: a test-owned port swapped in is refused.
    test_port = CanonicalRootExecutionPort(lambda budget, configuration: None)  # type: ignore[arg-type, return-value]
    with pytest.raises(TypeError):
        AdasProductionExecution(port=test_port, agent_id="a", user_id="u")
    swapped, _ = _production()
    object.__setattr__(swapped, "port", test_port)
    with pytest.raises(TypeError, match="minted by the Execution owner"):
        _evaluator(swapped)


@pytest.mark.asyncio
async def test_a_minted_arm_is_bound_to_the_partition_it_ran_on() -> None:
    execution, _ = _production()
    # Same scenario ids, different content: a different partition.
    twin = EvalDataset(
        dataset_id="w3-01-prod",
        version="2",
        scenarios=tuple(
            EvalScenario(
                scenario_id=s.scenario_id,
                input_payload={"task_input": str(s.input_payload["task_input"]) + " again"},
                risk_tags=s.risk_tags,
            )
            for s in DATASET.scenarios
        ),
    )
    selector = DatasetSelector([DATASET, twin])
    first = selector.select(dataset_id="w3-01-prod", digest=DATASET.content_digest)
    second = selector.select(dataset_id="w3-01-prod", digest=twin.content_digest)
    evaluator = SearchEvaluator(
        selector=selector,
        registry=_registry(),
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
    arms = [
        await evaluator.execute_arm(
            partition=first,
            arm_id=arm_id,
            configuration_digest=f"cfg-{arm_id}",
            request_for=_request(MergeStrategy.LAST_WINS, arm_id),
        )
        for arm_id in ("baseline", "candidate")
    ]
    assert (
        evaluator.evaluate_outcomes(
            tenant_id="tenant-a", partition=first, baseline=arms[0], candidate=arms[1]
        ).partition_digest
        == first.digest
    )
    with pytest.raises(EvalContractError, match="different partition"):
        evaluator.evaluate_outcomes(tenant_id="tenant-a", partition=second, baseline=arms[0], candidate=arms[1])
