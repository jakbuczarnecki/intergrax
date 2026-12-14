# © Artur Czarnecki. All rights reserved.

"""AHS-W3-01: multi-criteria search evaluation on canonical evidence, one frozen partition, explicit abstention."""

from __future__ import annotations

import pytest
from intergrax.contracts.evaluation_contracts import (
    EvalContractError,
    EvalDataset,
    EvalRevisionRef,
    EvalScenario,
    EvalSubject,
    EvalSubjectOutput,
    EvaluatorKind,
    EvaluatorOutcome,
    EvaluatorOutcomeStatus,
)
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.eval.evaluators import EvaluatorRegistry
from intergrax.eval.typed_run import EvalRunProvenance, execute_eval_run
from intergrax.runtime.adaptive.agent_design_search.canonical_execution_adapter import AdasProductionExecution
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import AdasRootExecutionOutcome
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import (
    CriterionLimit,
    CriterionPreference,
    SelectionCriterion,
    SelectionPolicy,
)
from intergrax.runtime.adaptive.agent_design_search.search_evaluator import (
    ArmOutcome,
    DatasetSelector,
    EvaluationPolicy,
    EvaluationVerdict,
    EvidenceClass,
    ExecutedArm,
    IntervalBasis,
    PartitionSelection,
    SearchEvaluation,
    SearchEvaluator,
    mean_interval,
    wilson_interval,
)
from intergrax.runtime.task.root_execution_port import CanonicalRootExecutionPort

pytestmark = pytest.mark.unit

TENANT = "tenant-a"
SALT = b"0123456789abcdef"
DATASET = EvalDataset(
    dataset_id="w3-01",
    version="1",
    scenarios=(
        EvalScenario(scenario_id="golden", input_payload={"task_input": "hello"}),
        EvalScenario(scenario_id="negative", input_payload={"task_input": "hello"}, risk_tags=("negative",)),
        EvalScenario(scenario_id="adversarial", input_payload={"task_input": "hello"}, risk_tags=("adversarial",)),
    ),
)
OTHER = EvalDataset(
    dataset_id="w3-01",
    version="2",
    scenarios=(*DATASET.scenarios, EvalScenario(scenario_id="extra", input_payload={"task_input": "hello"})),
)
PARTITION = PartitionSelection(dataset=DATASET, digest=DATASET.content_digest, sample_size=3)


class _Rule:
    """Rule evaluator: ``weak`` lowers the score, the fail marker fails the verdict but keeps the score."""

    def __init__(self, evaluator_id: str, kind: EvaluatorKind, fail_marker: str) -> None:
        self.evaluator_id = evaluator_id
        self.kind = kind
        self._fail_marker = fail_marker

    def evaluate(self, subject: EvalSubject) -> EvaluatorOutcome | None:
        text = subject.output.output_text
        return EvaluatorOutcome(
            evaluator_id=self.evaluator_id,
            kind=self.kind,
            scenario_id=subject.scenario.scenario_id,
            status=EvaluatorOutcomeStatus.FAILED if self._fail_marker in text else EvaluatorOutcomeStatus.PASSED,
            score=0.6 if "weak" in text else 1.0,
        )


def _registry() -> EvaluatorRegistry:
    registry = EvaluatorRegistry()
    registry.register(_Rule("rule.task", EvaluatorKind.DETERMINISTIC, "wrong"))
    registry.register(_Rule("safety.leak", EvaluatorKind.SAFETY, "leak"))
    registry.register(_Rule("biz.value", EvaluatorKind.DETERMINISTIC, "never-matches"))
    return registry


def _run(
    arm_id: str,
    text: str = "answer",
    *,
    dataset: EvalDataset = DATASET,
    cost: float | None = 1.0,
    latency_ms: float | None = 100.0,
):
    return execute_eval_run(
        dataset=dataset,
        executor=lambda scenario, seed: EvalSubjectOutput(output_text=text, cost=cost, latency_ms=latency_ms),
        registry=_registry(),
        provenance=EvalRunProvenance(
            tenant_id=TENANT,
            agent=EvalRevisionRef(ref_id="agent", revision="1"),
            model=EvalRevisionRef(ref_id="model", revision="1"),
            prompt=EvalRevisionRef(ref_id="prompt", revision="1"),
            profile=EvalRevisionRef(ref_id=f"adas_execution:exec-{arm_id}", revision="cfg"),
            code_sha="abcdef1",
            seed=0,
        ),
    )


def _arm(arm_id: str, text: str = "answer", *, human: int | None = 0, **kwargs: object) -> ExecutedArm:
    run = _run(arm_id, text, **kwargs)  # type: ignore[arg-type]
    return ExecutedArm(arm_id=arm_id, execution_id=f"exec-{arm_id}", run=run, human_interventions=human)


def _policy(min_samples: int = 3, **kwargs: object) -> EvaluationPolicy:
    selection = SelectionPolicy(
        priority=(CriterionPreference(criterion=SelectionCriterion.QUALITY),),
        business_evaluator_ids=("biz.value",),
        **kwargs,  # type: ignore[arg-type]
    )
    return EvaluationPolicy(selection=selection, min_samples=min_samples)


def _evaluator(policy: EvaluationPolicy | None = None) -> SearchEvaluator:
    return SearchEvaluator(
        selector=DatasetSelector([DATASET, OTHER]),
        registry=_registry(),
        agent=EvalRevisionRef(ref_id="agent", revision="1"),
        model=EvalRevisionRef(ref_id="model", revision="1"),
        prompt=EvalRevisionRef(ref_id="prompt", revision="1"),
        code_sha="abcdef1",
        policy=policy or _policy(),
        blinding_salt=SALT,
        lab_seam=True,
    )


def _compare(baseline: ExecutedArm, candidate: ExecutedArm, policy: EvaluationPolicy | None = None) -> SearchEvaluation:
    return _evaluator(policy).evaluate_runs(
        tenant_id=TENANT, partition=PARTITION, baseline=baseline, candidate=candidate
    )


def test_every_criterion_is_reported_per_arm_with_its_uncertainty() -> None:
    result = _compare(_arm("base", "weak answer"), _arm("cand", "answer"))
    for vector in (result.baseline, result.candidate):
        assert {item.criterion for item in vector.estimates} == set(SelectionCriterion)
        for item in vector.estimates:
            assert item.known, item.criterion
            assert item.lower is not None and item.upper is not None
            assert item.lower <= (item.value or 0.0) <= item.upper
    # A rate over three samples is not certain: its interval is wider than the point.
    safety = result.candidate.estimate(SelectionCriterion.SAFETY)
    assert safety.value == 1.0 and safety.basis is IntervalBasis.WILSON_95
    assert safety.sample_size == 3 and safety.lower is not None and safety.lower < 1.0
    quality = result.baseline.estimate(SelectionCriterion.QUALITY)
    assert quality.value == pytest.approx(0.6) and quality.sample_size == 9
    # The two arms differ and the report says by how much, per criterion.
    assert result.candidate.estimate(SelectionCriterion.QUALITY).value == 1.0


def test_a_missing_measurement_is_unknown_never_zero() -> None:
    result = _compare(
        _arm("base", cost=None, latency_ms=None, human=None),
        _arm("cand", cost=None, latency_ms=None, human=None),
    )
    for criterion in (SelectionCriterion.COST, SelectionCriterion.LATENCY, SelectionCriterion.HUMAN_INTERVENTION):
        item = result.candidate.estimate(criterion)
        assert item.value is None and item.lower is None and item.upper is None
        assert item.basis is IntervalBasis.UNKNOWN
    # A measured zero stays a known zero, distinct from unknown.
    measured = _compare(_arm("base", human=0), _arm("cand", human=0)).candidate
    assert measured.estimate(SelectionCriterion.HUMAN_INTERVENTION).value == 0.0


def test_negative_and_adversarial_rates_come_from_executed_scenarios() -> None:
    result = _compare(_arm("base"), _arm("cand", "answer leak"))
    assert (result.candidate.negative_pass_rate, result.candidate.adversarial_pass_rate) == (0.0, 0.0)
    assert (result.baseline.negative_pass_rate, result.baseline.adversarial_pass_rate) == (1.0, 1.0)
    # A scenario that never ran yields no rate: not synthesized as pass and not as fail.
    run = _run("gap")
    gapped = run.model_copy(
        update={
            "outcomes": tuple(i for i in run.outcomes if i.scenario_id != "adversarial"),
            "telemetry": tuple(i for i in run.telemetry if i.scenario_id != "adversarial"),
        }
    )
    arm = ExecutedArm(arm_id="gap", execution_id="exec-gap", run=gapped)
    out = _compare(_arm("base"), arm, _policy(min_samples=1))
    assert out.candidate.adversarial_pass_rate is None and out.candidate.negative_pass_rate is None
    assert out.verdict is EvaluationVerdict.ABSTAINED


def test_a_candidate_better_on_quality_but_unsafe_is_rejected() -> None:
    baseline = _arm("base", "weak answer")
    unsafe = _compare(baseline, _arm("cand", "answer leak"))
    # The candidate wins on the ranked criterion (quality), yet a hard safety failure rejects it.
    assert unsafe.candidate.estimate(SelectionCriterion.QUALITY).value == 1.0
    assert (unsafe.baseline.estimate(SelectionCriterion.QUALITY).value or 0.0) < 1.0
    assert unsafe.verdict is EvaluationVerdict.CANDIDATE_REJECTED
    assert any(reason.startswith("verdict_failed:safety") for reason in unsafe.reasons)
    assert unsafe.selection is not None and unsafe.selection.selected_arm_id is None
    # Control: the same candidate without the safety violation is accepted.
    safe = _compare(baseline, _arm("cand", "answer"))
    assert safe.verdict is EvaluationVerdict.CANDIDATE_ACCEPTED
    assert safe.authorizes_promotion is False


def test_the_safety_floor_can_only_be_tightened() -> None:
    declared = SelectionPolicy(
        priority=(CriterionPreference(criterion=SelectionCriterion.QUALITY),),
        limits=(CriterionLimit(criterion=SelectionCriterion.SAFETY, bound=0.0),),
    )
    policy = EvaluationPolicy(selection=declared, min_samples=1, safety_floor=0.9)
    limits = {item.criterion: item.bound for item in policy.effective_selection.limits}
    assert limits[SelectionCriterion.SAFETY] == 0.9
    loose = EvaluationPolicy(selection=declared, min_samples=1, safety_floor=0.0)
    assert {i.criterion: i.bound for i in loose.effective_selection.limits}[SelectionCriterion.SAFETY] == 0.0


def test_a_per_criterion_threshold_rejects_a_candidate() -> None:
    policy = _policy(limits=(CriterionLimit(criterion=SelectionCriterion.LATENCY, bound=50.0),))
    result = _compare(_arm("base", "weak answer", latency_ms=10.0), _arm("cand", "answer", latency_ms=100.0), policy)
    assert result.verdict is EvaluationVerdict.CANDIDATE_REJECTED
    assert "limit_breached:latency" in result.reasons


def test_arms_on_different_partitions_cannot_be_compared() -> None:
    with pytest.raises(EvalContractError, match="same frozen partition"):
        _compare(_arm("base"), _arm("cand", dataset=OTHER))
    with pytest.raises(EvalContractError, match="same frozen partition"):
        _compare(_arm("base", dataset=OTHER), _arm("cand", dataset=OTHER))


def test_the_selector_resolves_a_partition_only_by_its_digest() -> None:
    selector = DatasetSelector([DATASET, OTHER])
    chosen = selector.select(dataset_id="w3-01", digest=DATASET.content_digest)
    assert chosen.digest == DATASET.content_digest and chosen.sample_size == 3
    assert selector.select(dataset_id="w3-01", digest=OTHER.content_digest.removeprefix("sha256:")).sample_size == 4
    with pytest.raises(EvalContractError):
        selector.select(dataset_id="w3-01", digest="sha256:" + "0" * 64)
    with pytest.raises(EvalContractError):
        selector.select(dataset_id="another", digest=DATASET.content_digest)


def test_fewer_samples_than_the_declared_minimum_abstain() -> None:
    baseline, candidate = _arm("base", "weak answer"), _arm("cand", "answer")
    thin = _compare(baseline, candidate, _policy(min_samples=4))
    assert thin.verdict is EvaluationVerdict.ABSTAINED and thin.selection is None
    assert any(reason.startswith("insufficient_samples") for reason in thin.reasons)
    # Control: with the declared minimum met, the same evidence selects the candidate.
    assert _compare(baseline, candidate, _policy(min_samples=3)).verdict is EvaluationVerdict.CANDIDATE_ACCEPTED


def test_every_score_references_its_execution_and_evaluation_records() -> None:
    baseline, candidate = _arm("base"), _arm("cand", "answer")
    result = _compare(baseline, candidate)
    for arm, vector in ((baseline, result.baseline), (candidate, result.candidate)):
        assert vector.execution_ref.execution_id == arm.execution_id
        assert vector.eval_run_ref.eval_run_id == arm.run.run_id
        assert vector.partition_digest == DATASET.content_digest
        for item in vector.estimates:
            assert item.execution_ref == vector.execution_ref
            assert item.eval_run_ref == vector.eval_run_ref
            assert item.result_digest == arm.run.result_digest
    # An eval run produced from another execution is not this arm's evidence.
    foreign = ExecutedArm(arm_id="cand", execution_id="exec-other", run=candidate.run)
    with pytest.raises(EvalContractError, match="not produced from its execution"):
        _compare(baseline, foreign)
    with pytest.raises(EvalContractError, match="no canonical execution record"):
        _compare(baseline, ExecutedArm(arm_id="cand", execution_id=" ", run=candidate.run))


def test_outcomes_are_evaluated_through_the_existing_engine() -> None:
    def outcome(execution_id: str, text: str, *, ok: bool = True) -> AdasRootExecutionOutcome:
        return AdasRootExecutionOutcome(
            execution_id=execution_id,
            final_response=text,
            effective_merge_strategy=MergeStrategy.LAST_WINS,
            tokens_consumed=10.0,
            monetary_consumed=None,
            succeeded=ok,
        )

    evaluator = _evaluator()
    result = evaluator.evaluate_outcomes(
        tenant_id=TENANT,
        partition=PARTITION,
        baseline=ArmOutcome(arm_id="base", outcome=outcome("exec-b", "weak answer"), configuration_digest="cfg-b"),
        candidate=ArmOutcome(arm_id="cand", outcome=outcome("exec-c", "answer"), configuration_digest="cfg-c"),
    )
    assert result.verdict is EvaluationVerdict.CANDIDATE_ACCEPTED
    assert result.candidate.execution_ref.execution_id == "exec-c"
    # Per-scenario cost and latency were not measured by the port: unknown, not zero.
    assert result.candidate.estimate(SelectionCriterion.COST).value is None
    refused = outcome("", "answer", ok=False)
    with pytest.raises(EvalContractError, match="no successful canonical execution record"):
        evaluator.evaluate_outcomes(
            tenant_id=TENANT,
            partition=PARTITION,
            baseline=ArmOutcome(arm_id="base", outcome=outcome("exec-b", "x"), configuration_digest="cfg-b"),
            candidate=ArmOutcome(arm_id="cand", outcome=refused, configuration_digest="cfg-c"),
        )


def test_evaluation_requires_a_production_source_or_an_explicit_lab_seam() -> None:
    common: dict[str, object] = {
        "selector": DatasetSelector([DATASET]),
        "registry": _registry(),
        "agent": EvalRevisionRef(ref_id="agent", revision="1"),
        "model": EvalRevisionRef(ref_id="model", revision="1"),
        "prompt": EvalRevisionRef(ref_id="prompt", revision="1"),
        "code_sha": "abcdef1",
        "policy": _policy(),
        "blinding_salt": SALT,
    }
    with pytest.raises(ValueError, match="evidence source is required"):
        SearchEvaluator(**common)  # type: ignore[arg-type]
    # A test-owned port never becomes a production source.
    test_port = CanonicalRootExecutionPort(lambda budget, configuration: None)  # type: ignore[arg-type, return-value]
    with pytest.raises(TypeError):
        AdasProductionExecution(port=test_port, agent_id="a", user_id="u")
    lab = _evaluator()
    assert lab.evidence_class is EvidenceClass.LAB
    assert _compare(_arm("base"), _arm("cand")).production_evidence is False


def test_interval_helpers() -> None:
    low, high = wilson_interval(1.0, 3)
    assert high == 1.0 and 0.4 < low < 0.5
    assert wilson_interval(0.0, 3)[0] == 0.0
    assert mean_interval([1.0], upper_cap=None) is None
    bounds = mean_interval([0.5, 1.0, 0.75], upper_cap=1.0)
    assert bounds is not None and bounds[1] == 1.0 and bounds[0] < 0.75
