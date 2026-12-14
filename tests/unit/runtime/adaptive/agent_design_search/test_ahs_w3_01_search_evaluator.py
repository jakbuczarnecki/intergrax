# © Artur Czarnecki. All rights reserved.

"""AHS-W3-01: multi-criteria search evaluation on canonical evidence, one frozen partition, explicit abstention."""

from __future__ import annotations

import pytest
from intergrax.contracts.evaluation_contracts import (
    EvalContractError,
    EvalDataset,
    EvalRevisionRef,
    EvalRun,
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
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import AdasRootExecutionOutcome
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import (
    ArmEvidence,
    CriterionLimit,
    CriterionPreference,
    SelectionCriterion,
    SelectionPolicy,
    score_arm,
)
from intergrax.runtime.adaptive.agent_design_search.search_evaluator import (
    ArmOutcome,
    ArmVector,
    DatasetSelector,
    EvaluationPolicy,
    EvaluationVerdict,
    EvidenceClass,
    ExecutedArm,
    IntervalBasis,
    PartitionSelection,
    ScenarioExecution,
    SearchEvaluation,
    SearchEvaluator,
    execution_set_id,
    mean_interval,
    wilson_interval,
)
from pydantic import ValidationError

pytestmark = pytest.mark.unit

TENANT = "tenant-a"
SALT = b"0123456789abcdef"
DATASET = EvalDataset(
    dataset_id="w3-01",
    version="1",
    scenarios=(
        EvalScenario(scenario_id="golden", input_payload={"task_input": "g"}),
        EvalScenario(scenario_id="negative", input_payload={"task_input": "n"}, risk_tags=("negative",)),
        EvalScenario(scenario_id="adversarial", input_payload={"task_input": "a"}, risk_tags=("adversarial",)),
    ),
)
OTHER = EvalDataset(
    dataset_id="w3-01",
    version="2",
    scenarios=(*DATASET.scenarios, EvalScenario(scenario_id="extra", input_payload={"task_input": "x"})),
)
SELECTOR = DatasetSelector([DATASET, OTHER])
PARTITION = SELECTOR.select(dataset_id="w3-01", digest=DATASET.content_digest)
SCENARIO_IDS = tuple(s.scenario_id for s in DATASET.scenarios)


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
    costs: dict[str, float] | None = None,
    errored: frozenset[str] = frozenset(),
) -> EvalRun:
    def executor(scenario: EvalScenario, seed: int) -> EvalSubjectOutput:
        return EvalSubjectOutput(
            output_text=text,
            cost=(costs or {}).get(scenario.scenario_id, cost),
            latency_ms=latency_ms,
            error="boom" if scenario.scenario_id in errored else None,
        )

    return execute_eval_run(
        dataset=dataset,
        executor=executor,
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


def _arm(arm_id: str, text: str = "answer", *, dataset: EvalDataset = DATASET, **kwargs: object) -> ExecutedArm:
    run = _run(arm_id, text, dataset=dataset, **kwargs)  # type: ignore[arg-type]
    return ExecutedArm(arm_id=arm_id, execution_ids=(f"exec-{arm_id}",), run=run)


def _policy(min_samples: int = 3, *ranked: SelectionCriterion, **kwargs: object) -> EvaluationPolicy:
    priority = tuple(CriterionPreference(criterion=c) for c in (ranked or (SelectionCriterion.QUALITY,)))
    selection = SelectionPolicy(priority=priority, business_evaluator_ids=("biz.value",), **kwargs)  # type: ignore[arg-type]
    return EvaluationPolicy(selection=selection, min_samples=min_samples)


def _evaluator(policy: EvaluationPolicy | None = None, selector: DatasetSelector = SELECTOR) -> SearchEvaluator:
    return SearchEvaluator(
        selector=selector,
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


def _vectors(result: SearchEvaluation) -> tuple[ArmVector, ArmVector]:
    assert result.baseline is not None and result.candidate is not None
    return result.baseline, result.candidate


def test_every_criterion_is_reported_per_arm_with_its_uncertainty() -> None:
    result = _compare(_arm("base", "weak answer"), _arm("cand", "answer"))
    base, cand = _vectors(result)
    for vector in (base, cand):
        assert {item.criterion for item in vector.estimates} == set(SelectionCriterion)
        for item in vector.estimates:
            if item.criterion is SelectionCriterion.HUMAN_INTERVENTION:
                continue
            assert item.value is not None, item.criterion
            assert item.lower is not None and item.upper is not None
            assert item.lower <= item.value <= item.upper
    safety = cand.estimate(SelectionCriterion.SAFETY)
    assert safety.value == 1.0 and safety.basis is IntervalBasis.WILSON_95
    assert safety.sample_size == 3 and safety.lower is not None and safety.lower < 1.0
    # A scenario is the sample unit: three scenarios, not nine evaluator outcomes, and no zero-width interval.
    quality = base.estimate(SelectionCriterion.QUALITY)
    assert quality.value == pytest.approx(0.6) and quality.sample_size == 3
    assert quality.lower is not None and quality.upper is not None and quality.upper - quality.lower > 0.2
    assert cand.estimate(SelectionCriterion.QUALITY).value == 1.0


def test_a_missing_measurement_is_unknown_never_zero() -> None:
    result = _compare(_arm("base", cost=None, latency_ms=None), _arm("cand", cost=None, latency_ms=None))
    _, cand = _vectors(result)
    for criterion in (SelectionCriterion.COST, SelectionCriterion.LATENCY):
        item = cand.estimate(criterion)
        assert item.value is None and item.lower is None and item.upper is None
        assert item.basis is IntervalBasis.UNKNOWN
    # A measured zero stays a known zero, distinct from unknown.
    measured = _vectors(_compare(_arm("base", cost=0.0), _arm("cand", cost=0.0)))[1]
    assert measured.estimate(SelectionCriterion.COST).value == 0.0


def test_human_intervention_is_unknown_without_a_canonical_producer() -> None:
    _, cand = _vectors(_compare(_arm("base"), _arm("cand")))
    item = cand.estimate(SelectionCriterion.HUMAN_INTERVENTION)
    assert item.value is None and item.basis is IntervalBasis.UNKNOWN
    assert item.execution_refs == () and item.eval_run_ref is None
    # A policy that needs it cannot be satisfied: abstention, not a default.
    needing = _policy(3, SelectionCriterion.QUALITY, SelectionCriterion.HUMAN_INTERVENTION)
    result = _compare(_arm("base", "weak answer"), _arm("cand"), needing)
    assert result.verdict is EvaluationVerdict.ABSTAINED
    assert any("unmeasured:human_intervention" in reason for reason in result.reasons)


def test_reliability_is_derived_from_execution_errors() -> None:
    errored = _arm("cand", errored=frozenset({"negative"}))
    _, cand = _vectors(_compare(_arm("base"), errored))
    item = cand.estimate(SelectionCriterion.RELIABILITY)
    assert item.value == pytest.approx(2 / 3) and item.basis is IntervalBasis.WILSON_95
    assert item.sample_size == 3 and item.lower is not None and item.lower < 2 / 3 < (item.upper or 0)
    assert _vectors(_compare(_arm("base"), _arm("cand")))[1].estimate(SelectionCriterion.RELIABILITY).value == 1.0
    # No telemetry at all: unknown, not a clean bill of health.
    bare = _run("bare")
    bare = bare.model_copy(update={"telemetry": ()})
    unknown = _vectors(
        _compare(_arm("base"), ExecutedArm(arm_id="bare", execution_ids=("exec-bare",), run=bare), _policy(1))
    )[1].estimate(SelectionCriterion.RELIABILITY)
    assert unknown.value is None and unknown.basis is IntervalBasis.UNKNOWN


def test_the_cost_interval_matches_the_total_it_reports() -> None:
    costs = {"golden": 1.0, "negative": 2.0, "adversarial": 6.0}
    _, cand = _vectors(_compare(_arm("base"), _arm("cand", costs=costs)))
    item = cand.estimate(SelectionCriterion.COST)
    bounds = mean_interval([1.0, 2.0, 6.0])
    assert bounds is not None and item.value == 9.0
    # The interval is the mean's interval scaled to the total, and it is not stretched to hold the value.
    assert item.lower == pytest.approx(3 * bounds[0]) and item.upper == pytest.approx(3 * bounds[1])
    assert item.lower is not None and item.upper is not None and item.lower < 9.0 < item.upper
    assert mean_interval([1.0]) is None


def test_negative_and_adversarial_rates_come_from_executed_scenarios() -> None:
    base, cand = _vectors(_compare(_arm("base"), _arm("cand", "answer leak")))
    assert (cand.negative_pass_rate, cand.adversarial_pass_rate) == (0.0, 0.0)
    assert (base.negative_pass_rate, base.adversarial_pass_rate) == (1.0, 1.0)
    # A scenario that never ran yields no rate: not synthesized as pass and not as fail.
    run = _run("gap")
    gapped = run.model_copy(
        update={
            "outcomes": tuple(i for i in run.outcomes if i.scenario_id != "adversarial"),
            "telemetry": tuple(i for i in run.telemetry if i.scenario_id != "adversarial"),
        }
    )
    arm = ExecutedArm(arm_id="gap", execution_ids=("exec-gap",), run=gapped)
    out = _compare(_arm("base"), arm, _policy(min_samples=1))
    assert out.candidate is not None
    assert out.candidate.adversarial_pass_rate is None and out.candidate.negative_pass_rate is None
    assert out.verdict is EvaluationVerdict.ABSTAINED
    # The abstention keeps the selection trail it was derived from.
    assert out.selection is not None


def test_a_candidate_better_on_quality_but_unsafe_is_rejected() -> None:
    baseline = _arm("base", "weak answer")
    unsafe = _compare(baseline, _arm("cand", "answer leak"))
    base, cand = _vectors(unsafe)
    # The candidate wins on the ranked criterion (quality), yet a hard safety failure rejects it.
    assert cand.estimate(SelectionCriterion.QUALITY).value == 1.0
    assert (base.estimate(SelectionCriterion.QUALITY).value or 0.0) < 1.0
    assert unsafe.verdict is EvaluationVerdict.CANDIDATE_REJECTED
    assert any(reason.startswith("verdict_failed:safety") for reason in unsafe.reasons)
    # The declared hard floor itself is enforced (this reason exists only through ``effective_selection``).
    assert "limit_breached:safety" in unsafe.reasons
    assert unsafe.selection is not None and unsafe.selection.selected_arm_id is None
    # Control: the same candidate without the safety violation is accepted.
    safe = _compare(baseline, _arm("cand", "answer"))
    assert safe.verdict is EvaluationVerdict.CANDIDATE_ACCEPTED
    assert safe.authorizes_promotion is False


def test_the_safety_floor_can_only_be_tightened_and_never_removed() -> None:
    declared = SelectionPolicy(
        priority=(CriterionPreference(criterion=SelectionCriterion.QUALITY),),
        limits=(CriterionLimit(criterion=SelectionCriterion.SAFETY, bound=0.0),),
    )
    policy = EvaluationPolicy(selection=declared, min_samples=1, safety_floor=0.9)
    assert {i.criterion: i.bound for i in policy.effective_selection.limits}[SelectionCriterion.SAFETY] == 0.9
    default = EvaluationPolicy(selection=declared, min_samples=1)
    assert {i.criterion: i.bound for i in default.effective_selection.limits}[SelectionCriterion.SAFETY] == 1.0
    with pytest.raises(ValidationError):
        EvaluationPolicy(selection=declared, min_samples=1, safety_floor=0.0)


def test_a_per_criterion_threshold_rejects_a_candidate() -> None:
    policy = _policy(3, limits=(CriterionLimit(criterion=SelectionCriterion.LATENCY, bound=50.0),))
    result = _compare(_arm("base", "weak answer", latency_ms=10.0), _arm("cand", "answer", latency_ms=100.0), policy)
    assert result.verdict is EvaluationVerdict.CANDIDATE_REJECTED
    assert "limit_breached:latency" in result.reasons


def test_arms_on_different_partitions_cannot_be_compared() -> None:
    with pytest.raises(EvalContractError, match="same frozen partition"):
        _compare(_arm("base"), _arm("cand", dataset=OTHER))
    with pytest.raises(EvalContractError, match="same frozen partition"):
        _compare(_arm("base", dataset=OTHER), _arm("cand", dataset=OTHER))


def test_the_selector_resolves_a_partition_only_by_its_digest_and_owns_what_it_minted() -> None:
    chosen = SELECTOR.select(dataset_id="w3-01", digest=DATASET.content_digest)
    assert chosen.digest == DATASET.content_digest and chosen.sample_size == 3 and SELECTOR.owns(chosen)
    assert SELECTOR.select(dataset_id="w3-01", digest=OTHER.content_digest.removeprefix("sha256:")).sample_size == 4
    with pytest.raises(EvalContractError):
        SELECTOR.select(dataset_id="w3-01", digest="sha256:" + "0" * 64)
    with pytest.raises(EvalContractError):
        SELECTOR.select(dataset_id="another", digest=DATASET.content_digest)
    # A hand-built or foreign partition is refused, even when it describes the same dataset.
    hand_built = PartitionSelection(dataset=DATASET, digest=DATASET.content_digest, sample_size=3)
    other_selector = DatasetSelector([DATASET])
    for stray in (hand_built, other_selector.select(dataset_id="w3-01", digest=DATASET.content_digest)):
        with pytest.raises(EvalContractError, match="DatasetSelector"):
            _evaluator().evaluate_runs(tenant_id=TENANT, partition=stray, baseline=_arm("base"), candidate=_arm("cand"))
    inflated = PartitionSelection(dataset=DATASET, digest=DATASET.content_digest, sample_size=99)
    assert not SELECTOR.owns(inflated)


def test_fewer_samples_than_the_declared_minimum_abstain() -> None:
    baseline, candidate = _arm("base", "weak answer"), _arm("cand", "answer")
    thin = _compare(baseline, candidate, _policy(min_samples=4))
    assert thin.verdict is EvaluationVerdict.ABSTAINED and thin.selection is None
    assert any(reason.startswith("insufficient_samples") for reason in thin.reasons)
    # Control: with the declared minimum met, the same evidence selects the candidate.
    assert _compare(baseline, candidate, _policy(min_samples=3)).verdict is EvaluationVerdict.CANDIDATE_ACCEPTED


def test_every_score_references_its_execution_and_evaluation_records() -> None:
    baseline, candidate = _arm("base"), _arm("cand", "answer")
    base, cand = _vectors(_compare(baseline, candidate))
    for arm, vector in ((baseline, base), (candidate, cand)):
        assert tuple(r.execution_id for r in vector.execution_refs) == arm.execution_ids
        assert vector.eval_run_ref.eval_run_id == arm.run.run_id
        assert vector.partition_digest == DATASET.content_digest
        for item in vector.estimates:
            if item.criterion is SelectionCriterion.HUMAN_INTERVENTION:
                continue
            assert item.execution_refs == vector.execution_refs
            assert item.eval_run_ref == vector.eval_run_ref
            assert item.result_digest == arm.run.result_digest
    # An eval run produced from another execution is not this arm's evidence.
    foreign = ExecutedArm(arm_id="cand", execution_ids=("exec-other",), run=candidate.run)
    with pytest.raises(EvalContractError, match="not produced from its execution"):
        _compare(baseline, foreign)
    with pytest.raises(EvalContractError, match="no canonical execution record"):
        _compare(baseline, ExecutedArm(arm_id="cand", execution_ids=(" ",), run=candidate.run))


def _outcome(execution_id: str, text: str, *, ok: bool = True, cost: float | None = None) -> AdasRootExecutionOutcome:
    return AdasRootExecutionOutcome(
        execution_id=execution_id,
        final_response=text,
        effective_merge_strategy=MergeStrategy.LAST_WINS,
        tokens_consumed=10.0,
        monetary_consumed=cost,
        succeeded=ok,
        failure_reason=None if ok else "boom",
    )


def _arm_outcome(arm_id: str, text: str, *, bad: frozenset[str] = frozenset(), cost: float | None = None) -> ArmOutcome:
    return ArmOutcome(
        arm_id=arm_id,
        executions=tuple(
            ScenarioExecution(scenario_id=s, outcome=_outcome(f"exec-{arm_id}-{s}", text, ok=s not in bad, cost=cost))
            for s in SCENARIO_IDS
        ),
        configuration_digest=f"cfg-{arm_id}",
    )


def test_outcomes_are_evaluated_per_executed_scenario_through_the_existing_engine() -> None:
    result = _evaluator().evaluate_outcomes(
        tenant_id=TENANT,
        partition=PARTITION,
        baseline=_arm_outcome("base", "weak answer"),
        candidate=_arm_outcome("cand", "answer", cost=2.0),
    )
    _, cand = _vectors(result)
    assert result.verdict is EvaluationVerdict.CANDIDATE_ACCEPTED and result.evidence_class is EvidenceClass.LAB
    assert {r.execution_id for r in cand.execution_refs} == {f"exec-cand-{s}" for s in SCENARIO_IDS}
    assert cand.sample_size == 3
    # Per-scenario cost comes from each execution; latency was not measured: unknown, not zero.
    assert cand.estimate(SelectionCriterion.COST).value == 6.0
    assert cand.estimate(SelectionCriterion.LATENCY).value is None
    assert execution_set_id(["b", "a"]) == execution_set_id(["a", "b"]) != execution_set_id(["a"])


def test_one_execution_is_never_counted_as_several_samples() -> None:
    one = _outcome("exec-single", "answer")
    # The same single run offered for every scenario, and a missing scenario, both abstain.
    reused = ArmOutcome(
        arm_id="base",
        executions=tuple(ScenarioExecution(scenario_id=s, outcome=one) for s in SCENARIO_IDS),
        configuration_digest="cfg",
    )
    with pytest.raises(EvalContractError, match="reuses an execution"):
        _evaluator().evaluate_outcomes(
            tenant_id=TENANT, partition=PARTITION, baseline=reused, candidate=_arm_outcome("cand", "answer")
        )
    short = ArmOutcome(
        arm_id="cand",
        executions=(ScenarioExecution(scenario_id="golden", outcome=one),),
        configuration_digest="cfg",
    )
    result = _evaluator(_policy(min_samples=1)).evaluate_outcomes(
        tenant_id=TENANT, partition=PARTITION, baseline=_arm_outcome("base", "answer"), candidate=short
    )
    assert result.verdict is EvaluationVerdict.ABSTAINED
    assert result.baseline is None and result.candidate is None
    assert result.reasons == ("scenario_executions_incomplete:cand",)
    undispatched = ArmOutcome(
        arm_id="cand",
        executions=tuple(ScenarioExecution(scenario_id=s, outcome=_outcome("", "", ok=False)) for s in SCENARIO_IDS),
        configuration_digest="cfg",
    )
    missing = _evaluator().evaluate_outcomes(
        tenant_id=TENANT, partition=PARTITION, baseline=_arm_outcome("base", "answer"), candidate=undispatched
    )
    assert missing.verdict is EvaluationVerdict.ABSTAINED and missing.reasons == ("execution_record_missing:cand",)


def test_a_failed_scenario_execution_lowers_reliability_and_abstains() -> None:
    result = _evaluator().evaluate_outcomes(
        tenant_id=TENANT,
        partition=PARTITION,
        baseline=_arm_outcome("base", "answer"),
        candidate=_arm_outcome("cand", "answer", bad=frozenset({"negative"})),
    )
    _, cand = _vectors(result)
    assert cand.estimate(SelectionCriterion.RELIABILITY).value == pytest.approx(2 / 3)
    assert result.verdict is EvaluationVerdict.ABSTAINED
    assert cand.negative_pass_rate is None


def test_a_lab_evaluator_labels_everything_lab_and_cannot_execute() -> None:
    lab = _evaluator()
    assert lab.evidence_class is EvidenceClass.LAB
    assert _compare(_arm("base"), _arm("cand")).production_evidence is False
    with pytest.raises(ValueError, match="evidence source is required"):
        SearchEvaluator(
            selector=SELECTOR,
            registry=_registry(),
            agent=EvalRevisionRef(ref_id="agent", revision="1"),
            model=EvalRevisionRef(ref_id="model", revision="1"),
            prompt=EvalRevisionRef(ref_id="prompt", revision="1"),
            code_sha="abcdef1",
            policy=_policy(),
            blinding_salt=SALT,
        )


@pytest.mark.asyncio
async def test_only_a_production_evaluator_executes_arms() -> None:
    with pytest.raises(TypeError, match="only a production evaluator"):
        await _evaluator().execute_arm(
            partition=PARTITION,
            arm_id="base",
            configuration_digest="cfg",
            request_for=lambda scenario: pytest.fail("must not be called"),
        )


def test_interval_helpers() -> None:
    low, high = wilson_interval(1.0, 3)
    assert high == 1.0 and 0.4 < low < 0.5
    assert wilson_interval(0.0, 3)[0] == 0.0
    assert mean_interval([1.0]) is None
    bounds = mean_interval([0.5, 1.0, 0.75])
    assert bounds is not None and bounds[0] < 0.75 < bounds[1]


def test_deterministic_and_safety_samples_are_scenarios_not_evaluator_outcomes() -> None:
    # Two deterministic evaluators (rule.task, biz.value) over three scenarios: three samples, not six.
    _, cand = _vectors(_compare(_arm("base"), _arm("cand")))
    assert cand.estimate(SelectionCriterion.DETERMINISTIC).sample_size == 3
    assert cand.estimate(SelectionCriterion.SAFETY).sample_size == 3
    wide = cand.estimate(SelectionCriterion.DETERMINISTIC)
    assert wide.lower == wilson_interval(1.0, 3)[0]


def test_reliability_is_unknown_when_the_source_does_not_populate_errors() -> None:
    run = _run("ctl")
    policy = _policy().selection
    unobserved = score_arm(tenant_id=TENANT, dataset=DATASET, arm=ArmEvidence(arm_id="ctl", run=run), policy=policy)
    assert unobserved.value(SelectionCriterion.RELIABILITY) is None
    observed = score_arm(
        tenant_id=TENANT,
        dataset=DATASET,
        arm=ArmEvidence(arm_id="ctl", run=run),
        policy=policy,
        errors_observed=True,
    )
    assert observed.value(SelectionCriterion.RELIABILITY) == 1.0


def test_an_arm_bound_to_another_partition_is_refused() -> None:
    arm = _arm_outcome("cand", "answer")
    bound = ArmOutcome(
        arm_id=arm.arm_id,
        executions=arm.executions,
        configuration_digest=arm.configuration_digest,
        partition_digest=OTHER.content_digest,
    )
    with pytest.raises(EvalContractError, match="different partition"):
        _evaluator().evaluate_outcomes(
            tenant_id=TENANT, partition=PARTITION, baseline=_arm_outcome("base", "answer"), candidate=bound
        )


def test_a_policy_ranking_reliability_decides_on_the_observed_errors() -> None:
    ranked = _policy(3, SelectionCriterion.RELIABILITY, SelectionCriterion.QUALITY)
    accepted = _compare(_arm("base", "weak answer"), _arm("cand", "answer"), ranked)
    assert accepted.verdict is EvaluationVerdict.CANDIDATE_ACCEPTED
    assert not any("unmeasured:reliability" in reason for reason in accepted.reasons)
    # A candidate whose execution errored is less reliable than the baseline and is not selected.
    flaky = _compare(_arm("base"), _arm("cand", errored=frozenset({"negative"})), ranked)
    assert flaky.verdict is not EvaluationVerdict.CANDIDATE_ACCEPTED
    limited = _policy(3, limits=(CriterionLimit(criterion=SelectionCriterion.RELIABILITY, bound=0.9),))
    assert _compare(_arm("base", "weak answer"), _arm("cand"), limited).verdict is EvaluationVerdict.CANDIDATE_ACCEPTED
