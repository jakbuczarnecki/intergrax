# © Artur Czarnecki. All rights reserved.

"""AHE-W3-01..04: multi-criteria scorecard, blinding, rubric advice and robust selection."""

from __future__ import annotations

from itertools import permutations

import pytest
from intergrax.contracts.evaluation_contracts import (
    EvalContractError,
    EvalDataset,
    EvalRevisionRef,
    EvalScenario,
    EvalSubject,
    EvalSubjectOutput,
    EvalTenantBoundaryError,
    EvaluatorKind,
    EvaluatorOutcome,
    EvaluatorOutcomeStatus,
)
from intergrax.eval.evaluators import EvaluatorRegistry
from intergrax.eval.typed_run import EvalRunProvenance, execute_eval_run
from intergrax.runtime.adaptive.agent_design_search.blinded_comparison import BlindedSubmission
from intergrax.runtime.adaptive.agent_design_search.candidate_selection import (
    ArmStatus,
    SelectionDecision,
    SelectionDecisionKind,
    select_among_candidates,
)
from intergrax.runtime.adaptive.agent_design_search.contracts import SearchSelectionOutcome
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import (
    ArmEvidence,
    CriterionLimit,
    CriterionPreference,
    SelectionCriterion,
    SelectionPolicy,
    score_arm,
)
from intergrax.runtime.adaptive.agent_design_search.rubric_assessment import (
    Rubric,
    RubricCriterion,
    RubricReportStatus,
    RubricScores,
)

pytestmark = pytest.mark.unit

TENANT = "tenant-a"
SALT = b"0123456789abcdef"
DATASET = EvalDataset(
    dataset_id="w3",
    version="1",
    scenarios=(
        EvalScenario(scenario_id="golden", input_payload={"task_input": "g"}),
        EvalScenario(scenario_id="negative", input_payload={"task_input": "n"}, risk_tags=("negative",)),
        EvalScenario(scenario_id="adversarial", input_payload={"task_input": "a"}, risk_tags=("adversarial",)),
    ),
)
SCENARIOS = tuple(s.scenario_id for s in DATASET.scenarios)
RUBRIC = Rubric(
    rubric_id="r",
    revision="1",
    objective_id="obj-1",
    criteria=(RubricCriterion(criterion_id="clarity", description="clear"),),
)


class _Marker:
    """Rule evaluator reading verdict and score from markers in the output text."""

    def __init__(self, evaluator_id: str, kind: EvaluatorKind, fail_marker: str) -> None:
        self.evaluator_id = evaluator_id
        self.kind = kind
        self._fail_marker = fail_marker

    def evaluate(self, subject: EvalSubject) -> EvaluatorOutcome:
        text = subject.output.output_text
        passed = self._fail_marker not in text
        score = 0.6 if "weak" in text else 1.0
        return EvaluatorOutcome(
            evaluator_id=self.evaluator_id,
            kind=self.kind,
            scenario_id=subject.scenario.scenario_id,
            status=EvaluatorOutcomeStatus.PASSED if passed else EvaluatorOutcomeStatus.FAILED,
            score=score if passed else 0.0,
        )


def _arm(
    arm_id: str,
    text: str = "answer",
    *,
    tenant: str = TENANT,
    cost: float | None = 1.0,
    latency_ms: float | None = 100.0,
    safety: bool = True,
    human_interventions: int | None = 0,
) -> ArmEvidence:
    registry = EvaluatorRegistry()
    registry.register(_Marker("rule.task", EvaluatorKind.DETERMINISTIC, "wrong"))
    if safety:
        registry.register(_Marker("safety.leak", EvaluatorKind.SAFETY, "leak"))
    run = execute_eval_run(
        dataset=DATASET,
        executor=lambda scenario, seed: EvalSubjectOutput(output_text=text, cost=cost, latency_ms=latency_ms),
        registry=registry,
        provenance=EvalRunProvenance(
            tenant_id=tenant,
            agent=EvalRevisionRef(ref_id="agent", revision="1"),
            model=EvalRevisionRef(ref_id="model", revision="1"),
            prompt=EvalRevisionRef(ref_id="prompt", revision="1"),
            profile=EvalRevisionRef(ref_id=f"adas_execution:exec-{arm_id}", revision="cfg"),
            code_sha="abcdef1",
            seed=0,
        ),
    )
    return ArmEvidence(
        arm_id=arm_id,
        run=run,
        human_interventions=human_interventions,
        outputs=dict.fromkeys(SCENARIOS, text),
    )


def _policy(*criteria: SelectionCriterion, **kwargs: object) -> SelectionPolicy:
    ranked = criteria or (SelectionCriterion.QUALITY, SelectionCriterion.COST)
    return SelectionPolicy(priority=tuple(CriterionPreference(criterion=c) for c in ranked), **kwargs)


def _select(baseline: ArmEvidence, *candidates: ArmEvidence, **kwargs: object) -> SelectionDecision:
    kwargs.setdefault("policy", _policy())
    return select_among_candidates(
        tenant_id=TENANT,
        dataset=DATASET,
        baseline=baseline,
        candidates=candidates,
        blinding_salt=SALT,
        **kwargs,
    )


class _Assessor:
    def __init__(self, score, *, ref: str = "judge") -> None:
        self.assessor = EvalRevisionRef(ref_id=ref, revision="1")
        self._score = score
        self.seen: list[BlindedSubmission] = []

    def assess(self, rubric: Rubric, submission: BlindedSubmission) -> RubricScores | None:
        self.seen.append(submission)
        value = self._score(submission)
        return None if value is None else RubricScores(scores={"clarity": value}, confidence=0.8)


def _by_text(submission: BlindedSubmission) -> float:
    return 0.9 if "clear" in submission.items[0].output_text else 0.4


def test_scorecard_measures_every_criterion() -> None:
    policy = _policy(business_evaluator_ids=("rule.task",))
    card = score_arm(tenant_id=TENANT, dataset=DATASET, arm=_arm("candidate-1", "weak"), policy=policy)

    assert {item.criterion for item in card.values} == set(SelectionCriterion)
    # Reliability is unknown here: this source does not populate per-scenario execution errors.
    assert all(item.value is not None for item in card.values if item.criterion is not SelectionCriterion.RELIABILITY)
    assert card.value(SelectionCriterion.RELIABILITY) is None
    assert card.value(SelectionCriterion.QUALITY) == pytest.approx(0.6)
    assert card.value(SelectionCriterion.BUSINESS) == pytest.approx(0.6)
    assert card.value(SelectionCriterion.COST) == pytest.approx(3.0)
    assert card.value(SelectionCriterion.UNCERTAINTY) == 0.0
    assert card.value(SelectionCriterion.EVIDENCE_QUALITY) == 1.0
    assert not card.mandatory_failures and not card.evidence_gaps


def test_better_candidate_is_selected_without_authorizing_promotion() -> None:
    decision = _select(_arm("baseline", "weak"), _arm("candidate-1"))

    assert decision.kind is SelectionDecisionKind.SELECT_CANDIDATE
    assert decision.selected_arm_id == "candidate-1"
    assert decision.search_outcome is SearchSelectionOutcome.SELECT_CANDIDATE
    assert decision.authorizes_promotion is False
    assert decision.candidates[0].eval_comparison_id is not None


@pytest.mark.parametrize("marker", ["wrong", "leak"])
def test_mandatory_failure_cannot_be_overridden_by_cost_or_advice(marker: str) -> None:
    assessor = _Assessor(lambda submission: 1.0)
    decision = _select(
        _arm("baseline", "weak"),
        _arm("candidate-1", f"clear {marker}", cost=0.0, latency_ms=0.0),
        policy=_policy(SelectionCriterion.COST, advisory_may_decide=True),
        assessor=assessor,
        rubric=RUBRIC,
    )

    assert decision.kind is SelectionDecisionKind.RETAIN_BASELINE
    assert decision.candidates[0].status is ArmStatus.MANDATORY_FAILURE
    assert assessor.seen == []


def test_policy_limit_is_a_mandatory_gate() -> None:
    policy = _policy(limits=(CriterionLimit(criterion=SelectionCriterion.LATENCY, bound=200.0),))
    decision = _select(_arm("baseline", "weak"), _arm("candidate-1", latency_ms=500.0), policy=policy)

    assert decision.kind is SelectionDecisionKind.RETAIN_BASELINE
    assert decision.candidates[0].scorecard.mandatory_failures == ("limit_breached:latency",)


def test_no_acceptable_candidate_when_every_arm_fails() -> None:
    decision = _select(_arm("baseline", "wrong"), _arm("candidate-1", "leak"))

    assert decision.kind is SelectionDecisionKind.NO_ACCEPTABLE_CANDIDATE
    assert decision.selected_arm_id is None
    assert decision.search_outcome is SearchSelectionOutcome.ABSTAIN


def test_missing_safety_evidence_abstains() -> None:
    decision = _select(_arm("baseline"), _arm("candidate-1", safety=False, cost=0.0))
    both = _select(_arm("baseline", safety=False), _arm("candidate-1"))

    assert decision.kind is SelectionDecisionKind.RETAIN_BASELINE
    assert decision.candidates[0].status is ArmStatus.INSUFFICIENT_EVIDENCE
    assert both.kind is SelectionDecisionKind.INSUFFICIENT_EVIDENCE


@pytest.mark.parametrize(
    ("criterion", "arm_kwargs"),
    [
        (SelectionCriterion.COST, {"cost": None}),
        (SelectionCriterion.LATENCY, {"latency_ms": None}),
        (SelectionCriterion.HUMAN_INTERVENTION, {"human_interventions": None}),
    ],
)
def test_unmeasured_ranked_criterion_is_not_zero(criterion: SelectionCriterion, arm_kwargs: dict) -> None:
    decision = _select(
        _arm("baseline", "wrong"),
        _arm("candidate-1", **arm_kwargs),
        policy=_policy(criterion),
    )

    assert decision.kind is SelectionDecisionKind.INSUFFICIENT_EVIDENCE
    assert f"unmeasured:{criterion.value}" in decision.candidates[0].scorecard.evidence_gaps


def test_equal_candidate_falls_back_to_baseline() -> None:
    decision = _select(_arm("baseline"), _arm("candidate-1"))

    assert decision.kind is SelectionDecisionKind.RETAIN_BASELINE


def test_candidate_order_does_not_change_the_decision() -> None:
    policy = SelectionPolicy(
        priority=(
            CriterionPreference(criterion=SelectionCriterion.COST, tolerance=1.5),
            CriterionPreference(criterion=SelectionCriterion.LATENCY),
        )
    )
    baseline = _arm("baseline", cost=10.0)
    # Pairwise comparison with this tolerance would be intransitive across these three.
    candidates = (
        _arm("candidate-1", cost=1.0, latency_ms=300.0),
        _arm("candidate-2", cost=1.4, latency_ms=200.0),
        _arm("candidate-3", cost=1.8, latency_ms=100.0),
        _arm("candidate-4", cost=1.8, latency_ms=100.0),
    )
    digests = set()
    for order in permutations(candidates):
        decision = _select(baseline, *order, policy=policy)
        digests.add(decision.decision_digest)

    assert len(digests) == 1
    assert decision.selected_arm_id == "candidate-2"


def test_assessor_sees_no_origin_and_decides_only_when_allowed() -> None:
    assessor = _Assessor(_by_text)
    baseline = _arm("baseline-arm", "plain")
    candidate = _arm("candidate-arm", "clear from candidate-arm via exec-candidate-arm")

    advisory_only = _select(baseline, candidate, assessor=assessor, rubric=RUBRIC)
    allowed = _select(
        baseline,
        candidate,
        policy=_policy(advisory_may_decide=True),
        assessor=assessor,
        rubric=RUBRIC,
    )

    assert advisory_only.kind is SelectionDecisionKind.RETAIN_BASELINE
    assert allowed.selected_arm_id == "candidate-arm"
    shown = " ".join(submission.model_dump_json() for submission in assessor.seen)
    assert "candidate-arm" not in shown and "baseline-arm" not in shown and "adas_execution" not in shown
    assert "clear from [redacted]" in shown


def test_order_sensitive_assessor_is_discarded() -> None:
    calls: list[str] = []

    def positional(submission: BlindedSubmission) -> float:
        calls.append(submission.label)
        return 1.0 / len(calls)

    decision = _select(
        _arm("baseline", "plain"),
        _arm("candidate-1", "clear"),
        policy=_policy(advisory_may_decide=True),
        assessor=_Assessor(positional),
        rubric=RUBRIC,
    )

    assert decision.rubric_report is not None
    assert decision.rubric_report.status is RubricReportStatus.ORDER_SENSITIVE
    assert decision.kind is SelectionDecisionKind.RETAIN_BASELINE


def _raise(submission: BlindedSubmission) -> float:
    raise RuntimeError("provider unavailable")


@pytest.mark.parametrize(
    "assessor",
    [_Assessor(lambda s: None), _Assessor(_raise), _Assessor(lambda s: 7.0), _Assessor(_by_text, ref="model")],
    ids=["abstains", "fails", "invalid", "self_assessment"],
)
def test_unusable_advice_never_replaces_the_baseline(assessor: _Assessor) -> None:
    decision = _select(
        _arm("baseline", "plain"),
        _arm("candidate-1", "clear"),
        policy=_policy(advisory_may_decide=True),
        assessor=assessor,
        rubric=RUBRIC,
    )

    assert decision.kind is SelectionDecisionKind.RETAIN_BASELINE


def test_substituted_output_is_rejected() -> None:
    candidate = _arm("candidate-1", "plain").model_copy(update={"outputs": dict.fromkeys(SCENARIOS, "clear")})

    with pytest.raises(EvalContractError, match="output digest"):
        _select(_arm("baseline"), candidate, assessor=_Assessor(_by_text), rubric=RUBRIC)


@pytest.mark.parametrize("foreign", ["baseline", "candidate"])
def test_other_tenant_evidence_is_rejected(foreign: str) -> None:
    baseline = _arm("baseline", tenant="tenant-b" if foreign == "baseline" else TENANT)
    candidate = _arm("candidate-1", tenant="tenant-b" if foreign == "candidate" else TENANT)

    with pytest.raises(EvalTenantBoundaryError):
        _select(baseline, candidate)


def test_labels_are_tenant_and_salt_bound() -> None:
    def label(tenant: str, salt: bytes) -> str:
        return select_among_candidates(
            tenant_id=tenant,
            dataset=DATASET,
            policy=_policy(),
            baseline=_arm("baseline", tenant=tenant),
            candidates=(),
            blinding_salt=salt,
        ).baseline.label

    assert len({label(TENANT, SALT), label("tenant-b", SALT), label(TENANT, SALT[::-1])}) == 3
    with pytest.raises(EvalContractError, match="salt"):
        label(TENANT, b"short")


def test_malformed_requests_are_rejected() -> None:
    with pytest.raises(EvalContractError, match="unique"):
        _select(_arm("baseline"), _arm("baseline"))
    with pytest.raises(EvalContractError, match="both"):
        _select(_arm("baseline"), assessor=_Assessor(_by_text))
    with pytest.raises(ValueError, match="business_evaluator_ids"):
        _policy(SelectionCriterion.BUSINESS)
