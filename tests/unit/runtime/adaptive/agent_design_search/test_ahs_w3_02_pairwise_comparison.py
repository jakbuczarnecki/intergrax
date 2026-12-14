# © Artur Czarnecki. All rights reserved.

"""AHS-W3-02: blinded pairwise comparison, position swap, uncertainty and abstention."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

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
from intergrax.eval.evaluators import EvaluatorRegistry
from intergrax.eval.typed_run import EvalRunProvenance, execute_eval_run
from intergrax.runtime.adaptive.agent_design_search.blinded_comparison import BlindedSubmission, blind_submission
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import ArmEvidence
from intergrax.runtime.adaptive.agent_design_search.pairwise_comparison import (
    PairwiseOutcome,
    compare_blinded_pair,
)
from intergrax.runtime.adaptive.agent_design_search.rubric_assessment import (
    Rubric,
    RubricAssessorPort,
    RubricCriterion,
    RubricScores,
)

pytestmark = pytest.mark.unit

TENANT = "tenant-a"
SALT = b"0123456789abcdef"
DATASET = EvalDataset(
    dataset_id="w3-02",
    version="1",
    scenarios=(EvalScenario(scenario_id="s1", input_payload={"task_input": "q"}),),
)
RUBRIC = Rubric(rubric_id="r", revision="1", criteria=(RubricCriterion(criterion_id="clarity", description="clear"),))
ALLOWED_KEYS = {"tenant_id", "label", "items", "scenario_id", "input_payload", "expected", "output_text", "task_input"}


class _Pass:
    evaluator_id = "rule.task"
    kind = EvaluatorKind.DETERMINISTIC

    def evaluate(self, subject: EvalSubject) -> EvaluatorOutcome:
        return EvaluatorOutcome(
            evaluator_id=self.evaluator_id,
            kind=self.kind,
            scenario_id=subject.scenario.scenario_id,
            status=EvaluatorOutcomeStatus.PASSED,
            score=1.0,
        )


def _arm(arm_id: str, text: str) -> ArmEvidence:
    registry = EvaluatorRegistry()
    registry.register(_Pass())
    run = execute_eval_run(
        dataset=DATASET,
        executor=lambda scenario, seed: EvalSubjectOutput(output_text=text),
        registry=registry,
        provenance=EvalRunProvenance(
            tenant_id=TENANT,
            agent=EvalRevisionRef(ref_id="agent", revision="1"),
            model=EvalRevisionRef(ref_id="model", revision="1"),
            prompt=EvalRevisionRef(ref_id="prompt", revision="1"),
            profile=EvalRevisionRef(ref_id=f"adas_execution:exec-{arm_id}", revision="cfg-revision-9"),
            code_sha="abcdef1",
            seed=0,
        ),
    )
    return ArmEvidence(arm_id=arm_id, run=run, outputs={"s1": text})


class _Judge:
    """Deterministic judge; matches RubricAssessorPort."""

    def __init__(self, score: Callable[[int, BlindedSubmission], float | None]) -> None:
        self.assessor = EvalRevisionRef(ref_id="judge", revision="1")
        self._score = score
        self.calls: list[tuple[Rubric, BlindedSubmission]] = []

    def assess(self, rubric: Rubric, submission: BlindedSubmission) -> RubricScores | None:
        index = len(self.calls)
        self.calls.append((rubric, submission))
        value = self._score(index, submission)
        return None if value is None else RubricScores(scores={"clarity": value})


class _Raising:
    def __init__(self, *, after: int = 0) -> None:
        self.assessor = EvalRevisionRef(ref_id="judge", revision="1")
        self._after = after
        self.count = 0

    def assess(self, rubric: Rubric, submission: BlindedSubmission) -> RubricScores | None:
        self.count += 1
        if self.count > self._after:
            raise TimeoutError("judge unavailable")
        return RubricScores(scores={"clarity": 0.5})


def _pair() -> tuple[BlindedSubmission, BlindedSubmission]:
    subs = [
        blind_submission(salt=SALT, tenant_id=TENANT, dataset=DATASET, arm=_arm(arm_id, text))
        for arm_id, text in (("baseline-arm-1", "clear answer from baseline-arm-1"), ("candidate-arm-2", "weak"))
    ]
    assert subs[0] is not None and subs[1] is not None
    return subs[0], subs[1]


def _clear(index: int, submission: BlindedSubmission) -> float:
    return 0.9 if "clear" in submission.items[0].output_text else 0.3


def _walk(node: Any, keys: set[str], strings: list[str]) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            keys.add(str(key))
            _walk(value, keys, strings)
    elif isinstance(node, (list, tuple)):
        for value in node:
            _walk(value, keys, strings)
    elif isinstance(node, str):
        strings.append(node)


def test_judge_fake_satisfies_the_assessor_protocol() -> None:
    assert isinstance(_Judge(_clear), RubricAssessorPort)


def test_comparator_input_has_no_arm_identity_or_configuration() -> None:
    left, right = _pair()
    judge = _Judge(_clear)
    compare_blinded_pair(port=judge, rubric=RUBRIC, left=left, right=right)

    assert judge.calls
    forbidden = ("baseline-arm-1", "candidate-arm-2", "adas_execution", "exec-", "cfg-revision-9", "agent", "model")
    for _rubric, submission in judge.calls:
        keys: set[str] = set()
        strings: list[str] = []
        _walk(submission.model_dump(mode="json"), keys, strings)
        assert keys <= ALLOWED_KEYS
        joined = " ".join(strings)
        for token in forbidden:
            assert token not in joined
        assert submission.label.startswith("option-")


def test_position_swap_runs_both_orders_and_agreeing_orders_win() -> None:
    left, right = _pair()
    judge = _Judge(_clear)
    verdict = compare_blinded_pair(port=judge, rubric=RUBRIC, left=left, right=right)

    order_labels = [(item.first_label, item.second_label) for item in verdict.orders]
    assert len(order_labels) == 2
    assert order_labels[0] == order_labels[1][::-1]
    assert [s.label for _, s in judge.calls] == [order_labels[0][0], order_labels[0][1], *order_labels[1]]
    winner = left if "clear" in left.items[0].output_text else right
    assert verdict.outcome is PairwiseOutcome.WIN
    assert verdict.winner_label == winner.label
    assert verdict.agreement == 1.0
    assert verdict.uncertainty == 0.0


def test_order_disagreement_is_reported_as_uncertainty_not_a_win() -> None:
    left, right = _pair()
    # Position-biased judge: whatever is shown first in a pair scores higher.
    verdict = compare_blinded_pair(
        port=_Judge(lambda index, _s: 0.9 if index % 2 == 0 else 0.2), rubric=RUBRIC, left=left, right=right
    )

    assert verdict.outcome is PairwiseOutcome.UNCERTAIN
    assert verdict.winner_label is None
    assert verdict.agreement == 0.5
    assert verdict.uncertainty == 0.5


def test_equal_scores_are_a_tie_with_full_agreement() -> None:
    left, right = _pair()
    verdict = compare_blinded_pair(port=_Judge(lambda i, s: 0.5), rubric=RUBRIC, left=left, right=right)

    assert verdict.outcome is PairwiseOutcome.TIE
    assert verdict.winner_label is None
    assert verdict.agreement == 1.0


@pytest.mark.parametrize(
    "port",
    [
        _Raising(),
        _Raising(after=2),  # the swapped order fails
        _Judge(lambda i, s: None),
        _Judge(lambda i, s: None if i == 3 else 0.9),
        _Judge(lambda i, s: 1.5),  # invalid answer
    ],
)
def test_judge_outage_is_abstention_never_a_default_win(port: RubricAssessorPort) -> None:
    left, right = _pair()
    verdict = compare_blinded_pair(port=port, rubric=RUBRIC, left=left, right=right)

    assert verdict.outcome is PairwiseOutcome.ABSTAINED
    assert verdict.winner_label is None
    assert verdict.abstention_reason
    # Nothing was measured, so no agreement or uncertainty figure is invented.
    assert verdict.agreement is None
    assert verdict.uncertainty is None


def test_a_comparison_needs_one_tenant_and_two_labels() -> None:
    left, right = _pair()
    with pytest.raises(EvalContractError):
        compare_blinded_pair(port=_Judge(_clear), rubric=RUBRIC, left=left, right=left)
    other = right.model_copy(update={"tenant_id": "tenant-b"})
    with pytest.raises(EvalContractError):
        compare_blinded_pair(port=_Judge(_clear), rubric=RUBRIC, left=left, right=other)


def test_verdict_does_not_depend_on_argument_order() -> None:
    left, right = _pair()
    one = compare_blinded_pair(port=_Judge(_clear), rubric=RUBRIC, left=left, right=right)
    two = compare_blinded_pair(port=_Judge(_clear), rubric=RUBRIC, left=right, right=left)
    assert one == two
