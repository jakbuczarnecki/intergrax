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
from intergrax.runtime.adaptive.agent_design_search.blinded_comparison import (
    BlindedSubmission,
    blind_pair,
    blind_submission,
)
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import ArmEvidence
from intergrax.runtime.adaptive.agent_design_search.pairwise_comparison import (
    JudgeCallRecord,
    PairwiseAnswer,
    PairwiseAssessorPort,
    PairwiseOutcome,
    PairwisePreference,
    PairwiseVerdict,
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
RUBRIC = Rubric(
    rubric_id="r",
    revision="1",
    objective_id="obj-1",
    criteria=(RubricCriterion(criterion_id="clarity", description="clear"),),
)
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
            agent=EvalRevisionRef(ref_id="agent-ref-x", revision="1"),
            model=EvalRevisionRef(ref_id="model-name-z", revision="route-provider-7"),
            prompt=EvalRevisionRef(ref_id="prompt-ref-y", revision="1"),
            profile=EvalRevisionRef(ref_id=f"adas_execution:exec-{arm_id}", revision="cfg-revision-9"),
            code_sha="abcdef1",
            seed=0,
        ),
    )
    return ArmEvidence(arm_id=arm_id, run=run, outputs={"s1": text})


class _Judge:
    """Deterministic stateless pairwise judge; matches PairwiseAssessorPort."""

    def __init__(self, decide: Callable[[BlindedSubmission, BlindedSubmission], PairwisePreference | None]) -> None:
        self.assessor = EvalRevisionRef(ref_id="judge", revision="1")
        self._decide = decide
        self.calls: list[tuple[Rubric, BlindedSubmission, BlindedSubmission]] = []

    def assess(self, rubric: Rubric, submission: BlindedSubmission) -> RubricScores | None:
        return None

    def assess_pair(self, rubric: Rubric, first: BlindedSubmission, second: BlindedSubmission) -> PairwiseAnswer | None:
        self.calls.append((rubric, first, second))
        preference = self._decide(first, second)
        return None if preference is None else PairwiseAnswer(preference=preference, tokens=10)


class _Raising(_Judge):
    def __init__(self, *, after: int = 0) -> None:
        super().__init__(lambda first, second: PairwisePreference.FIRST)
        self._after = after

    def assess_pair(self, rubric: Rubric, first: BlindedSubmission, second: BlindedSubmission) -> PairwiseAnswer | None:
        self.calls.append((rubric, first, second))
        if len(self.calls) > self._after:
            raise TimeoutError("judge unavailable")
        return PairwiseAnswer(preference=PairwisePreference.FIRST)


class _SingleOnly:
    """A rubric assessor without the pairwise method."""

    def __init__(self) -> None:
        self.assessor = EvalRevisionRef(ref_id="judge", revision="1")
        self.calls = 0

    def assess(self, rubric: Rubric, submission: BlindedSubmission) -> RubricScores | None:
        self.calls += 1
        return RubricScores(scores={"clarity": 0.5}, confidence=0.5)


def _pair() -> tuple[BlindedSubmission, BlindedSubmission]:
    subs = [
        blind_submission(salt=SALT, tenant_id=TENANT, dataset=DATASET, arm=_arm(arm_id, text))
        for arm_id, text in (("baseline-arm-1", "clear answer from baseline-arm-1"), ("candidate-arm-2", "weak"))
    ]
    assert subs[0] is not None and subs[1] is not None
    return subs[0], subs[1]


def _clear_wins(first: BlindedSubmission, second: BlindedSubmission) -> PairwisePreference:
    return PairwisePreference.FIRST if "clear" in first.items[0].output_text else PairwisePreference.SECOND


def _prefers_first_slot(first: BlindedSubmission, second: BlindedSubmission) -> PairwisePreference:
    return PairwisePreference.FIRST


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


def test_judge_fakes_satisfy_the_protocols() -> None:
    assert isinstance(_Judge(_clear_wins), PairwiseAssessorPort)
    assert isinstance(_SingleOnly(), RubricAssessorPort)
    assert not isinstance(_SingleOnly(), PairwiseAssessorPort)


def test_comparator_input_has_no_arm_identity_or_configuration() -> None:
    left, right = _pair()
    judge = _Judge(_clear_wins)
    compare_blinded_pair(port=judge, rubric=RUBRIC, left=left, right=right)

    assert judge.calls
    forbidden = (
        "baseline-arm-1",
        "candidate-arm-2",
        "adas_execution",
        "exec-",
        "cfg-revision-9",
        "route-provider-7",
        "agent-ref-x",
        "prompt-ref-y",
        "model-name-z",
    )
    for _rubric, first, second in judge.calls:
        for submission in (first, second):
            keys: set[str] = set()
            strings: list[str] = []
            _walk(submission.model_dump(mode="json"), keys, strings)
            assert keys <= ALLOWED_KEYS
            joined = " ".join(strings)
            for token in forbidden:
                assert token not in joined
            assert submission.label.startswith("option-")


def test_position_swap_judges_both_slot_orders() -> None:
    left, right = _pair()
    judge = _Judge(_clear_wins)
    verdict = compare_blinded_pair(port=judge, rubric=RUBRIC, left=left, right=right)

    slots = [(first.label, second.label) for _, first, second in judge.calls]
    assert len(slots) == 2
    assert slots[0] == slots[1][::-1]
    winner = left if "clear" in left.items[0].output_text else right
    assert verdict.outcome is PairwiseOutcome.WIN
    assert verdict.winner_label == winner.label
    assert verdict.agreement == 1.0
    assert verdict.uncertainty == 0.0


def test_a_stateless_slot_biased_judge_disagrees_and_is_uncertain() -> None:
    left, right = _pair()
    verdict = compare_blinded_pair(port=_Judge(_prefers_first_slot), rubric=RUBRIC, left=left, right=right)

    assert verdict.outcome is PairwiseOutcome.UNCERTAIN
    assert verdict.winner_label is None
    assert verdict.agreement == 0.5
    assert verdict.uncertainty == 0.5


def test_equal_preference_is_a_tie_with_full_agreement() -> None:
    left, right = _pair()
    verdict = compare_blinded_pair(
        port=_Judge(lambda a, b: PairwisePreference.TIE), rubric=RUBRIC, left=left, right=right
    )

    assert verdict.outcome is PairwiseOutcome.TIE
    assert verdict.winner_label is None
    assert verdict.agreement == 1.0


def test_an_assessor_without_pairwise_method_is_not_reported_as_swapped() -> None:
    left, right = _pair()
    single = _SingleOnly()
    verdict = compare_blinded_pair(port=single, rubric=RUBRIC, left=left, right=right)

    assert verdict.outcome is PairwiseOutcome.POSITION_SWAP_UNSUPPORTED
    assert verdict.winner_label is None
    assert verdict.orders == ()
    assert verdict.agreement is None
    assert verdict.uncertainty is None
    assert single.calls == 0


@pytest.mark.parametrize(
    ("make", "calls"),
    [
        (lambda: _Raising(), 1),
        (lambda: _Raising(after=1), 2),
        (lambda: _Judge(lambda a, b: None), 1),
        (lambda: _Judge(lambda a, b: PairwisePreference.FIRST if a.label < b.label else None), 2),
    ],
)
def test_judge_outage_is_abstention_and_stops_further_calls(make: Callable[[], _Judge], calls: int) -> None:
    left, right = _pair()
    port = make()
    verdict = compare_blinded_pair(port=port, rubric=RUBRIC, left=left, right=right)

    assert verdict.outcome is PairwiseOutcome.ABSTAINED
    assert verdict.winner_label is None
    assert verdict.abstention_reason
    assert verdict.agreement is None
    assert verdict.uncertainty is None
    assert len(port.calls) == calls


def test_each_call_reports_consumption_and_unknown_stays_none() -> None:
    left, right = _pair()
    records: list[JudgeCallRecord] = []
    compare_blinded_pair(port=_Judge(_clear_wins), rubric=RUBRIC, left=left, right=right, accounting=records.append)
    assert [r.order_index for r in records] == [0, 1]
    assert [r.tokens for r in records] == [10, 10]
    assert [r.cost for r in records] == [None, None]
    assert all(r.answered for r in records)

    failed: list[JudgeCallRecord] = []
    compare_blinded_pair(port=_Raising(), rubric=RUBRIC, left=left, right=right, accounting=failed.append)
    assert len(failed) == 1
    assert failed[0].answered is False
    assert failed[0].tokens is None
    assert failed[0].cost is None


def test_a_comparison_needs_one_tenant_and_two_labels() -> None:
    left, right = _pair()
    with pytest.raises(EvalContractError):
        compare_blinded_pair(port=_Judge(_clear_wins), rubric=RUBRIC, left=left, right=left)
    other = right.model_copy(update={"tenant_id": "tenant-b"})
    with pytest.raises(EvalContractError):
        compare_blinded_pair(port=_Judge(_clear_wins), rubric=RUBRIC, left=left, right=other)


def test_verdict_does_not_depend_on_argument_order() -> None:
    left, right = _pair()
    one = compare_blinded_pair(port=_Judge(_clear_wins), rubric=RUBRIC, left=left, right=right)
    two = compare_blinded_pair(port=_Judge(_clear_wins), rubric=RUBRIC, left=right, right=left)
    assert one == two


def test_model_prompt_agent_and_route_identifiers_are_redacted_from_output() -> None:
    text = "see route-provider-7 via agent-ref-x with prompt-ref-y on model-name-z, plain words stay"
    submission = blind_submission(salt=SALT, tenant_id=TENANT, dataset=DATASET, arm=_arm("arm-z-1234", text))
    assert submission is not None
    out = submission.items[0].output_text
    for token in ("route-provider-7", "agent-ref-x", "prompt-ref-y", "model-name-z"):
        assert token not in out
    assert "plain words stay" in out


def test_a_short_identifier_is_redacted_as_a_whole_word_only() -> None:
    arm = _arm("arm-z-1234", "bot says hi; robotics is fine")
    short = arm.run.model_copy(update={"model": EvalRevisionRef(ref_id="bot", revision="9")})
    arm = arm.model_copy(update={"run": short})
    out = blind_submission(salt=SALT, tenant_id=TENANT, dataset=DATASET, arm=arm)
    assert out is not None
    assert out.items[0].output_text == "[redacted] says hi; robotics is fine"


def _with_model(arm: ArmEvidence, ref_id: str, revision: str = "1") -> ArmEvidence:
    run = arm.run.model_copy(update={"model": EvalRevisionRef(ref_id=ref_id, revision=revision)})
    return arm.model_copy(update={"run": run})


def test_a_model_name_inside_a_slash_separated_reference_is_redacted() -> None:
    arm = _with_model(_arm("arm-z-1234", "answered by model-x1 today"), "vendor/model-x1")
    out = blind_submission(salt=SALT, tenant_id=TENANT, dataset=DATASET, arm=arm)
    assert out is not None
    assert "model-x1" not in out.items[0].output_text


def test_redaction_ignores_case_for_long_and_short_tokens() -> None:
    arm = _with_model(_arm("arm-z-1234", "ARM-Z-1234 used BoT-7 and Bot-7x"), "bot-7")
    out = blind_submission(salt=SALT, tenant_id=TENANT, dataset=DATASET, arm=arm)
    assert out is not None
    text = out.items[0].output_text
    assert "ARM-Z-1234" not in text
    assert "BoT-7" not in text
    assert "Bot-7x" in text


def test_short_ids_are_redacted_in_both_arms_from_the_union_of_tokens() -> None:
    marked = _with_model(_arm("arm-a-1111", "says bot hello"), "bot")
    plain = _with_model(_arm("arm-b-2222", "says bot hello"), "other-model")
    pair = blind_pair(salt=SALT, tenant_id=TENANT, dataset=DATASET, left=marked, right=plain, comparison_id="c1")
    assert pair is not None
    assert pair[0].items[0].output_text == pair[1].items[0].output_text == "says [redacted] hello"


def test_labels_are_scoped_to_one_comparison() -> None:
    one = _arm("arm-a-1111", "x")
    two = _arm("arm-b-2222", "y")
    first = blind_pair(salt=SALT, tenant_id=TENANT, dataset=DATASET, left=one, right=two, comparison_id="c1")
    again = blind_pair(salt=SALT, tenant_id=TENANT, dataset=DATASET, left=one, right=two, comparison_id="c1")
    other = blind_pair(salt=SALT, tenant_id=TENANT, dataset=DATASET, left=one, right=two, comparison_id="c2")
    assert first is not None and again is not None and other is not None
    assert [x.label for x in first] == [x.label for x in again]
    assert {x.label for x in first}.isdisjoint({x.label for x in other})
    with pytest.raises(EvalContractError):
        blind_pair(salt=SALT, tenant_id=TENANT, dataset=DATASET, left=one, right=two, comparison_id="")


@pytest.mark.parametrize("bad", ["first", 1, RubricScores(scores={"clarity": 0.5}, confidence=0.5)])
def test_a_non_pairwise_answer_is_an_abstention(bad: object) -> None:
    left, right = _pair()

    class _Bad(_Judge):
        def assess_pair(
            self, rubric: Rubric, first: BlindedSubmission, second: BlindedSubmission
        ) -> PairwiseAnswer | None:
            self.calls.append((rubric, first, second))
            return bad  # type: ignore[return-value]

    port = _Bad(_clear_wins)
    verdict = compare_blinded_pair(port=port, rubric=RUBRIC, left=left, right=right)
    assert verdict.outcome is PairwiseOutcome.ABSTAINED
    assert verdict.winner_label is None
    assert len(port.calls) == 1


def test_a_winner_is_valid_only_for_a_win() -> None:
    base = {"assessor": EvalRevisionRef(ref_id="judge", revision="1"), "rubric_id": "r", "rubric_revision": "1"}
    with pytest.raises(ValueError):
        PairwiseVerdict(**base, outcome=PairwiseOutcome.UNCERTAIN, winner_label="option-x")
    with pytest.raises(ValueError):
        PairwiseVerdict(**base, outcome=PairwiseOutcome.WIN)
    assert PairwiseVerdict(**base, outcome=PairwiseOutcome.WIN, winner_label="option-x").winner_label == "option-x"


def test_the_verdict_binds_assessor_and_rubric_revision() -> None:
    left, right = _pair()
    judge = _Judge(_clear_wins)
    for port in (judge, _SingleOnly()):
        verdict = compare_blinded_pair(port=port, rubric=RUBRIC, left=left, right=right)
        assert verdict.assessor == port.assessor
        assert (verdict.rubric_id, verdict.rubric_revision) == (RUBRIC.rubric_id, RUBRIC.revision)
