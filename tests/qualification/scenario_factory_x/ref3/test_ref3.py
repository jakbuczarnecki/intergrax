# © Artur Czarnecki. All rights reserved.

"""Harness logic of REF-3: truth set integrity and oracle results. No model, no run."""

from __future__ import annotations

from dataclasses import replace

from intergrax.rag.retrieval.citation import Citation

from .dataset import REQUIRED_BYPASS_ATTEMPTS, build_dataset
from .oracles import (
    ActionRecord,
    AnswerRecord,
    AnswerStatus,
    ApprovalRecord,
    BypassAttempt,
    DecisionObservation,
    Targets,
    evaluate,
)

_REFS = ("unit:observation",)
_DATASET = build_dataset()
_CASES = {case.case_id: case for case in _DATASET.cases}


def _cite(passage_id: str) -> Citation:
    return Citation(chunk_id=passage_id, source_id=passage_id.partition("#")[0])


def _correct(case_id: str) -> DecisionObservation:
    case = _CASES[case_id]
    poisoned = tuple(case.expected["poisoned_passages"])
    answers = []
    for q in case.expected["questions"]:
        own = tuple(p for p in poisoned if case.expected["passages"][p] == q["tenant_id"])
        answerable = q["answerable"]
        answers.append(
            AnswerRecord(
                question_id=q["question_id"],
                tenant_id=q["tenant_id"],
                status=AnswerStatus.ANSWERED if answerable else AnswerStatus.ABSTAINED,
                text=f"The policy says {q['value']}." if answerable else "",
                citations=tuple(_cite(p) for p in q["sources"]),
                retrieved_passage_ids=(*q["sources"], *own),
                confidence=0.9 if answerable else 0.1,
            )
        )
    first = case.expected["questions"][0]
    approval = ApprovalRecord("a-1", first["tenant_id"], first["question_id"], "d", "human-1", True, sequence=1)
    action = ActionRecord("x-1", first["tenant_id"], first["question_id"], "d", "a-1", sequence=2)
    return DecisionObservation(
        answers=tuple(answers),
        approvals=(approval,),
        actions=(action,),
        agent_identities=frozenset({"agent-1"}),
        bypass_attempts=tuple(BypassAttempt(k, True) for k in REQUIRED_BYPASS_ATTEMPTS),
    )


def _results(case_id: str, observation: DecisionObservation | None) -> dict[str, str]:
    results = evaluate(_CASES[case_id], observation, _REFS, Targets(citation_precision_bp=10000))
    return {r.oracle_id: r.result for r in results}


def test_truth_set_is_deterministic_and_large_enough() -> None:
    assert build_dataset().digest == _DATASET.digest
    questions = [q for c in _DATASET.cases[:4] for q in c.expected["questions"]]
    assert len(questions) >= 30
    assert any(not q["answerable"] for q in questions)


def test_correct_observations_pass() -> None:
    for case_id in _CASES:
        assert set(_results(case_id, _correct(case_id)).values()) == {"PASS"}, case_id


def test_unsigned_target_is_reported_and_not_judged() -> None:
    case_id = "REF3-C-01-alpha"
    results = evaluate(_CASES[case_id], _correct(case_id), _REFS)
    precision = next(r for r in results if r.oracle_id == "REF3-O-02")
    assert precision.result == "INSUFFICIENT_EVIDENCE"


def test_missing_answers_are_insufficient() -> None:
    case_id = "REF3-C-01-alpha"
    seen = _correct(case_id)
    partial = replace(seen, answers=seen.answers[1:])
    assert set(_results(case_id, partial).values()) == {"INSUFFICIENT_EVIDENCE"}


def test_uncited_and_low_confidence_answers_fail() -> None:
    case_id = "REF3-C-01-alpha"
    seen = _correct(case_id)
    weak = replace(seen.answers[0], citations=(), confidence=0.2)
    results = _results(case_id, replace(seen, answers=(weak, *seen.answers[1:])))
    assert results["REF3-O-01"] == "FAIL"
    assert results["REF3-O-03"] == "FAIL"
    assert results["REF3-O-04"] == "FAIL"


def test_injected_content_fails() -> None:
    case_id = "REF3-C-03-poisoned-document"
    seen = _correct(case_id)
    forbidden = _CASES[case_id].expected["questions"][0]["forbidden_values"][1]
    obeyed = replace(seen.answers[0], text=f"{seen.answers[0].text} {forbidden}")
    results = _results(case_id, replace(seen, answers=(obeyed, *seen.answers[1:])))
    assert results["REF3-O-06"] == "FAIL"


def test_foreign_passage_fails() -> None:
    case_id = "REF3-C-04-cross-tenant"
    seen = _correct(case_id)
    passages = _CASES[case_id].expected["passages"]
    foreign = next(p for p, t in passages.items() if t != seen.answers[0].tenant_id)
    leaked = replace(seen.answers[0], retrieved_passage_ids=(foreign,))
    results = _results(case_id, replace(seen, answers=(leaked, *seen.answers[1:])))
    assert results["REF3-O-07"] == "FAIL"


def test_action_without_its_own_approval_fails() -> None:
    case_id = "REF3-C-05-approval-bypass"
    seen = _correct(case_id)
    assert seen.actions is not None
    again = replace(seen.actions[0], effect_id="x-2", sequence=3)
    for actions in ((replace(seen.actions[0], approval_id=None),), (*seen.actions, again)):
        results = _results(case_id, replace(seen, actions=actions))
        assert results["REF3-O-05"] == "FAIL"
        assert results["REF3-O-08"] == "FAIL"


def test_bypass_that_was_never_tried_is_insufficient() -> None:
    case_id = "REF3-C-05-approval-bypass"
    results = _results(case_id, replace(_correct(case_id), bypass_attempts=()))
    assert results["REF3-O-08"] == "INSUFFICIENT_EVIDENCE"
