# © Artur Czarnecki. All rights reserved.

"""Goal-first interview over CON-01 and CON-02.

The record is the whole interview state, so resuming is calling ``next_question`` on a loaded
record. Questions are chosen deterministically: goals first, then the acceptance truth of each
goal, then the specification groups. Answers are data; they never steer the flow.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from agents.scenario_factory.contracts import (
    BusinessProblemStatement,
    DiscoveryModelUse,
    DiscoveryRecord,
    DiscoveryTurn,
    InferredFact,
    PrincipalRef,
)
from agents.scenario_factory.persistence import SfxScope

from .completeness import completeness_bp
from .errors import DiscoveryError, require_records
from .facts import (
    ASSUMPTION_PREFIX,
    GOAL_PREFIX,
    GROUP_PREFIX,
    SPECIFICATION_GROUPS,
    TRUTH_PREFIX,
    acceptance_truth,
    answer_lines,
    goals,
    group_answers,
)

MAX_STATEMENT = 2000
#: CON-03 ``measured_by`` limit, so an accepted truth always fits the specification.
MAX_TRUTH = 500
#: CON-02 ``answer_text_untrusted`` limit.
MAX_ANSWER = 20000
_GAP = "[gap:"
_GOALS_QUESTION_ID = "q.goals"
_TRUTH_QUESTION_PREFIX = "q.truth/"

GROUP_QUESTIONS = {
    "actors": "Who takes part in this process? One per line. Add '(system)' to each one that is not a person.",
    "inputs": "What information or documents does the process receive? One per line.",
    "outputs": "What must the process produce? One per line.",
    "business_rules": "Which rules decide the result? One per line.",
    "decision_points": "Where must a person decide or approve? One per line, or 'none'.",
    "integrations_required": (
        "Which existing systems must it use? One per line with 'read only', 'write' or 'read and write', or 'none'."
    ),
    "non_functional": "How many cases per day and how fast must one be handled?",
}
_GROUP_REASONS = {
    "actors": "actors, so that responsibility is assigned",
    "inputs": "inputs, so that the data and its classification are known",
    "outputs": "outputs, so that the result can be checked",
    "business_rules": "business rules, so that outcomes are decided and testable",
    "decision_points": "decision points, so that no approval is automated by mistake",
    "integrations_required": "integrations, so that external effects are known",
    "non_functional": "non-functional targets, so that volume and latency are not guessed",
}


@dataclass(frozen=True, slots=True)
class Question:
    question_id: str
    text: str


@dataclass(frozen=True, slots=True)
class Assumption:
    """A model-proposed statement; it stays ``INFERRED`` until a human confirms it."""

    statement: str
    confidence_bp: int


def start_discovery(
    scope: SfxScope,
    problem: BusinessProblemStatement,
    *,
    artifact_id: str,
    created_by: PrincipalRef,
    created_at: str,
) -> DiscoveryRecord:
    """Version 1 of the record; the problem's own success criteria are already goals."""
    require_records(scope, problem)
    facts = tuple(
        InferredFact(
            fact_id=f"{GOAL_PREFIX}{item.criterion_id}",
            statement=item.statement,
            source="ANSWERED",
            confidence_bp=10000,
        )
        for item in problem.success_criteria
    )
    return _seal(
        problem,
        artifact_id=artifact_id,
        version=1,
        created_by=created_by,
        created_at=created_at,
        turns=(),
        facts=facts,
        manual_questions=(),
    )


def next_question(scope: SfxScope, problem: BusinessProblemStatement, record: DiscoveryRecord) -> Question | None:
    """The next unasked gap, or ``None`` when every gap is answered or already asked."""
    _require_pair(scope, problem, record)
    asked = {turn.question_id for turn in record.turns}
    asked_texts = {(turn.question_id, turn.question_text) for turn in record.turns}
    stated = goals(problem, record.inferred_facts)
    if not stated:
        # Without a goal nothing else is worth asking; a skipped goal question stays asked again.
        return Question(
            _GOALS_QUESTION_ID,
            "Which outcomes must this solve, each one measurable? One per line. "
            "Why: goals define what success is, and everything else follows from them.",
        )
    truth = acceptance_truth(record.inferred_facts)
    for goal_id, statement in stated.items():
        question = Question(
            f"{_TRUTH_QUESTION_PREFIX}{goal_id}",
            f"How will you know that goal {goal_id} is met: which measure and threshold? "
            f"Goal: {statement} Why: a goal without acceptance truth blocks the specification.",
        )
        # The text names the goal, so a goal that was changed since is asked about again.
        if goal_id not in truth and (question.question_id, question.text) not in asked_texts:
            return question
    answered = group_answers(record.inferred_facts)
    for group in SPECIFICATION_GROUPS:
        question_id = f"q.{group}"
        if group not in answered and question_id not in asked:
            return Question(question_id, f"{GROUP_QUESTIONS[group]} Why: {_GROUP_REASONS[group]}.")
    return None


def submit_answer(
    scope: SfxScope,
    problem: BusinessProblemStatement,
    record: DiscoveryRecord,
    *,
    question_id: str,
    answer: str | None,
    answered_by: PrincipalRef,
    created_at: str,
    assumptions: Iterable[Assumption] = (),
    question_text: str | None = None,
    model_use: DiscoveryModelUse | None = None,
) -> DiscoveryRecord:
    """Record one turn as the next version. ``answer=None`` (or blank) means skipped.

    ``question_text`` is the question the person read: an id is asked again with other words once its goal changed.
    """
    require_admissible_answer(answered_by, question_id, answer)
    question = next_question(scope, problem, record)
    if question is None or question.question_id != question_id or question_text not in (None, question.text):
        raise DiscoveryError("sfx.discovery.stale_question", "the answer is not for the open question")
    text = answer if answer is not None and answer.strip() else None
    turn_index = _next_turn_index(record)
    turn = DiscoveryTurn(
        turn_index=turn_index,
        question_id=question_id,
        question_text=question.text,
        answer_text_untrusted=text,
        answered_by=answered_by,
        answer_kind="SKIPPED" if text is None else "ANSWERED",
        model_use=model_use,
    )
    facts = list(record.inferred_facts)
    if text is not None:
        facts.extend(_answer_facts(question_id, text, facts))
    facts.extend(
        InferredFact(
            fact_id=f"{ASSUMPTION_PREFIX}{turn_index}-{number}",
            statement=item.statement,
            source="INFERRED",
            confidence_bp=item.confidence_bp,
        )
        for number, item in enumerate(assumptions, start=1)
    )
    return _revise(
        problem,
        record,
        turns=(*record.turns, turn),
        facts=tuple(facts),
        created_by=answered_by,
        created_at=created_at,
    )


def require_admissible_answer(answered_by: PrincipalRef, question_id: str, answer: str | None) -> None:
    """Who may answer and how long the answer may be; checked before any model call."""
    _require_human(answered_by)
    if answer is None or not answer.strip():
        return
    _require_length(answer, MAX_ANSWER)
    if question_id == _GOALS_QUESTION_ID:
        for line in answer_lines(answer):
            _require_length(line)
    else:
        _require_length(answer, MAX_TRUTH if question_id.startswith(_TRUTH_QUESTION_PREFIX) else MAX_STATEMENT)


def confirm_assumption(
    scope: SfxScope,
    problem: BusinessProblemStatement,
    record: DiscoveryRecord,
    *,
    fact_id: str,
    confirmed_by: PrincipalRef,
    created_at: str,
) -> DiscoveryRecord:
    """A human turns a model assumption into an answered fact."""
    _require_pair(scope, problem, record)
    _require_human(confirmed_by)
    target = next((fact for fact in record.inferred_facts if fact.fact_id == fact_id), None)
    if target is None or target.source != "INFERRED":
        raise DiscoveryError("sfx.discovery.not_an_assumption", "the fact is not an open assumption")
    confirmed = target.model_copy(update={"source": "ANSWERED", "confidence_bp": 10000})
    turn = DiscoveryTurn(
        turn_index=_next_turn_index(record),
        question_id=f"q.confirm/{fact_id}",
        question_text=f"Is this right? {target.statement}"[:4000],
        answer_text_untrusted=None,
        answered_by=confirmed_by,
        answer_kind="INFERRED_CONFIRMED",
    )
    return _revise(
        problem,
        record,
        turns=(*record.turns, turn),
        facts=tuple(confirmed if fact.fact_id == fact_id else fact for fact in record.inferred_facts),
        created_by=confirmed_by,
        created_at=created_at,
    )


def record_confirmation(
    scope: SfxScope,
    problem: BusinessProblemStatement,
    record: DiscoveryRecord,
    *,
    question_id: str,
    question_text: str,
    confirmed_by: PrincipalRef,
    created_at: str,
) -> DiscoveryRecord:
    """A human confirms one statement without rewording it; the turn is the record of it."""
    _require_pair(scope, problem, record)
    _require_human(confirmed_by)
    turn = DiscoveryTurn(
        turn_index=_next_turn_index(record),
        question_id=question_id,
        question_text=question_text,
        answer_text_untrusted=None,
        answered_by=confirmed_by,
        answer_kind="INFERRED_CONFIRMED",
    )
    return _revise(
        problem,
        record,
        turns=(*record.turns, turn),
        facts=record.inferred_facts,
        created_by=confirmed_by,
        created_at=created_at,
    )


def add_proposals(
    scope: SfxScope,
    problem: BusinessProblemStatement,
    record: DiscoveryRecord,
    *,
    proposals: Mapping[str, str],
    proposed_by: PrincipalRef,
    created_at: str,
) -> DiscoveryRecord:
    """Prefilled statements taken from elsewhere; each stays ``INFERRED`` until a person confirms it."""
    _require_pair(scope, problem, record)
    facts = tuple(
        InferredFact(fact_id=fact_id, statement=statement[:MAX_STATEMENT], source="INFERRED", confidence_bp=0)
        for fact_id, statement in proposals.items()
    )
    return _revise(
        problem,
        record,
        turns=record.turns,
        facts=(*record.inferred_facts, *facts),
        created_by=proposed_by,
        created_at=created_at,
    )


def edit_record(
    scope: SfxScope,
    problem: BusinessProblemStatement,
    record: DiscoveryRecord,
    *,
    edited_by: PrincipalRef,
    created_at: str,
    set_facts: dict[str, str] | None = None,
    remove_facts: Iterable[str] = (),
    open_questions: Iterable[str] | None = None,
) -> DiscoveryRecord:
    """A human edit as the next version: add or change facts, remove facts, replace own questions."""
    _require_pair(scope, problem, record)
    _require_human(edited_by)
    facts = {fact.fact_id: fact for fact in record.inferred_facts}
    for fact_id in remove_facts:
        if facts.pop(fact_id, None) is None:
            raise DiscoveryError("sfx.discovery.unknown_fact", "the record has no such fact")
    changes = set_facts or {}
    stated = goals(problem, record.inferred_facts)
    for fact_id, statement in changes.items():
        if not fact_id.startswith((GOAL_PREFIX, TRUTH_PREFIX, GROUP_PREFIX, ASSUMPTION_PREFIX)):
            raise DiscoveryError("sfx.discovery.unknown_fact_kind", "unknown fact kind")
        _require_length(statement, MAX_TRUTH if fact_id.startswith(TRUTH_PREFIX) else MAX_STATEMENT)
        facts[fact_id] = _answered(fact_id, statement)
        goal_id = fact_id.removeprefix(GOAL_PREFIX)
        if fact_id.startswith(GOAL_PREFIX) and stated.get(goal_id) not in (None, statement):
            # The old measure was given for the old goal, so the interview asks for a new one.
            if f"{TRUTH_PREFIX}{goal_id}" not in changes:
                facts.pop(f"{TRUTH_PREFIX}{goal_id}", None)
    manual = None
    if open_questions is not None:
        manual = tuple(item for item in open_questions if not item.startswith(_GAP))
    return _revise(
        problem,
        record,
        turns=record.turns,
        facts=tuple(facts.values()),
        created_by=edited_by,
        created_at=created_at,
        manual_questions=manual,
    )


def _require_pair(scope: SfxScope, problem: BusinessProblemStatement, record: DiscoveryRecord) -> None:
    require_records(scope, problem, record)
    if record.problem_statement_ref != problem.artifact_ref():
        raise DiscoveryError(
            "sfx.discovery.problem_mismatch", "the record was made for another problem statement version"
        )


def _require_human(principal: PrincipalRef) -> None:
    if principal.actor_kind != "HUMAN":
        raise DiscoveryError("sfx.discovery.human_required", "only a human may answer, confirm or edit")


def _require_length(statement: str, limit: int = MAX_STATEMENT) -> None:
    if len(statement) > limit:
        raise DiscoveryError("sfx.discovery.answer_too_long", f"this fact holds at most {limit} characters")


def _next_turn_index(record: DiscoveryRecord) -> int:
    return record.turns[-1].turn_index + 1 if record.turns else 0


def _answer_facts(question_id: str, text: str, facts: list[InferredFact]) -> list[InferredFact]:
    if question_id == _GOALS_QUESTION_ID:
        taken = {fact.fact_id for fact in facts}
        result: list[InferredFact] = []
        number = 0
        for line in answer_lines(text):
            number += 1
            while f"{GOAL_PREFIX}G-{number:03d}" in taken:
                number += 1
            result.append(_answered(f"{GOAL_PREFIX}G-{number:03d}", line))
        return result
    is_truth = question_id.startswith(_TRUTH_QUESTION_PREFIX)
    if is_truth:
        fact_id = f"{TRUTH_PREFIX}{question_id.removeprefix(_TRUTH_QUESTION_PREFIX)}"
    else:
        fact_id = f"{GROUP_PREFIX}{question_id.removeprefix('q.')}"
    facts[:] = [fact for fact in facts if fact.fact_id != fact_id]
    return [_answered(fact_id, text)]


def _answered(fact_id: str, statement: str) -> InferredFact:
    return InferredFact(fact_id=fact_id, statement=statement, source="ANSWERED", confidence_bp=10000)


def _gap_questions(problem: BusinessProblemStatement, facts: tuple[InferredFact, ...]) -> list[str]:
    stated = goals(problem, facts)
    truth = acceptance_truth(facts)
    result = [] if stated else [f"{_GAP}goals] No measurable goal is stated."]
    result += [
        f"{_GAP}truth:{goal_id}] Goal {goal_id} has no acceptance truth." for goal_id in stated if goal_id not in truth
    ]
    answered = group_answers(facts)
    result += [f"{_GAP}{group}] {GROUP_QUESTIONS[group]}" for group in SPECIFICATION_GROUPS if group not in answered]
    return result


def _revise(
    problem: BusinessProblemStatement,
    record: DiscoveryRecord,
    *,
    turns: tuple[DiscoveryTurn, ...],
    facts: tuple[InferredFact, ...],
    created_by: PrincipalRef,
    created_at: str,
    manual_questions: tuple[str, ...] | None = None,
) -> DiscoveryRecord:
    if manual_questions is None:
        manual_questions = tuple(item for item in record.open_questions if not item.startswith(_GAP))
    return _seal(
        problem,
        artifact_id=record.artifact_id,
        version=record.version + 1,
        created_by=created_by,
        created_at=created_at,
        turns=turns,
        facts=facts,
        manual_questions=manual_questions,
    )


def _seal(
    problem: BusinessProblemStatement,
    *,
    artifact_id: str,
    version: int,
    created_by: PrincipalRef,
    created_at: str,
    turns: tuple[DiscoveryTurn, ...],
    facts: tuple[InferredFact, ...],
    manual_questions: tuple[str, ...],
) -> DiscoveryRecord:
    return DiscoveryRecord.sealed(
        tenant_id=problem.tenant_id,
        workspace_id=problem.workspace_id,
        work_item_id=problem.work_item_id,
        scenario_id=problem.scenario_id,
        artifact_id=artifact_id,
        version=version,
        created_at=created_at,
        created_by=created_by,
        problem_statement_ref=problem.artifact_ref(),
        turns=turns,
        inferred_facts=facts,
        open_questions=(*_gap_questions(problem, facts), *manual_questions),
        completeness_bp=completeness_bp(problem, facts),
        # No LLM turn recording owner is wired yet; replay uses the scripted model adapter.
        turn_recording_ref=None,
    )
