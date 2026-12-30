# © Artur Czarnecki. All rights reserved.

"""Who wrote each statement of a specification, derived from stored records only.

A statement is ``ANSWERED`` when a person wrote it: it is a line of a group answer (only a person
answers or edits discovery facts), a goal with its acceptance truth, or text a person's manual edit
introduced. An entry a later edit leaves unchanged keeps what it was. For a connected system and an
actor the direction or kind belongs to the statement: read from a line that does not clearly say it,
the entry stays ``INFERRED`` until a person confirms or corrects it.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Final, Literal, get_args

from agents.scenario_factory.contracts import (
    BusinessProblemStatement,
    BusinessScenarioSpecification,
    DiscoveryRecord,
    DiscoveryTurn,
    Identifier,
    NonNegativeInt,
    SfxContractModel,
)
from agents.scenario_factory.discovery.facts import GOAL_PREFIX, acceptance_truth, answer_lines, goals, group_answers

from .stated import actor_statement, integration_statement, read_actor_kind, read_direction

StatementList = Literal["business_rules", "decision_points", "acceptance_criteria", "integrations_required", "actors"]
StatementOrigin = Literal["ANSWERED", "INFERRED", "NOT_RECORDED"]

_LISTS: Final[tuple[StatementList, ...]] = get_args(StatementList)
_CONFIRMATION: Final = "q.confirm-statement/"
_ASKED: Final = "Is this right? "
_TRUTH_QUESTION: Final = "q.truth/"


class StatementSource(SfxContractModel):
    list_name: StatementList
    entry_id: Identifier
    text: str
    #: ``NOT_RECORDED``: the discovery record the version was made from is not stored.
    source: StatementOrigin
    #: Interview turn that answered or confirmed this text; ``None``: source not recorded.
    turn_index: NonNegativeInt | None = None


def confirmation_question(list_name: StatementList, entry_id: str, value: str) -> tuple[str, str]:
    """Question id and text of the turn that records a person confirmed one statement as it stands."""
    return f"{_CONFIRMATION}{list_name}/{entry_id}", f"{_ASKED}{value}"[:4000]


def entries(specification: BusinessScenarioSpecification) -> tuple[tuple[StatementList, str, str, str], ...]:
    """``(list, entry id, shown text, compared value)`` of every statement."""
    return (
        *(("business_rules", item.rule_id, item.statement, item.statement) for item in specification.business_rules),
        *(
            ("decision_points", item.decision_id, item.description, item.description)
            for item in specification.decision_points
        ),
        *(
            ("acceptance_criteria", item.criterion_id, item.statement, f"{item.statement}\n{item.measured_by}")
            for item in specification.acceptance_criteria
        ),
        *(
            ("integrations_required", item.integration_id, text, text)
            for item in specification.integrations_required
            for text in (integration_statement(item.purpose, item.direction),)
        ),
        *(
            ("actors", item.actor_id, text, text)
            for item in specification.actors
            for text in (actor_statement(item.role, item.kind),)
        ),
    )


def _said(name: str, answer: str) -> tuple[tuple[StatementList, str], ...]:
    """``(list, value)`` of the statements the lines of one group answer clearly say."""
    lines = answer_lines(answer)
    if name in ("business_rules", "decision_points"):
        return tuple((name, line) for line in lines)
    if name == "integrations_required":
        read = ((line, read_direction(line)) for line in lines)
        return tuple((name, integration_statement(line, found.direction)) for line, found in read if found.stated)
    if name == "actors":
        actors = ((line, read_actor_kind(line)) for line in lines)
        return tuple((name, actor_statement(line, found.kind)) for line, found in actors if found.stated)
    return ()


def statement_sources(
    problem: BusinessProblemStatement,
    history: Iterable[tuple[BusinessScenarioSpecification, DiscoveryRecord | None]],
    interview: DiscoveryRecord | None = None,
) -> tuple[StatementSource, ...]:
    """The sources of the last version of ``history``, which is ordered oldest first."""
    confirmed = {} if interview is None else _confirmed(interview.turns)
    answered = {} if interview is None else _answered_in(problem, interview)
    previous: dict[tuple[StatementList, str], StatementOrigin] = {}
    result: tuple[StatementSource, ...] = ()
    for specification, discovery in history:
        written = None if discovery is None else _written(problem, discovery)
        by_person = specification.created_by.actor_kind == "HUMAN"
        current: dict[tuple[StatementList, str], StatementOrigin] = {}
        found: list[StatementSource] = []
        for list_name, entry_id, text, value in entries(specification):
            key = (list_name, value)
            known = previous.get(key)
            if written is not None and key in written:
                origin: StatementOrigin = "ANSWERED"
            elif known is not None:
                origin = known
            elif by_person and specification.field_provenance.get(list_name) == "MANUAL_EDIT":
                origin = "ANSWERED"
            else:
                origin = "NOT_RECORDED" if written is None else "INFERRED"
            current[key] = origin
            turn = answered.get(key) if origin == "ANSWERED" else None
            if key in confirmed:
                origin, turn = "ANSWERED", confirmed[key]
            found.append(
                StatementSource(list_name=list_name, entry_id=entry_id, text=text, source=origin, turn_index=turn)
            )
        previous = current
        result = tuple(found)
    return result


def _written(problem: BusinessProblemStatement, discovery: DiscoveryRecord) -> set[tuple[StatementList, str]]:
    facts = discovery.inferred_facts
    result: set[tuple[StatementList, str]] = set()
    for name, answer in group_answers(facts).items():
        result.update(_said(name, answer))
    truth = acceptance_truth(facts)
    stated_by_person = problem.created_by.actor_kind == "HUMAN"
    interview_goals = {fact.fact_id.removeprefix(GOAL_PREFIX) for fact in facts if fact.fact_id.startswith(GOAL_PREFIX)}
    for goal_id, statement in goals(problem, facts).items():
        if goal_id in truth and (stated_by_person or goal_id in interview_goals):
            result.add(("acceptance_criteria", f"{statement}\n{truth[goal_id]}"))
    return result


def _confirmed(turns: tuple[DiscoveryTurn, ...]) -> dict[tuple[StatementList, str], int]:
    """``(list, value)`` of every statement a person confirmed, with the latest confirming turn."""
    result: dict[tuple[StatementList, str], int] = {}
    for turn in turns:
        if not turn.question_id.startswith(_CONFIRMATION) or turn.answered_by is None:
            continue
        list_name = turn.question_id.removeprefix(_CONFIRMATION).split("/", 1)[0]
        for known in _LISTS:
            if list_name == known and turn.answered_by.actor_kind == "HUMAN":
                result[known, turn.question_text.removeprefix(_ASKED)] = turn.turn_index
    return result


def _answered_in(problem: BusinessProblemStatement, interview: DiscoveryRecord) -> dict[tuple[StatementList, str], int]:
    """The latest interview turn whose answer holds each statement, by question and exact line."""
    stated = goals(problem, interview.inferred_facts)
    result: dict[tuple[StatementList, str], int] = {}
    for turn in interview.turns:
        answer = turn.answer_text_untrusted
        if answer is None:
            continue
        result.update((said, turn.turn_index) for said in _said(turn.question_id.removeprefix("q."), answer))
        if turn.question_id.startswith(_TRUTH_QUESTION):
            statement = stated.get(turn.question_id.removeprefix(_TRUTH_QUESTION))
            if statement is not None:
                result["acceptance_criteria", f"{statement}\n{answer}"] = turn.turn_index
    return result
