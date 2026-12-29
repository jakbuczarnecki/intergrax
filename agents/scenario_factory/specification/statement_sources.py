# © Artur Czarnecki. All rights reserved.

"""Who wrote each statement of a specification, derived from stored records only.

A statement is ``ANSWERED`` when a person wrote it: it is a line of a group answer (only a person
answers or edits discovery facts), a goal with its acceptance truth, or text a person's manual edit
introduced. An entry a later edit leaves unchanged keeps what it was.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from agents.scenario_factory.contracts import (
    BusinessProblemStatement,
    BusinessScenarioSpecification,
    DiscoveryRecord,
    Identifier,
    SfxContractModel,
)
from agents.scenario_factory.discovery.facts import GOAL_PREFIX, acceptance_truth, answer_lines, goals, group_answers

StatementList = Literal["business_rules", "decision_points", "acceptance_criteria"]
StatementOrigin = Literal["ANSWERED", "INFERRED", "NOT_RECORDED"]


class StatementSource(SfxContractModel):
    list_name: StatementList
    entry_id: Identifier
    text: str
    #: ``NOT_RECORDED``: the discovery record the version was made from is not stored.
    source: StatementOrigin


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
    )


def statement_sources(
    problem: BusinessProblemStatement,
    history: Iterable[tuple[BusinessScenarioSpecification, DiscoveryRecord | None]],
) -> tuple[StatementSource, ...]:
    """The sources of the last version of ``history``, which is ordered oldest first."""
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
            found.append(StatementSource(list_name=list_name, entry_id=entry_id, text=text, source=origin))
        previous = current
        result = tuple(found)
    return result


def _written(problem: BusinessProblemStatement, discovery: DiscoveryRecord) -> set[tuple[StatementList, str]]:
    facts = discovery.inferred_facts
    answers = group_answers(facts)
    result: set[tuple[StatementList, str]] = set()
    for name in ("business_rules", "decision_points"):
        result.update((name, line) for line in answer_lines(answers.get(name, "")))
    truth = acceptance_truth(facts)
    stated_by_person = problem.created_by.actor_kind == "HUMAN"
    interview_goals = {fact.fact_id.removeprefix(GOAL_PREFIX) for fact in facts if fact.fact_id.startswith(GOAL_PREFIX)}
    for goal_id, statement in goals(problem, facts).items():
        if goal_id in truth and (stated_by_person or goal_id in interview_goals):
            result.add(("acceptance_criteria", f"{statement}\n{truth[goal_id]}"))
    return result
