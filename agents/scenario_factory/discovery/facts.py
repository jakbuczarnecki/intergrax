# © Artur Czarnecki. All rights reserved.

"""How CON-02 ``inferred_facts`` carry goals, acceptance truth, group answers and assumptions.

CON-02 has no goal field, so the fact id prefix states the role of a fact:

- ``goal:<id>``: a measurable goal stated by the user;
- ``truth:<id>``: how that goal is measured (its acceptance truth);
- ``group:<name>``: the user's answer for one specification group;
- ``assume:<turn>-<n>``: a model-proposed assumption, ``INFERRED`` until a human confirms it.

Only a human answer or edit creates ``goal:``, ``truth:`` and ``group:`` facts.
"""

from __future__ import annotations

from collections.abc import Iterable

from agents.scenario_factory.contracts import BusinessProblemStatement, InferredFact

GOAL_PREFIX = "goal:"
TRUTH_PREFIX = "truth:"
GROUP_PREFIX = "group:"
ASSUMPTION_PREFIX = "assume:"

#: The eight specification groups discovery has to close, in interview order.
ACCEPTANCE_GROUP = "acceptance_criteria"
SPECIFICATION_GROUPS = (
    "actors",
    "inputs",
    "outputs",
    "business_rules",
    "decision_points",
    "integrations_required",
    "non_functional",
)
ALL_GROUPS = (*SPECIFICATION_GROUPS, ACCEPTANCE_GROUP)

#: English and Polish; matched only as the whole answer.
NONE_ANSWERS = frozenset({"none", "brak"})


def goals(problem: BusinessProblemStatement, facts: Iterable[InferredFact]) -> dict[str, str]:
    """Goal id to statement: the problem's success criteria plus the interview's goals."""
    result = {item.criterion_id: item.statement for item in problem.success_criteria}
    for fact in facts:
        if fact.fact_id.startswith(GOAL_PREFIX):
            result[fact.fact_id.removeprefix(GOAL_PREFIX)] = fact.statement
    return dict(sorted(result.items()))


def acceptance_truth(facts: Iterable[InferredFact]) -> dict[str, str]:
    """Goal id to acceptance truth; unconfirmed assumptions never count."""
    return {
        fact.fact_id.removeprefix(TRUTH_PREFIX): fact.statement
        for fact in facts
        if fact.fact_id.startswith(TRUTH_PREFIX) and fact.source != "INFERRED"
    }


def group_answers(facts: Iterable[InferredFact]) -> dict[str, str]:
    return {
        fact.fact_id.removeprefix(GROUP_PREFIX): fact.statement
        for fact in facts
        if fact.fact_id.startswith(GROUP_PREFIX) and fact.source != "INFERRED"
    }


def answer_lines(statement: str) -> list[str]:
    """One entry per non-empty line; a lone ``none`` or ``brak`` means the group is empty."""
    lines = [line.strip() for line in statement.splitlines() if line.strip()]
    if len(lines) == 1 and lines[0].rstrip(".").casefold() in NONE_ANSWERS:
        return []
    return lines
