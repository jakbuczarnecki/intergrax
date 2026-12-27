# © Artur Czarnecki. All rights reserved.

"""Discovery completeness: answered specification groups over the eight groups, in basis points.

``design/SFX_METRICS.md`` defines no completeness formula (only M-2 efficiency). The definition
is the one fixed by walkthrough finding WT-08 in the ``sfx-discover`` procedure:
``floor(10000 * answered_groups / 8)``; a partial group counts 0.
"""

from __future__ import annotations

from collections.abc import Iterable

from agents.scenario_factory.contracts import BusinessProblemStatement, InferredFact

from .facts import ACCEPTANCE_GROUP, ALL_GROUPS, acceptance_truth, goals, group_answers


def answered_groups(problem: BusinessProblemStatement, facts: Iterable[InferredFact]) -> tuple[str, ...]:
    facts = tuple(facts)
    answered = set(group_answers(facts))
    stated = goals(problem, facts)
    # Acceptance is answered only when there is a goal and every goal has its truth.
    if stated and set(stated) <= set(acceptance_truth(facts)):
        answered.add(ACCEPTANCE_GROUP)
    return tuple(group for group in ALL_GROUPS if group in answered)


def completeness_bp(problem: BusinessProblemStatement, facts: Iterable[InferredFact]) -> int:
    return len(answered_groups(problem, facts)) * 10000 // len(ALL_GROUPS)
