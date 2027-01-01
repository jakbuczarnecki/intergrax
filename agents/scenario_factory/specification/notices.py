# © Artur Czarnecki. All rights reserved.

"""Where a specification says less or something else than the discovery answers.

A notice never blocks: a person may leave a target open or reword a goal on purpose. It is shown to
the author and to the approver, so the difference is a decision and not an accident.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

from agents.scenario_factory.contracts import BusinessProblemStatement, DiscoveryRecord
from agents.scenario_factory.discovery.facts import acceptance_truth, answer_lines, goals, group_answers

from .validator import ValidationIssue, pointer

TARGETS_NOT_SET = "sfx.spec.targets_not_set"
TARGETS_BY_HAND = "sfx.spec.targets_set_by_hand"
GOAL_REWORDED = "sfx.spec.goal_reworded"
MEASURE_REWORDED = "sfx.spec.measure_reworded"
ANSWER_LEFT_OUT = "sfx.spec.answer_left_out"

_TARGETS = {"latency_p95_target_ms": "speed", "volume_per_day": "volume"}

#: Each list written from the lines of one answer, and the member that holds the line.
_LINES = {
    "actors": "role",
    "inputs": "description",
    "outputs": "description",
    "business_rules": "statement",
    "decision_points": "description",
    "integrations_required": "purpose",
}


def _left_out(document: Mapping[str, Any], answers: Mapping[str, str]) -> Iterator[ValidationIssue]:
    """An edited list keeps the person's text as a whole, so a later answer is not in it."""
    for name, member in _LINES.items():
        value = document.get(name)
        entries = value if isinstance(value, (list, tuple)) else ()
        written = {str(item.get(member)).strip() for item in entries if isinstance(item, Mapping)}
        missing = [line for line in answer_lines(answers.get(name, "")) if line not in written]
        if missing:
            yield ValidationIssue(
                pointer(name), ANSWER_LEFT_OUT, f"no entry has the words of this answer: {' / '.join(missing)}"
            )


def _by_hand(document: Mapping[str, Any], field: str) -> bool:
    provenance = document.get("field_provenance")
    return isinstance(provenance, Mapping) and provenance.get(field) == "MANUAL_EDIT"


def specification_notices(
    document: Mapping[str, Any], *, problem: BusinessProblemStatement, discovery: DiscoveryRecord
) -> tuple[ValidationIssue, ...]:
    facts = discovery.inferred_facts
    stated, truth = goals(problem, facts), acceptance_truth(facts)
    answers = group_answers(facts)
    notices = list(_left_out(document, answers))
    answer = " / ".join(answer_lines(answers.get("non_functional", "")))
    targets = document.get("non_functional")
    missing = [name for name, value in targets.items() if value is None] if isinstance(targets, Mapping) else []
    if answer and missing:
        words = " and ".join(_TARGETS.get(str(name), str(name)) for name in missing)
        notices.append(
            ValidationIssue(
                pointer("non_functional"),
                TARGETS_NOT_SET,
                f"no target is set for {words}, although the answer was: {answer}",
            )
        )
    by_hand = isinstance(targets, Mapping) and any(value is not None for value in targets.values())
    if answer and by_hand and _by_hand(document, "non_functional"):
        # Numbers cannot be compared with an answer in words, and a later answer does not change them.
        notices.append(
            ValidationIssue(
                pointer("non_functional"),
                TARGETS_BY_HAND,
                f"a person set the targets; compare them with the answer: {answer}",
            )
        )
    criteria = document.get("acceptance_criteria")
    for index, item in enumerate(criteria if isinstance(criteria, (list, tuple)) else ()):
        if not isinstance(item, Mapping):
            continue
        goal_id = item.get("criterion_id")
        for name, code, source in (
            ("statement", GOAL_REWORDED, stated),
            ("measured_by", MEASURE_REWORDED, truth),
        ):
            said = source.get(goal_id) if isinstance(goal_id, str) else None
            if said is not None and item.get(name) != said:
                notices.append(
                    ValidationIssue(
                        pointer("acceptance_criteria", index, name), code, f"the discovery answer says: {said}"
                    )
                )
    return tuple(sorted(notices))
