# © Artur Czarnecki. All rights reserved.

"""Where a specification says less or something else than the discovery answers.

A notice never blocks: a person may leave a target open or reword a goal on purpose. It is shown to
the author and to the approver, so the difference is a decision and not an accident.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from agents.scenario_factory.contracts import BusinessProblemStatement, DiscoveryRecord
from agents.scenario_factory.discovery.facts import acceptance_truth, answer_lines, goals, group_answers

from .validator import ValidationIssue, pointer

TARGETS_NOT_SET = "sfx.spec.targets_not_set"
GOAL_REWORDED = "sfx.spec.goal_reworded"
MEASURE_REWORDED = "sfx.spec.measure_reworded"

_TARGETS = {"latency_p95_target_ms": "speed", "volume_per_day": "volume"}


def specification_notices(
    document: Mapping[str, Any], *, problem: BusinessProblemStatement, discovery: DiscoveryRecord
) -> tuple[ValidationIssue, ...]:
    facts = discovery.inferred_facts
    stated, truth = goals(problem, facts), acceptance_truth(facts)
    notices: list[ValidationIssue] = []
    answer = " / ".join(answer_lines(group_answers(facts).get("non_functional", "")))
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
