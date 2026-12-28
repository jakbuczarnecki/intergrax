# © Artur Czarnecki. All rights reserved.

"""Deterministic validator of CON-03: every finding has a JSON pointer and a stable code.

No model takes part. A goal without acceptance truth blocks (R2-W3-01, R2-W4-01).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from agents.scenario_factory.canonical import CanonicalizationError, canonical_digest
from agents.scenario_factory.contracts import (
    BusinessProblemStatement,
    BusinessScenarioSpecification,
    DiscoveryRecord,
)
from agents.scenario_factory.discovery.errors import ScopeMismatchError, require_records
from agents.scenario_factory.discovery.facts import goals
from agents.scenario_factory.error_location import schema_message, schema_pointer
from agents.scenario_factory.persistence import SfxScope

SCHEMA_CODES = {
    "missing": "sfx.spec.field_missing",
    "extra_forbidden": "sfx.spec.field_unknown",
}
INVALID_VALUE = "sfx.spec.value_invalid"
DIGEST_MISMATCH = "sfx.spec.digest_mismatch"
NO_GOAL = "sfx.spec.no_goal"
GOAL_WITHOUT_TRUTH = "sfx.spec.goal_without_acceptance_truth"
TRUTH_NOT_MEASURABLE = "sfx.spec.acceptance_truth_not_measurable"
REFERENCE_MISMATCH = "sfx.spec.discovery_ref_mismatch"

_PLACEHOLDERS = frozenset({"tbd", "tba", "todo", "n/a", "na", "none", "unknown", "later"})


@dataclass(frozen=True, slots=True, order=True)
class ValidationIssue:
    pointer: str
    code: str
    message: str


class SpecificationInvalidError(ValueError):
    def __init__(self, issues: tuple[ValidationIssue, ...]) -> None:
        super().__init__("; ".join(f"{issue.code} at '{issue.pointer}'" for issue in issues))
        self.issues = issues


def pointer(*parts: object) -> str:
    """RFC 6901 JSON pointer; no parts is the whole document."""
    return "".join(f"/{str(part).replace('~', '~0').replace('/', '~1')}" for part in parts)


def validate_specification(
    scope: SfxScope,
    document: Mapping[str, Any],
    *,
    problem: BusinessProblemStatement,
    discovery: DiscoveryRecord,
) -> tuple[ValidationIssue, ...]:
    """All findings, sorted; an empty tuple means valid. A foreign tenant is refused."""
    require_records(scope, problem, discovery)
    owner = {
        "tenant_id": discovery.tenant_id,
        "workspace_id": discovery.workspace_id,
        "work_item_id": discovery.work_item_id,
        "scenario_id": discovery.scenario_id,
    }
    for key, value in owner.items():
        if document.get(key) != value:
            raise ScopeMismatchError(f"specification {key} differs from the discovery record")

    issues = _goal_issues(document, problem, discovery)
    if discovery.problem_statement_ref != problem.artifact_ref():
        issues.append(
            ValidationIssue(
                pointer("discovery_record_ref"),
                REFERENCE_MISMATCH,
                "the discovery record was made for another problem statement",
            )
        )
    try:
        specification = BusinessScenarioSpecification.model_validate(dict(document))
    except ValidationError as exc:
        issues.extend(
            ValidationIssue(
                schema_pointer(BusinessScenarioSpecification, error["loc"]),
                SCHEMA_CODES.get(error["type"], INVALID_VALUE),
                schema_message(error),
            )
            for error in exc.errors()
        )
    else:
        if specification.discovery_record_ref != discovery.artifact_ref():
            issues.append(
                ValidationIssue(
                    pointer("discovery_record_ref"),
                    REFERENCE_MISMATCH,
                    "the specification does not reference this discovery record version",
                )
            )
        try:
            digest_matches = canonical_digest(specification) == specification.canonical_digest
        except CanonicalizationError:
            digest_matches = False
        if not digest_matches:
            issues.append(
                ValidationIssue(pointer("canonical_digest"), DIGEST_MISMATCH, "the digest does not match the content")
            )
    return tuple(sorted(set(issues)))


def require_valid_specification(
    scope: SfxScope,
    document: Mapping[str, Any],
    *,
    problem: BusinessProblemStatement,
    discovery: DiscoveryRecord,
) -> BusinessScenarioSpecification:
    issues = validate_specification(scope, document, problem=problem, discovery=discovery)
    if issues:
        raise SpecificationInvalidError(issues)
    return BusinessScenarioSpecification.model_validate(dict(document))


def _is_measurable(value: str) -> bool:
    text = value.strip().casefold().rstrip(".")
    return any(char.isalnum() for char in text) and text not in _PLACEHOLDERS


def _goal_issues(
    document: Mapping[str, Any],
    problem: BusinessProblemStatement,
    discovery: DiscoveryRecord,
) -> list[ValidationIssue]:
    stated = goals(problem, discovery.inferred_facts)
    if not stated:
        return [ValidationIssue(pointer("acceptance_criteria"), NO_GOAL, "no measurable goal was discovered")]
    raw = document.get("acceptance_criteria")
    criteria = raw if isinstance(raw, (list, tuple)) else ()
    issues: list[ValidationIssue] = []
    covered: set[str] = set()
    for index, item in enumerate(criteria):
        if not isinstance(item, Mapping):
            continue
        criterion_id, measured_by = item.get("criterion_id"), item.get("measured_by")
        if isinstance(criterion_id, str):
            covered.add(criterion_id)
        if not isinstance(measured_by, str) or not _is_measurable(measured_by):
            issues.append(
                ValidationIssue(
                    pointer("acceptance_criteria", index, "measured_by"),
                    TRUTH_NOT_MEASURABLE,
                    "the criterion states no way to measure it",
                )
            )
    issues.extend(
        ValidationIssue(
            pointer("acceptance_criteria"),
            GOAL_WITHOUT_TRUTH,
            f"stated goal {number} has no acceptance truth",
        )
        for number, goal_id in enumerate(stated, start=1)
        if goal_id not in covered
    )
    return issues
