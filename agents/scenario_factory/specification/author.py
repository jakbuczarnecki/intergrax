# © Artur Czarnecki. All rights reserved.

"""Deterministic composition of CON-03 from CON-01 and CON-02; the validator decides validity.

Group answers give one entry per line. Every value derived that way is marked ``INFERRED``
(not yet confirmed), with the cautious choice where the line says nothing: rules are
deterministic, decision points need approval, integrations only read and actors are people
(``stated``). A human edit replaces a whole field and is marked ``MANUAL_EDIT``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError

from agents.scenario_factory.contracts import (
    BusinessProblemStatement,
    BusinessScenarioSpecification,
    DiscoveryRecord,
    PrincipalRef,
)
from agents.scenario_factory.discovery.errors import DiscoveryError, require_records
from agents.scenario_factory.discovery.facts import acceptance_truth, answer_lines, goals, group_answers
from agents.scenario_factory.persistence import SfxScope

from .stated import read_actor_kind, read_direction
from .validator import require_valid_specification

EDITABLE_FIELDS = (
    "title",
    "objective",
    "actors",
    "inputs",
    "outputs",
    "business_rules",
    "decision_points",
    "integrations_required",
    "non_functional",
    "acceptance_criteria",
    "authority_level_requested",
)
#: Stated only by an edit: a drafted specification is of the process type and carries no type at all.
_OPTIONAL_FIELDS = ("scenario_type",)


def draft_specification(
    scope: SfxScope,
    problem: BusinessProblemStatement,
    discovery: DiscoveryRecord,
    *,
    artifact_id: str,
    version: int,
    scenario_slug: str,
    created_by: PrincipalRef,
    created_at: str,
    edits: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The editable, possibly invalid document; its digest is set only when it is well formed."""
    require_records(scope, problem, discovery)
    edits = dict(edits or {})
    unknown = set(edits) - set(EDITABLE_FIELDS) - set(_OPTIONAL_FIELDS)
    if unknown:
        raise DiscoveryError("sfx.spec.field_not_editable", f"not editable: {sorted(unknown)}")

    answers = {group: answer_lines(text) for group, text in group_answers(discovery.inferred_facts).items()}
    truth = acceptance_truth(discovery.inferred_facts)

    def lines(group: str) -> list[tuple[int, str]]:
        return list(enumerate(answers.get(group, []), start=1))

    content: dict[str, Any] = {
        "title": problem.business_objective[:200],
        "objective": problem.business_objective,
        "actors": [
            {"actor_id": f"ACT-{n:03d}", "role": text, "kind": read_actor_kind(text).kind}
            for n, text in lines("actors")
        ],
        "inputs": [
            {"input_id": f"IN-{n:03d}", "description": text, "data_classification": problem.data_classification}
            for n, text in lines("inputs")
        ],
        "outputs": [{"output_id": f"OUT-{n:03d}", "description": text} for n, text in lines("outputs")],
        "business_rules": [
            {"rule_id": f"BR-{n:03d}", "statement": text, "deterministic": True} for n, text in lines("business_rules")
        ],
        "decision_points": [
            {"decision_id": f"DP-{n:03d}", "description": text, "requires_human_approval": True}
            for n, text in lines("decision_points")
        ],
        "integrations_required": [
            {"integration_id": f"INT-{n:03d}", "purpose": text, "direction": read_direction(text).direction}
            for n, text in lines("integrations_required")
        ],
        "non_functional": {"latency_p95_target_ms": None, "volume_per_day": None},
        # A goal without truth gets no criterion; the validator then blocks on it.
        "acceptance_criteria": [
            {"criterion_id": goal_id, "statement": statement, "measured_by": truth[goal_id]}
            for goal_id, statement in goals(problem, discovery.inferred_facts).items()
            if goal_id in truth
        ],
        "authority_level_requested": "L1",
    }
    provenance = {name: "INFERRED" for name in EDITABLE_FIELDS}
    provenance.update(objective="ANSWERED", acceptance_criteria="ANSWERED")
    provenance.update(non_functional="DEFAULT", authority_level_requested="DEFAULT")
    for name, value in edits.items():
        content[name] = value
        provenance[name] = "MANUAL_EDIT"

    document: dict[str, Any] = {
        "schema_version": BusinessScenarioSpecification.SCHEMA_ID,
        "tenant_id": problem.tenant_id,
        "workspace_id": problem.workspace_id,
        "work_item_id": problem.work_item_id,
        "scenario_id": problem.scenario_id,
        "artifact_id": artifact_id,
        "version": version,
        "created_at": created_at,
        "created_by": created_by.model_dump(),
        "discovery_record_ref": discovery.artifact_ref().model_dump(),
        "scenario_slug": scenario_slug,
        "field_provenance": provenance,
        **content,
    }
    try:
        sealed = BusinessScenarioSpecification.sealed(**document)
    except ValidationError:
        return {**document, "canonical_digest": "sha256:" + "0" * 64}
    return sealed.model_dump(mode="json")


def compose_specification(
    scope: SfxScope,
    problem: BusinessProblemStatement,
    discovery: DiscoveryRecord,
    *,
    artifact_id: str,
    version: int,
    scenario_slug: str,
    created_by: PrincipalRef,
    created_at: str,
    edits: Mapping[str, Any] | None = None,
) -> BusinessScenarioSpecification:
    """The valid specification, or ``SpecificationInvalidError`` with pointers and codes."""
    document = draft_specification(
        scope,
        problem,
        discovery,
        artifact_id=artifact_id,
        version=version,
        scenario_slug=scenario_slug,
        created_by=created_by,
        created_at=created_at,
        edits=edits,
    )
    return require_valid_specification(scope, document, problem=problem, discovery=discovery)
