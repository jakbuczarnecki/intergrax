# © Artur Czarnecki. All rights reserved.

"""CON of SFP-S15-02: the record of a scenario description taken over into the factory."""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal

from pydantic import model_validator

from ..contracts import (
    ArrayOf,
    Digest,
    Identifier,
    NonEmptyArrayOf,
    PositiveInt,
    PrincipalRef,
    SfxContractModel,
    SfxRecord,
    Slug,
)
from ..contracts.base import bounded, sorted_set
from ..discovery.facts import ALL_GROUPS

#: Parts every record answers for: the problem, the objective and the eight discovery groups.
REQUIRED_GROUPS = ("problem", "objective", *ALL_GROUPS)
#: Parts whose statements are things the scenario needs from a capability.
NEED_GROUPS = ("inputs", "outputs", "business_rules", "decision_points", "integrations_required")

StatementGroup = Literal[
    "problem",
    "objective",
    "story",
    "conditions",
    "actors",
    "inputs",
    "outputs",
    "business_rules",
    "decision_points",
    "integrations_required",
    "non_functional",
    "acceptance_criteria",
    "unclassified",
]
Outcome = Literal[
    "direct_reuse",
    "realization_required",
    "missing_capability",
    "blocked",
    "scope_unavailable",
    "unavailable",
    "conflict",
    "incomplete",
]


class TakeoverSource(SfxContractModel):
    source_id: Identifier
    origin: Annotated[str, bounded(512)]
    content_digest: Digest


class TakeoverStatement(SfxContractModel):
    statement_id: Identifier
    group: StatementGroup
    text: Annotated[str, bounded(2000)]
    source_id: Identifier
    section: Annotated[str, bounded(200, min_length=0)]
    line_start: PositiveInt
    line_end: PositiveInt


class OpenQuestion(SfxContractModel):
    question_id: Identifier
    group: StatementGroup
    text: Annotated[str, bounded(2000)]


class CapabilityNeed(SfxContractModel):
    statement_id: Identifier
    outcome: Outcome
    capability_id: Identifier | None


class NotTaken(SfxContractModel):
    source_id: Identifier
    reason: Literal["UNRECOGNIZED_SECTION", "EXPECTED_RESULT_WITHHELD", "FENCED_BLOCK", "PLACEHOLDER"]
    line_start: PositiveInt
    line_end: PositiveInt


class ScenarioTakeoverRecord(SfxRecord):
    """A scenario continued in the factory from its description; code is never part of it."""

    SCHEMA_ID: ClassVar[str] = "sfx.scenario_takeover_record.v1"

    schema_version: Literal["sfx.scenario_takeover_record.v1"]
    tenant_id: Identifier
    workspace_id: Identifier
    scenario_name: Slug
    given_by: PrincipalRef
    content_screening: Literal["MALWARE_SCAN_CLEAN", "MALWARE_SCAN_NOT_MEASURED"]
    sources: Annotated[NonEmptyArrayOf[TakeoverSource], sorted_set("source_id")]
    statements: ArrayOf[TakeoverStatement]
    open_questions: ArrayOf[OpenQuestion]
    #: ``NOT_MEASURED``: nothing was searched, so no capability is proven missing or present.
    capability_match: Literal["MEASURED", "NOT_MEASURED"]
    capability_needs: ArrayOf[CapabilityNeed]
    not_taken: ArrayOf[NotTaken]

    @model_validator(mode="after")
    def _sources_and_questions_are_complete(self) -> ScenarioTakeoverRecord:
        sources = {item.source_id for item in self.sources}
        ids = {item.statement_id for item in self.statements}
        if len(ids) != len(self.statements):
            raise ValueError("statement ids must be unique")
        if any(item.source_id not in sources for item in (*self.statements, *self.not_taken)):
            raise ValueError("every statement names a source of the record")
        if any(item.line_end < item.line_start for item in (*self.statements, *self.not_taken)):
            raise ValueError("a line range ends after it starts")
        answered = {item.group for item in self.statements} | {item.group for item in self.open_questions}
        if set(REQUIRED_GROUPS) - answered:
            raise ValueError("what the text does not state is an open question")
        if any(item.statement_id not in ids for item in self.capability_needs):
            raise ValueError("a capability need comes from a statement of the record")
        return self

    def missing_capabilities(self) -> tuple[CapabilityNeed, ...]:
        """Needs that no catalog capability is proven to serve."""
        return tuple(item for item in self.capability_needs if item.capability_id is None)
