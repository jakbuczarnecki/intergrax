# © Artur Czarnecki. All rights reserved.

"""Solution strategy comparison (CON-P-08, SFP-S8-06): which class of solution, if any.

Criteria are a record of their own, stored before the comparison. Doing nothing is always one of
the compared classes. The comparison chooses nothing; a person does (``strategy_decision``).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Annotated, Any, ClassVar, Literal, Self

from pydantic import ValidationError, model_validator

from ..contracts.base import (
    ArrayOf,
    ArtifactVersionRef,
    Identifier,
    NonEmptyArrayOf,
    PrincipalRef,
    SfxArtifactRecord,
    SfxContractModel,
    bounded,
    sorted_set,
)
from ..persistence import SfxArtifactStore, SfxScope, sfx_artifact_id
from ..persistence.scope import STRATEGY_COMPARISON_KIND, STRATEGY_CRITERIA_KIND
from ..proof_level import require_proven
from ..services.errors import SfxError

SolutionClass = Literal[
    "PROCESS_CHANGE",
    "CONFIGURATION",
    "RULES",
    "API_INTEGRATION",
    "CLASSIC_SOFTWARE",
    "RETRIEVAL",
    "AGENT",
    "HYBRID",
    "NO_BUILD",
]
Verdict = Literal["MEETS", "PARTLY", "FAILS", "NOT_ASSESSED"]
Text = Annotated[str, bounded(2000)]
_STAMP = {"version", "created_at", "canonical_digest"}


class StrategyCriterion(SfxContractModel):
    criterion_id: Identifier
    statement: Text


class Judgement(SfxContractModel):
    criterion_id: Identifier
    verdict: Verdict
    basis: Text


class StrategyOption(SfxContractModel):
    solution_class: SolutionClass
    summary: Text
    judgements: Annotated[NonEmptyArrayOf[Judgement], sorted_set("criterion_id")]

    @model_validator(mode="after")
    def _compared(self) -> Self:
        if all(item.verdict == "NOT_ASSESSED" for item in self.judgements):
            raise ValueError(f"{self.solution_class} is assessed on no criterion; assess it or leave it out")
        return self


class StrategyCriteria(SfxArtifactRecord):
    """The criteria of one comparison, recorded before it."""

    SCHEMA_ID: ClassVar[str] = "sfx.strategy_criteria.v1"

    schema_version: Literal["sfx.strategy_criteria.v1"]
    criteria: Annotated[NonEmptyArrayOf[StrategyCriterion], sorted_set("criterion_id")]


class SolutionStrategyComparison(SfxArtifactRecord):
    """SFX-CON-P-08. At least two solution classes on the same predeclared criteria."""

    SCHEMA_ID: ClassVar[str] = "sfx.solution_strategy_comparison.v1"

    schema_version: Literal["sfx.solution_strategy_comparison.v1"]
    criteria_ref: ArtifactVersionRef
    opportunity_refs: Annotated[ArrayOf[ArtifactVersionRef], sorted_set("artifact_id")]
    options: Annotated[NonEmptyArrayOf[StrategyOption], sorted_set("solution_class")]

    @model_validator(mode="after")
    def _at_least_two(self) -> Self:
        classes = [option.solution_class for option in self.options]
        if "NO_BUILD" not in classes or len(classes) < 2:
            raise ValueError("compare NO_BUILD with at least one other solution class")
        return self


def _invalid(error: ValidationError) -> SfxError:
    first = error.errors()[0]
    where = "/".join(str(part) for part in first["loc"])
    return SfxError("sfx.strategy.invalid", first["msg"], pointer=f"/{where}")


class StrategyService:
    """Stores criteria and comparisons; the decision is ``StrategyDecisionService``."""

    def __init__(self, *, records: SfxArtifactStore) -> None:
        self._records = records

    def declare_criteria(
        self,
        scope: SfxScope,
        *,
        scenario_id: str,
        work_item_id: str,
        criteria: Sequence[StrategyCriterion],
        created_by: PrincipalRef,
        created_at: datetime,
    ) -> StrategyCriteria:
        artifact_id = sfx_artifact_id(scenario_id, STRATEGY_CRITERIA_KIND)
        envelope = self._envelope(scope, scenario_id, work_item_id, artifact_id, created_by, created_at)
        try:
            record = StrategyCriteria.sealed(**envelope, criteria=tuple(criteria))
        except ValidationError as error:
            raise _invalid(error) from error
        current = self._records.current(scope, artifact_id, StrategyCriteria)
        if current is not None and current.criteria == record.criteria:
            return current
        self._records.append_envelope(scope, record)
        return record

    def compare(
        self,
        scope: SfxScope,
        *,
        scenario_id: str,
        work_item_id: str,
        criteria_ref: ArtifactVersionRef,
        opportunity_refs: Sequence[ArtifactVersionRef],
        options: Sequence[StrategyOption],
        created_by: PrincipalRef,
        created_at: datetime,
    ) -> SolutionStrategyComparison:
        criteria = self._stored_criteria(scope, scenario_id, criteria_ref)
        declared = {item.criterion_id for item in criteria.criteria}
        for option in options:
            if {item.criterion_id for item in option.judgements} != declared:
                raise SfxError(
                    "sfx.strategy.criteria_mismatch",
                    f"judge {option.solution_class} on exactly the declared criteria: {', '.join(sorted(declared))}",
                    pointer="/options",
                )
        artifact_id = sfx_artifact_id(scenario_id, STRATEGY_COMPARISON_KIND)
        envelope = self._envelope(scope, scenario_id, work_item_id, artifact_id, created_by, created_at)
        try:
            record = SolutionStrategyComparison.sealed(
                **envelope,
                criteria_ref=criteria_ref,
                opportunity_refs=tuple(opportunity_refs),
                options=tuple(options),
            )
        except ValidationError as error:
            raise _invalid(error) from error
        if datetime.fromisoformat(criteria.created_at) >= datetime.fromisoformat(record.created_at):
            raise SfxError("sfx.strategy.criteria_late", "record the criteria before the comparison")
        current = self._records.current(scope, artifact_id, SolutionStrategyComparison)
        if current is not None and current.model_dump(exclude=_STAMP) == record.model_dump(exclude=_STAMP):
            return current
        self._records.append_envelope(scope, record)
        return record

    def _stored_criteria(self, scope: SfxScope, scenario_id: str, ref: ArtifactVersionRef) -> StrategyCriteria:
        expected = sfx_artifact_id(scenario_id, STRATEGY_CRITERIA_KIND)
        stored = None
        if ref.artifact_id == expected and ref.schema_id == StrategyCriteria.SCHEMA_ID:
            stored = self._records.get(scope, expected, ref.version, StrategyCriteria)
        if stored is None or stored.canonical_digest != ref.canonical_digest:
            raise SfxError(
                "sfx.strategy.criteria_missing",
                "declare the criteria of this scenario first and compare under that version",
                pointer="/criteria_ref",
            )
        return stored

    def _envelope(
        self,
        scope: SfxScope,
        scenario_id: str,
        work_item_id: str,
        artifact_id: str,
        created_by: PrincipalRef,
        created_at: datetime,
    ) -> dict[str, Any]:
        return {
            "tenant_id": scope.tenant_id,
            "workspace_id": scope.workspace_id,
            "work_item_id": work_item_id,
            "scenario_id": scenario_id,
            "artifact_id": artifact_id,
            "version": self._records.current_version_number(scope, artifact_id) + 1,
            "created_at": created_at.isoformat(),
            "created_by": created_by,
        }


def render_strategy_comparison(record: SolutionStrategyComparison) -> str:
    """The compared classes for the person who decides; it recommends none."""
    record.verify_digest()
    require_proven(record.SCHEMA_ID, record.model_dump(mode="json", by_alias=True))
    lines = [f"Criteria version: {record.criteria_ref.version}"]
    for option in record.options:
        lines.append(f"{option.solution_class}: {' '.join(option.summary.split())}")
        lines.extend(
            f"  {item.criterion_id}: {item.verdict} - {' '.join(item.basis.split())}" for item in option.judgements
        )
    return "\n".join(lines) + "\n"
