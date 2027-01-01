# © Artur Czarnecki. All rights reserved.

"""Opportunity assessment (CON-P-07, SFP-S8-05): what is worth doing, doing nothing included.

The criteria and their weights are a record of their own, stored before any ranking. Inputs are
points from 0 to 100 on the scales that record describes. A missing input spans the whole scale, so
it widens the score interval and never counts as zero. The ranking states no amount, price,
service level or return.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Annotated, Any, ClassVar, Final, Literal, Self

from pydantic import Field, ValidationError, model_validator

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
from ..discovery.root_cause import FindingRef
from ..persistence import SfxArtifactStore, SfxScope, sfx_artifact_id
from ..persistence.scope import OPPORTUNITY_ASSESSMENT_KIND, OPPORTUNITY_CRITERIA_KIND
from ..proof_level import require_proven
from ..services.errors import SfxError
from .contracts import InputSource

CriterionName = Literal["value", "cost", "effort", "risk"]
OptionKind = Literal["CHANGE", "NO_BUILD"]
AssessmentResult = Literal["BUILD", "NO_BUILD", "UNDECIDED"]
#: For ``value`` more points are better; for the other criteria more points are worse.
CRITERIA: Final[tuple[CriterionName, ...]] = ("value", "cost", "effort", "risk")
NO_COMMITMENT: Final = "This ranking is not a price, service level or return commitment."
_FULL: Final = 10_000
Points = Annotated[int, Field(ge=0, le=100)]
Score = Annotated[int, Field(ge=0, le=_FULL)]
Text = Annotated[str, bounded(500)]


class Criterion(SfxContractModel):
    name: CriterionName
    weight_bp: Annotated[int, Field(ge=1, le=_FULL)]
    zero_points_means: Text
    hundred_points_means: Text


class OpportunityCriteria(SfxArtifactRecord):
    """The criteria and weights of one assessment, recorded before the ranking."""

    SCHEMA_ID: ClassVar[str] = "sfx.opportunity_criteria.v1"

    schema_version: Literal["sfx.opportunity_criteria.v1"]
    criteria: Annotated[NonEmptyArrayOf[Criterion], sorted_set("name")]

    @model_validator(mode="after")
    def _complete(self) -> Self:
        if tuple(item.name for item in self.criteria) != tuple(sorted(CRITERIA)):
            raise ValueError(f"declare each of the criteria {', '.join(CRITERIA)} once")
        if sum(item.weight_bp for item in self.criteria) != _FULL:
            raise ValueError(f"the weights must add up to {_FULL} basis points")
        return self


class DeclaredPoints(SfxContractModel):
    low: Points
    high: Points
    source: InputSource
    reference: Identifier

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.low > self.high:
            raise ValueError("low must not exceed high")
        return self


class Opportunity(SfxContractModel):
    """One option; every criterion is stated, ``None`` where nothing is known."""

    option_id: Identifier
    kind: OptionKind
    title: Text
    finding_refs: Annotated[ArrayOf[FindingRef], sorted_set("finding_id")]
    root_cause_refs: Annotated[ArrayOf[ArtifactVersionRef], sorted_set("artifact_id")]
    value: DeclaredPoints | None
    cost: DeclaredPoints | None
    effort: DeclaredPoints | None
    risk: DeclaredPoints | None

    def points(self, name: CriterionName) -> DeclaredPoints | None:
        stated: dict[CriterionName, DeclaredPoints | None] = {
            "value": self.value,
            "cost": self.cost,
            "effort": self.effort,
            "risk": self.risk,
        }
        return stated[name]


class RankedOption(SfxContractModel):
    option_id: Identifier
    priority: Annotated[int, Field(ge=1)]
    #: Weighted score from 0 to 10000; the width is what the inputs do not settle.
    score_low: Score
    score_high: Score
    missing_inputs: ArrayOf[CriterionName]


def _score(criteria: Sequence[Criterion], option: Opportunity) -> tuple[int, int, tuple[CriterionName, ...]]:
    low = high = 0
    missing: list[CriterionName] = []
    for criterion in criteria:
        stated = option.points(criterion.name)
        if stated is None:
            missing.append(criterion.name)
            worst, best = 0, 100
        elif criterion.name == "value":
            worst, best = stated.low, stated.high
        else:
            worst, best = 100 - stated.high, 100 - stated.low
        low += criterion.weight_bp * worst
        high += criterion.weight_bp * best
    return low // 100, -(-high // 100), tuple(sorted(missing))


def rank(criteria: Sequence[Criterion], options: Sequence[Opportunity]) -> tuple[RankedOption, ...]:
    """Order by the middle of the interval; options with equal middles share a priority."""
    scored = [(option.option_id, *_score(criteria, option)) for option in options]
    scored.sort(key=lambda item: (-(item[1] + item[2]), item[0]))
    ranked: list[RankedOption] = []
    for position, (option_id, low, high, missing) in enumerate(scored, start=1):
        previous = ranked[-1] if ranked else None
        tied = previous is not None and previous.score_low + previous.score_high == low + high
        ranked.append(
            RankedOption(
                option_id=option_id,
                priority=previous.priority if previous is not None and tied else position,
                score_low=low,
                score_high=high,
                missing_inputs=missing,
            )
        )
    return tuple(ranked)


def conclude(ranking: Sequence[RankedOption], no_build_id: str) -> tuple[AssessmentResult, str | None]:
    """BUILD only when an option beats doing nothing for certain; NO_BUILD when none can."""
    doing_nothing = next(item for item in ranking if item.option_id == no_build_id)
    changes = [item for item in ranking if item.option_id != no_build_id]
    winner = next((item for item in changes if item.score_low > doing_nothing.score_high), None)
    if winner is not None:
        return "BUILD", winner.option_id
    if all(item.score_high <= doing_nothing.score_low for item in changes):
        return "NO_BUILD", no_build_id
    return "UNDECIDED", None


class OpportunityAssessment(SfxArtifactRecord):
    """SFX-CON-P-07. Ranked options under criteria recorded beforehand."""

    SCHEMA_ID: ClassVar[str] = "sfx.opportunity_assessment.v1"

    schema_version: Literal["sfx.opportunity_assessment.v1"]
    criteria_ref: ArtifactVersionRef
    options: Annotated[NonEmptyArrayOf[Opportunity], sorted_set("option_id")]
    ranking: NonEmptyArrayOf[RankedOption]
    result: AssessmentResult
    #: The option the result names; ``None`` while the inputs do not decide.
    result_option_id: Identifier | None

    @model_validator(mode="after")
    def _one_no_build(self) -> Self:
        kinds = [option.kind for option in self.options]
        if kinds.count("NO_BUILD") != 1 or len(kinds) < 2:
            raise ValueError("compare at least one change with exactly one NO_BUILD option")
        return self


def _invalid(error: ValidationError) -> SfxError:
    first = error.errors()[0]
    where = "/".join(str(part) for part in first["loc"])
    return SfxError("sfx.opportunity.invalid", first["msg"], pointer=f"/{where}")


class OpportunityService:
    def __init__(self, *, records: SfxArtifactStore) -> None:
        self._records = records

    def declare_criteria(
        self,
        scope: SfxScope,
        *,
        scenario_id: str,
        work_item_id: str,
        criteria: Sequence[Criterion],
        created_by: PrincipalRef,
        created_at: datetime,
    ) -> OpportunityCriteria:
        artifact_id = sfx_artifact_id(scenario_id, OPPORTUNITY_CRITERIA_KIND)
        envelope = self._envelope(scope, scenario_id, work_item_id, artifact_id, created_by, created_at)
        try:
            record = OpportunityCriteria.sealed(**envelope, criteria=tuple(criteria))
        except ValidationError as error:
            raise _invalid(error) from error
        current = self._records.current(scope, artifact_id, OpportunityCriteria)
        if current is not None and current.criteria == record.criteria:
            return current
        self._records.append_envelope(scope, record)
        return record

    def assess(
        self,
        scope: SfxScope,
        *,
        scenario_id: str,
        work_item_id: str,
        criteria_ref: ArtifactVersionRef,
        options: Sequence[Opportunity],
        created_by: PrincipalRef,
        created_at: datetime,
    ) -> OpportunityAssessment:
        """Rank under the stored criteria that ``criteria_ref`` names; refused without them."""
        criteria = self._stored_criteria(scope, scenario_id, criteria_ref)
        artifact_id = sfx_artifact_id(scenario_id, OPPORTUNITY_ASSESSMENT_KIND)
        envelope = self._envelope(scope, scenario_id, work_item_id, artifact_id, created_by, created_at)
        no_build = [option.option_id for option in options if option.kind == "NO_BUILD"]
        if len(no_build) != 1:
            raise SfxError("sfx.opportunity.no_build", "add exactly one NO_BUILD option to the comparison")
        ranking = rank(criteria.criteria, options)
        result, named = conclude(ranking, no_build[0])
        try:
            record = OpportunityAssessment.sealed(
                **envelope,
                criteria_ref=criteria_ref,
                options=tuple(options),
                ranking=ranking,
                result=result,
                result_option_id=named,
            )
        except ValidationError as error:
            raise _invalid(error) from error
        if datetime.fromisoformat(criteria.created_at) >= datetime.fromisoformat(record.created_at):
            raise SfxError("sfx.opportunity.criteria_late", "record the criteria before the ranking")
        current = self._records.current(scope, artifact_id, OpportunityAssessment)
        stamp = {"version", "created_at", "canonical_digest"}
        if current is not None and current.model_dump(exclude=stamp) == record.model_dump(exclude=stamp):
            return current
        self._records.append_envelope(scope, record)
        return record

    def _stored_criteria(self, scope: SfxScope, scenario_id: str, ref: ArtifactVersionRef) -> OpportunityCriteria:
        expected = sfx_artifact_id(scenario_id, OPPORTUNITY_CRITERIA_KIND)
        stored = None
        if ref.artifact_id == expected and ref.schema_id == OpportunityCriteria.SCHEMA_ID:
            stored = self._records.get(scope, expected, ref.version, OpportunityCriteria)
        if stored is None or stored.canonical_digest != ref.canonical_digest:
            raise SfxError(
                "sfx.opportunity.criteria_missing",
                "declare the criteria of this scenario first and rank under that version",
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


def render_opportunity_assessment(record: OpportunityAssessment) -> str:
    """The ranked list for a reader; what was not stated is reported as not measured."""
    record.verify_digest()
    require_proven(record.SCHEMA_ID, record.model_dump(mode="json", by_alias=True))
    titles = {option.option_id: " ".join(option.title.split()) for option in record.options}
    named = "" if record.result_option_id is None else f" ({titles[record.result_option_id]})"
    lines = [f"Result: {record.result}{named}", f"Criteria version: {record.criteria_ref.version}"]
    for item in record.ranking:
        line = f"{item.priority}. {titles[item.option_id]}: score {item.score_low}-{item.score_high}"
        if item.missing_inputs:
            line += f"; not measured: {', '.join(item.missing_inputs)}"
        lines.append(line)
    lines.append(NO_COMMITMENT)
    return "\n".join(lines) + "\n"
