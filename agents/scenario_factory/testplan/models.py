# © Artur Czarnecki. All rights reserved.

"""Planner inputs: acceptance truth and the planning request.

The request is strict and forbids extra members and has no member for a generated package,
code or test result, so oracles cannot depend on what engineering produced (R2-W4-02).
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import SerializerFunctionWrapHandler, model_serializer

from agents.scenario_factory.contracts import (
    ArrayOf,
    ArtifactVersionRef,
    BusinessScenarioSpecification,
    EvalSuite,
    ExpectedHandling,
    Identifier,
    NonEmptyArrayOf,
    PositiveInt,
    PrincipalRef,
    ScenarioBlueprint,
    SfxContractModel,
    Slug,
    Timestamp,
)
from agents.scenario_factory.contracts.base import bounded, sorted_set

CaseText = Annotated[str, bounded(2000)]


class TruthCase(SfxContractModel):
    """One case stated by the acceptance truth: input fixture and required outcome."""

    case_id: Slug
    kind: Literal["POSITIVE", "NEGATIVE", "SECURITY", "PERFORMANCE", "EVAL"]
    description: CaseText
    fixture_ref: Identifier | None
    expected_outcome: CaseText
    #: Ids of the business rules and decision points this case checks, as its author states them.
    requirement_ids: Annotated[ArrayOf[Identifier], sorted_set()] = ()
    #: What should happen, as the author states it; ``None``: not stated.
    expected_handling: ExpectedHandling | None = None

    # No return annotation: it would replace the published JSON schema of the model.
    @model_serializer(mode="wrap")
    def _omit_no_requirements(self, handler: SerializerFunctionWrapHandler):
        data = handler(self)
        if not self.requirement_ids:
            data.pop("requirement_ids", None)
        if self.expected_handling is None:
            data.pop("expected_handling", None)
        return data


class CriterionTruth(SfxContractModel):
    """Business oracle of one acceptance criterion plus its further, negative and adversarial cases."""

    criterion_id: Identifier
    oracle: TruthCase | None
    adversarial_cases: Annotated[ArrayOf[TruthCase], sorted_set("case_id")] = ()
    #: More measured inputs of the same criterion: POSITIVE, EVAL or PERFORMANCE cases.
    further_cases: Annotated[ArrayOf[TruthCase], sorted_set("case_id")] = ()

    def stated_cases(self) -> tuple[TruthCase, ...]:
        oracle = () if self.oracle is None else (self.oracle,)
        return oracle + self.further_cases + self.adversarial_cases

    # No return annotation: it would replace the published JSON schema of the model.
    @model_serializer(mode="wrap")
    def _omit_no_further_cases(self, handler: SerializerFunctionWrapHandler):
        # A truth without further cases keeps the canonical digest it had before the member.
        data = handler(self)
        if not self.further_cases:
            data.pop("further_cases", None)
        return data


class AcceptanceTruth(SfxContractModel):
    """Acceptance truth of exactly one specification version (pinned by digest)."""

    specification_ref: ArtifactVersionRef
    criteria: Annotated[NonEmptyArrayOf[CriterionTruth], sorted_set("criterion_id")]
    eval_suites: Annotated[ArrayOf[EvalSuite], sorted_set("suite_id")] = ()


class PlanningRequest(SfxContractModel):
    """Everything the planner may read; ``created_*`` are given so the plan is reproducible."""

    specification: BusinessScenarioSpecification
    blueprint: ScenarioBlueprint
    acceptance_truth: AcceptanceTruth
    created_at: Timestamp
    created_by: PrincipalRef
    version: PositiveInt = 1
