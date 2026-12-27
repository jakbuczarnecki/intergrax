# © Artur Czarnecki. All rights reserved.

"""Planner inputs: acceptance truth and the planning request.

The request is strict and forbids extra members and has no member for a generated package,
code or test result, so oracles cannot depend on what engineering produced (R2-W4-02).
"""

from __future__ import annotations

from typing import Annotated, Literal

from agents.scenario_factory.contracts import (
    ArrayOf,
    ArtifactVersionRef,
    BusinessScenarioSpecification,
    EvalSuite,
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


class CriterionTruth(SfxContractModel):
    """Business oracle of one acceptance criterion plus its negative and adversarial cases."""

    criterion_id: Identifier
    oracle: TruthCase | None
    adversarial_cases: Annotated[ArrayOf[TruthCase], sorted_set("case_id")] = ()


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
