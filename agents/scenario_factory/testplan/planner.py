# © Artur Czarnecki. All rights reserved.

"""Deterministic planner: approved blueprint and specification to CON-07.

No model takes part. Case texts come only from the acceptance truth; the blueprint
contributes its reference and authority level, never an expected outcome.
"""

from __future__ import annotations

from collections.abc import Mapping

from pydantic import ValidationError

from agents.scenario_factory.contracts import (
    BusinessScenarioSpecification,
    ScenarioBlueprint,
    ScenarioTestPlan,
    TestCase,
)
from agents.scenario_factory.discovery.errors import ScopeMismatchError, require_records
from agents.scenario_factory.error_location import schema_pointer
from agents.scenario_factory.persistence import SfxScope, sfx_artifact_id
from agents.scenario_factory.resolution import specification_requirement_ids

from .errors import (
    AcceptanceTruthError,
    NegativeCasesMissingError,
    OracleMissingError,
    PlanningInputError,
)
from .models import AcceptanceTruth, CriterionTruth, PlanningRequest, TruthCase

TEST_PLAN_KIND = "test-plan"
_NEGATIVE_KINDS = frozenset({"NEGATIVE", "SECURITY"})
_FURTHER_KINDS = frozenset({"POSITIVE", "EVAL", "PERFORMANCE"})


def parse_planning_request(payload: Mapping[str, object]) -> PlanningRequest:
    """Admit a raw request; any unexpected member (a package, code, results) is refused."""
    if payload.get("acceptance_truth") is None:
        raise AcceptanceTruthError("sfx.testplan.truth_missing", "acceptance truth is required")
    try:
        return PlanningRequest.model_validate(dict(payload))
    except ValidationError as error:
        pointers = ", ".join(schema_pointer(PlanningRequest, item["loc"]) or "/" for item in error.errors())
        raise PlanningInputError("sfx.testplan.input_invalid", f"refused planning input at: {pointers}") from None


def _require_exact_types(request: PlanningRequest) -> None:
    # A subclass could carry extra members past the contract (pydantic does not revalidate it).
    if (
        type(request) is not PlanningRequest
        or type(request.specification) is not BusinessScenarioSpecification
        or type(request.blueprint) is not ScenarioBlueprint
        or type(request.acceptance_truth) is not AcceptanceTruth
    ):
        raise PlanningInputError("sfx.testplan.input_invalid", "planner inputs must be the exact contract types")


def _require_consistent(scope: SfxScope, request: PlanningRequest) -> None:
    specification, blueprint = request.specification, request.blueprint
    require_records(scope, specification, blueprint)
    if blueprint.scenario_slug != specification.scenario_slug:
        raise ScopeMismatchError("blueprint and specification describe different scenarios")
    if blueprint.specification_ref != specification.artifact_ref():
        raise PlanningInputError(
            "sfx.testplan.blueprint_stale",
            "blueprint was composed from another specification version",
        )
    if blueprint.scenario_type != specification.scenario_type:
        raise PlanningInputError(
            "sfx.testplan.scenario_type",
            "blueprint and specification state different scenario types; compose the blueprint again",
        )
    if request.acceptance_truth.specification_ref != specification.artifact_ref():
        raise AcceptanceTruthError("sfx.testplan.truth_stale", "acceptance truth belongs to another specification")


def _require_oracles(request: PlanningRequest) -> tuple[CriterionTruth, ...]:
    criteria = request.acceptance_truth.criteria
    declared = {item.criterion_id for item in request.specification.acceptance_criteria}
    unknown = sorted({item.criterion_id for item in criteria} - declared)
    if unknown:
        raise AcceptanceTruthError("sfx.testplan.criterion_unknown", f"truth names {len(unknown)} undeclared criteria")
    covered = {item.criterion_id for item in criteria if item.oracle is not None}
    missing = sorted(declared - covered)
    if missing:
        raise OracleMissingError("sfx.testplan.oracle_missing", f"{len(missing)} acceptance criteria have no oracle")
    if any(all(case.kind == "PERFORMANCE" for case in item.stated_cases()) for item in criteria):
        raise OracleMissingError(
            "sfx.testplan.oracle_not_judged",
            "a criterion has only PERFORMANCE cases; they are measured and never judged, so it could not pass",
        )
    known = {
        *specification_requirement_ids(request.specification),
        *(item.actor_id for item in request.specification.actors),
    }
    if any(not known.issuperset(case.requirement_ids) for item in criteria for case in item.stated_cases()):
        raise PlanningInputError(
            "sfx.testplan.requirement_unknown", "a case names a requirement the specification does not have"
        )
    return criteria


def _cases(truth: CriterionTruth) -> tuple[TruthCase, ...]:
    for case in truth.adversarial_cases:
        if case.kind not in _NEGATIVE_KINDS:
            raise PlanningInputError(
                "sfx.testplan.adversarial_kind",
                "an adversarial case must be NEGATIVE or SECURITY",
            )
    if any(case.kind not in _FURTHER_KINDS for case in truth.further_cases):
        raise PlanningInputError("sfx.testplan.further_kind", "a further case must be POSITIVE, EVAL or PERFORMANCE")
    cases = truth.stated_cases()
    if len({case.case_id for case in cases}) != len(cases):
        raise PlanningInputError("sfx.testplan.case_duplicate", "a criterion repeats a case_id")
    return cases


def planned_case(criterion_id: str, case: TruthCase) -> TestCase:
    """The one plan case of a truth case; the evaluation rebuilds the plan with the same rule."""
    return TestCase(
        test_id=f"{criterion_id}:{case.case_id}",
        kind=case.kind,
        description=case.description,
        fixture_ref=case.fixture_ref,
        expected_outcome=case.expected_outcome,
        acceptance_criterion_ids=(criterion_id,),
        requirement_ids=case.requirement_ids,
        expected_handling=case.expected_handling,
    )


def plan_scenario_tests(scope: SfxScope, request: PlanningRequest) -> ScenarioTestPlan:
    """Build the sealed test plan, or refuse with a typed error."""
    _require_exact_types(request)
    _require_consistent(scope, request)
    blueprint = request.blueprint
    if blueprint.authority_level not in ("L1", "L2"):
        raise PlanningInputError("sfx.testplan.authority_level", "a sandbox test plan needs authority L1 or L2")
    test_cases = [
        planned_case(truth.criterion_id, case) for truth in _require_oracles(request) for case in _cases(truth)
    ]
    if not any(case.kind in _NEGATIVE_KINDS for case in test_cases):
        raise NegativeCasesMissingError("sfx.testplan.negatives_missing", "a plan needs negative or adversarial cases")
    return ScenarioTestPlan.sealed(
        tenant_id=blueprint.tenant_id,
        workspace_id=blueprint.workspace_id,
        work_item_id=blueprint.work_item_id,
        scenario_id=blueprint.scenario_id,
        artifact_id=sfx_artifact_id(blueprint.scenario_id, TEST_PLAN_KIND),
        version=request.version,
        created_at=request.created_at,
        created_by=request.created_by,
        blueprint_ref=blueprint.artifact_ref(),
        test_cases=test_cases,
        eval_suites=request.acceptance_truth.eval_suites,
        authority_level=blueprint.authority_level,
        scenario_type=blueprint.scenario_type,
    )
