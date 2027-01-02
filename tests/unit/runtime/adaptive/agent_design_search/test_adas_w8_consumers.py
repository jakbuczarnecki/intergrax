# © Artur Czarnecki. All rights reserved.

"""AHE-W8-01..03: consumer contracts, scenario design advice and II-W7 evidence mapping."""

from __future__ import annotations

import pytest
from intergrax.runtime.adaptive.agent_design_search.consumer_contracts import (
    CONSUMER_CONTRACTS,
    ConsumerContractError,
    ConsumerEvidenceClass,
    EvidenceSupply,
    IntelligenceEvidenceMap,
    IntelligencePackage,
    ScenarioDesignRequest,
    W7EvidenceReference,
)
from intergrax.runtime.adaptive.agent_design_search.experience_memory import ExperienceRecall
from intergrax.runtime.adaptive.agent_design_search.intelligence_evidence import map_intelligence_evidence
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import (
    ArmEvidence,
    CriterionPreference,
    SelectionCriterion,
    SelectionPolicy,
)
from intergrax.runtime.adaptive.agent_design_search.resource_economics import (
    AdasResourceRecommendation,
    AdasTaskTrial,
)
from intergrax.runtime.adaptive.agent_design_search.scenario_design import (
    ScenarioResourceQuestion,
    advise_scenario_design,
)
from pydantic import ValidationError
from scripts.qualification.ahe_w8.reference_scenario import (
    TENANT,
    _stand_in_run,
    reference_dataset,
    run_reference_scenario,
)
from tests.unit.runtime.adaptive.agent_design_search import test_experience as experience_lab
from tests.unit.runtime.adaptive.agent_design_search import test_w6_promotion as promotion_lab

pytestmark = pytest.mark.unit

_SCOPE = {"tenant_id": "tenant-a", "workspace_id": "ws-a"}


def _supply(result: IntelligenceEvidenceMap) -> dict[IntelligencePackage, EvidenceSupply]:
    return {item.package: item.supply for item in result.packages}


def _gaps(result: IntelligenceEvidenceMap, package: IntelligencePackage) -> tuple[str, ...]:
    return next(item.gaps for item in result.packages if item.package is package)


def _w7(**changes: object) -> W7EvidenceReference:
    values: dict[str, object] = {
        "tenant_id": "tenant-a",
        "protocol_digest": "p",
        "evidence_digest": "e",
        "evidence_class": ConsumerEvidenceClass.MEASURED,
        "protocol_approved": True,
    }
    return W7EvidenceReference.model_validate({**values, **changes})


def test_consumer_contract_fields_are_stable() -> None:
    assert {model.__name__: tuple(model.model_fields) for model in CONSUMER_CONTRACTS} == {
        "ScenarioDesignRequest": (
            "contract_version",
            "tenant_id",
            "scenario_ref",
            "dataset",
            "policy",
            "baseline",
            "candidates",
        ),
        "ScenarioDesignAdvice": (
            "contract_version",
            "authorizes_execution",
            "authorizes_promotion",
            "tenant_id",
            "scenario_ref",
            "policy_digest",
            "decision",
            "resource_recommendation",
        ),
        "W7EvidenceReference": (
            "tenant_id",
            "protocol_digest",
            "evidence_digest",
            "evidence_class",
            "protocol_approved",
        ),
        "IntelligencePackageEvidence": ("package", "supply", "references", "gaps", "w7_evidence"),
        "IntelligenceEvidenceMap": (
            "contract_version",
            "closes_intelligence_packages",
            "tenant_id",
            "workspace_id",
            "packages",
            "limitations",
        ),
    }


def test_contracts_cannot_claim_authority_or_carry_unknown_fields() -> None:
    advice = run_reference_scenario().advice
    for change in ({"authorizes_execution": True}, {"authorizes_promotion": True}, {"extra": 1}):
        with pytest.raises(ValidationError):
            type(advice).model_validate({**advice.model_dump(), **change})


def _request(**changes: object) -> ScenarioDesignRequest:
    dataset = reference_dataset()
    values: dict[str, object] = {
        "tenant_id": TENANT,
        "scenario_ref": "consumer:refunds",
        "dataset": dataset,
        "policy": SelectionPolicy(priority=(CriterionPreference(criterion=SelectionCriterion.QUALITY),)),
        "baseline": ArmEvidence(arm_id="baseline", run=_stand_in_run("baseline", dataset, "0" * 40)),
        "candidates": (ArmEvidence(arm_id="new", run=_stand_in_run("limit_and_damage", dataset, "0" * 40)),),
    }
    return ScenarioDesignRequest.model_validate({**values, **changes})


def _resources(task_id: str) -> ScenarioResourceQuestion:
    trial = AdasTaskTrial(
        task_id=task_id,
        execution_id="execution-1",
        model_ref="model-a",
        tool_ids=frozenset(),
        verification=None,
        tokens_consumed=10.0,
        monetary_consumed=0.1,
    )
    return ScenarioResourceQuestion(
        trials=(trial,),
        admitted_models=frozenset({"model-a"}),
        admitted_tools=frozenset(),
        min_tasks=1,
        min_success_rate=1.0,
    )


def test_scenario_advice_selects_and_abstains_on_unverified_resources() -> None:
    request = _request()
    task_id = request.dataset.scenarios[0].scenario_id
    advice = advise_scenario_design(request, blinding_salt=b"ahe-w8-test-salt", resources=_resources(task_id))
    assert advice.decision.selected_arm_id == "new"
    assert advice.resource_recommendation is not None
    assert advice.resource_recommendation.abstain_reason is not None
    assert type(advice).model_validate_json(advice.model_dump_json()).scenario_ref == "consumer:refunds"


def test_scenario_advice_rejects_foreign_tenant_and_foreign_task() -> None:
    with pytest.raises(ValueError):
        advise_scenario_design(_request(tenant_id="other"), blinding_salt=b"ahe-w8-test-salt")
    with pytest.raises(ConsumerContractError):
        advise_scenario_design(_request(), blinding_salt=b"ahe-w8-test-salt", resources=_resources("elsewhere"))


async def test_experience_supplies_outcome_pattern_and_retention_references() -> None:
    world = experience_lab._world()
    _, reference = await experience_lab._published(world)
    recall: ExperienceRecall = world.memory.recall(experience_lab._IDENTITY, experience_lab._query())
    assert recall.experiences

    result = map_intelligence_evidence(
        archive=world.archive, candidate_ids=(reference.candidate_id,), recall=recall, w7=_w7(), **_SCOPE
    )

    supply = _supply(result)
    assert supply[IntelligencePackage.II_W7_01] is EvidenceSupply.SUPPLIED
    assert supply[IntelligencePackage.II_W7_03] is EvidenceSupply.SUPPLIED
    # Composition evidence does not exist, so patterns are never complete.
    assert supply[IntelligencePackage.II_W7_02] is not EvidenceSupply.SUPPLIED
    assert supply[IntelligencePackage.II_W7_05] is EvidenceSupply.MISSING
    assert result.closes_intelligence_packages is False
    with pytest.raises(ConsumerContractError):
        map_intelligence_evidence(archive=world.archive, recall=recall, tenant_id="tenant-a", workspace_id="ws-b")
    with pytest.raises(ConsumerContractError):
        map_intelligence_evidence(
            archive=world.archive, candidate_ids=(reference.candidate_id,), tenant_id="tenant-b", workspace_id="ws-a"
        )


async def test_governed_operations_and_w7_evidence() -> None:
    world = await promotion_lab._world()
    activation = promotion_lab._activate(world)
    rollback = world.rollback(activation)
    bridge_archive = experience_lab.InMemoryAgentDesignArchive()
    journal = world.bridge.journal
    operation_ids = (activation.operation_id, rollback.operation_id)

    def mapped(w7: W7EvidenceReference | None, ids: tuple[str, ...] = operation_ids) -> IntelligenceEvidenceMap:
        return map_intelligence_evidence(archive=bridge_archive, journal=journal, operation_ids=ids, w7=w7, **_SCOPE)

    complete = mapped(_w7())
    assert _supply(complete)[IntelligencePackage.II_W7_05] is EvidenceSupply.SUPPLIED
    assert _supply(complete)[IntelligencePackage.II_W7_06] is EvidenceSupply.SUPPLIED
    for weak in (None, _w7(evidence_class=ConsumerEvidenceClass.SYNTHETIC), _w7(protocol_approved=False)):
        assert _gaps(mapped(weak), IntelligencePackage.II_W7_06) == ("w7_measured_evidence_under_approved_protocol",)
    assert _gaps(mapped(_w7(), (activation.operation_id,)), IntelligencePackage.II_W7_06) == ("rollback_evidence",)
    shadow = world.evidence.stages[promotion_lab.PromotionStage.SHADOW]
    assert _gaps(mapped(_w7(), (shadow,)), IntelligencePackage.II_W7_06) == (
        "promotion_evidence",
        "rollback_evidence",
    )
    assert _gaps(mapped(_w7(), (shadow, rollback.operation_id)), IntelligencePackage.II_W7_06) == (
        "promotion_evidence",
        "rollback_evidence",
    )
    with pytest.raises(ConsumerContractError):
        mapped(_w7(tenant_id="tenant-b"))
    with pytest.raises(ConsumerContractError):
        mapped(None, ("unknown-operation",))
    with pytest.raises(ConsumerContractError):
        map_intelligence_evidence(archive=bridge_archive, operation_ids=operation_ids, **_SCOPE)


def test_recommendations_count_only_when_evidence_backed() -> None:
    backed = AdasResourceRecommendation(
        model_ref="model-a",
        tool_ids=frozenset(),
        cost_per_verified_success=0.1,
        success_rate=1.0,
        evidence_execution_ids=("execution-1",),
    )
    abstained = AdasResourceRecommendation(None, None, None, None, (), "no verified success")
    archive = experience_lab.InMemoryAgentDesignArchive()
    hollow = AdasResourceRecommendation(None, None, None, None, ())
    cases = ((backed, EvidenceSupply.SUPPLIED), (abstained, EvidenceSupply.MISSING), (hollow, EvidenceSupply.MISSING))
    for recommendation, expected in cases:
        result = map_intelligence_evidence(archive=archive, recommendations=(recommendation,), w7=_w7(), **_SCOPE)
        assert _supply(result)[IntelligencePackage.II_W7_04] is expected
