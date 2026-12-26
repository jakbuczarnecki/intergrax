# © Artur Czarnecki. All rights reserved.

"""AHS-W8-01: the four public consumer contracts, their mapping and the version policy."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest
from intergrax.runtime.adaptive.agent_design_search.public_contract import (
    ADAS_PUBLIC_CONTRACTS,
    AdasExperienceRequest,
    AdasPromotionStage,
    AdasSearchResult,
    AdasSelectionOutcome,
    ConsumerContractError,
    EvidenceSupply,
    from_promotion_request,
    from_recall,
    from_w2_result,
    map_intelligence_evidence,
    scenario_search_request,
    to_experience_query,
    to_promotion_request,
)
from intergrax.runtime.adaptive.agent_design_search.w2_store import InMemoryW2Store
from pydantic import ValidationError
from scripts.qualification.ahe_w8.reference_scenario import reference_dataset
from tests.unit.runtime.adaptive.agent_design_search import test_experience as experience_lab
from tests.unit.runtime.adaptive.agent_design_search import test_w6_promotion as promotion_lab

pytestmark = pytest.mark.unit

_NOW = datetime(2026, 1, 1, tzinfo=UTC)


def test_public_contracts_are_versioned_closed_and_grant_nothing() -> None:
    assert {model.__name__ for model in ADAS_PUBLIC_CONTRACTS} == {
        "AdasSearchRequest",
        "AdasSearchResult",
        "AdasExperienceRequest",
        "AdasExperienceResult",
        "AdasPromotionProposal",
    }
    for model in ADAS_PUBLIC_CONTRACTS:
        assert model.model_fields["contract_version"].default == "adas.consumer.v1"
        assert model.model_config["extra"] == "forbid"


def test_a_scenario_request_pins_the_dataset_and_needs_a_budget() -> None:
    dataset = reference_dataset()
    values = {
        "objective_id": "objective-1",
        "tenant_id": "tenant-a",
        "workspace_id": "ws-a",
        "task_class": "refunds",
        "target_capability": "routing",
        "goal_summary": "route refunds",
        "success_metric": "verified success",
        "acceptance_criteria_ref": "criteria:1",
        "baseline_version_id": "baseline-1",
        "aggregate_token_allowance": 1000.0,
        "aggregate_monetary_allowance": 1.0,
        "deadline_at": _NOW,
        "created_by": "scenario-factory",
        "created_at": _NOW,
    }
    request = scenario_search_request(dataset, **values)
    assert (request.dataset_id, request.dataset_content_digest) == (dataset.dataset_id, dataset.content_digest)
    without_budget = request.model_dump(exclude={"aggregate_token_allowance"})
    with pytest.raises(ValidationError):
        type(request).model_validate(without_budget)


def test_a_search_row_written_before_versioning_stays_readable() -> None:
    store = InMemoryW2Store()
    row = {
        "search_run_id": "run-1",
        "objective_id": "objective-1",
        "tenant_id": "tenant-a",
        "workspace_id": "ws-a",
        "status": "completed",
        "selection_outcome": "retain_baseline",
        "stop_reason": "evaluated",
        "resource_accounting": {"tokens_consumed": None, "monetary_consumed": None, "root_executions_consumed": 2},
    }
    store._rows[("search", "tenant-a", "ws-a", "run-1")] = json.dumps(row)
    stored = store.get_search_result("run-1", tenant_id="tenant-a", workspace_id="ws-a")
    assert stored is not None
    result = from_w2_result(stored)
    assert result.selection_outcome is AdasSelectionOutcome.RETAIN_BASELINE
    assert result.tokens_consumed is None
    unversioned = result.model_dump(mode="json", exclude={"contract_version"})
    assert AdasSearchResult.model_validate(unversioned) == result
    with pytest.raises(ValidationError):
        AdasSearchResult.model_validate({**unversioned, "contract_version": "adas.consumer.v2"})


async def test_experience_retrieval_maps_the_recall_and_refuses_a_foreign_scope() -> None:
    world = experience_lab._world()
    _, reference = await experience_lab._published(world)
    query = experience_lab._query()
    request = AdasExperienceRequest(
        tenant_id=query.tenant_id,
        workspace_id=query.workspace_id,
        task_class=query.task_class,
        domain=query.domain,
        reference_time=query.reference_time,
        max_age=query.max_age,
        min_confidence=query.min_confidence,
    )
    assert to_experience_query(request) == query
    recall = world.memory.recall(experience_lab._IDENTITY, query)
    result = from_recall(request, recall)
    assert [item.experience_id for item in result.items] == [reference.experience_id]
    assert result.authorizes_execution is False
    with pytest.raises(ConsumerContractError):
        from_recall(request.model_copy(update={"workspace_id": "ws-b"}), recall)


async def test_promotion_proposal_round_trips_and_refuses_a_changed_identity() -> None:
    world = await promotion_lab._world()
    operation = promotion_lab._activate(world)
    proposal = from_promotion_request(operation.request)
    assert proposal.stage is AdasPromotionStage.PRODUCTION
    assert proposal.proposal_id == operation.operation_id
    assert proposal.authorizes_promotion is False
    assert to_promotion_request(proposal) == operation.request
    with pytest.raises(ConsumerContractError):
        to_promotion_request(proposal.model_copy(update={"target_version_id": "other"}))


def test_rows_without_w7_evidence_stay_open() -> None:
    result = map_intelligence_evidence(
        archive=experience_lab.InMemoryAgentDesignArchive(), tenant_id="tenant-a", workspace_id="ws-a"
    )
    for row in result.packages:
        assert row.supply is EvidenceSupply.MISSING
        assert row.w7_evidence == ()
        assert "w7_measured_evidence_under_approved_protocol" in row.gaps
