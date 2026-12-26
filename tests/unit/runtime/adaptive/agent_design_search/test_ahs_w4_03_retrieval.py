# © Artur Czarnecki. All rights reserved.

"""AHS-W4-03: scoped retrieval, freshness ranking and the proposal-to-experience trace."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.memory.contracts.trusted_experience import ExperienceRetrievalQuery, ExperienceScope
from intergrax.memory.trusted_experience_service import InMemoryTrustedExperienceService
from intergrax.runtime.adaptive.agent_design_search.archive import InMemoryAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.contracts import SearchSelectionOutcome
from intergrax.runtime.adaptive.agent_design_search.experience_usage import ExperienceUsageRecord
from tests.unit.memory.test_trusted_experience_port import _A, _OPS, _T0, _grant_ops, _req
from tests.unit.runtime.adaptive.agent_design_search.test_experience import _IDENTITY, _RETENTION, _search
from tests.unit.runtime.adaptive.agent_design_search.test_experience_port_integration import (
    _CONSENT,
    _compose,
    _composed_controller,
    _lab,
    _registry,
    _spy,
)

pytestmark = pytest.mark.unit


def _query(scope: ExperienceScope = _A, task_class: str = "tc") -> ExperienceRetrievalQuery:
    return ExperienceRetrievalQuery(
        scope=scope, task_class=task_class, domain="d", reference_time=_T0 + timedelta(days=2)
    )


def _service() -> InMemoryTrustedExperienceService:
    service = InMemoryTrustedExperienceService(
        authorized_publishers={_A: frozenset({"pub"})}, clock=lambda: _T0 + timedelta(days=2), environment=_lab
    )
    _grant_ops(service)
    return _grant_ops(service, principal=str(_IDENTITY.user_id))


def test_foreign_tenant_workspace_and_task_class_are_never_retrieved() -> None:
    service = _service()
    service.publish(_req())
    for query in (
        _query(ExperienceScope("tenant-b", "ws-a")),
        _query(ExperienceScope("tenant-a", "ws-b")),
        _query(task_class="other"),
    ):
        assert service.retrieve(query, caller_id=_OPS) == ()


def test_stale_ranks_below_fresh_of_equal_strength() -> None:
    service = _service()
    service.publish(replace(_req(), experience_id="a-old"))
    service.publish(replace(_req(), experience_id="b-new", observed_at=_T0 + timedelta(days=1)))
    assert [r.experience_id for r in service.retrieve(_query(), caller_id=_OPS)] == ["b-new", "a-old"]


def test_usage_record_round_trips_and_refuses_an_unknown_version() -> None:
    usage = ExperienceUsageRecord("t", "w", "o", "s", "c", ("e1",), ("e1",), (), False, _T0)
    assert ExperienceUsageRecord.from_payload(usage.to_payload()) == usage
    with pytest.raises(ValueError):
        ExperienceUsageRecord.from_payload({**usage.to_payload(), "schema_version": "v0"})
    first_version = {**usage.to_payload(), "schema_version": "adas_experience_usage.v1"}
    del first_version["recall_reason_code"]
    assert ExperienceUsageRecord.from_payload(first_version) == usage


@pytest.mark.asyncio
async def test_proposal_from_experience_is_traced_and_still_gated_and_evaluated(tmp_path: Path) -> None:
    archive = InMemoryAgentDesignArchive()
    port = _spy(archive)
    objective, run, _ = await _search(archive, baseline_merge=MergeStrategy.LAST_WINS)
    (candidate_id,) = run.generated_candidate_ids
    publisher = _compose(
        port=port, archive=archive, identity=_IDENTITY, publication_consent=_CONSENT, consent_registry=_registry()
    )
    reference = publisher.recaller.publish(
        _IDENTITY, objective=objective, candidate_id=candidate_id, retention=_RETENTION
    )
    composition = _compose(port=port, archive=archive, identity=_IDENTITY)
    controller, new_objective, lab_port = _composed_controller(archive, composition, MergeStrategy.LAST_WINS)
    result = await controller.run(new_objective)

    assert result.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE
    assert len(lab_port.execution_ids) == 2  # baseline and candidate were both executed and evaluated
    (new_candidate,) = result.generated_candidate_ids
    (usage,) = composition.strategy.usage.for_search(
        tenant_id=new_objective.tenant_id,
        workspace_id=new_objective.workspace_id,
        search_run_id=result.search_run_id,
    )
    assert usage.candidate_id == new_candidate
    assert usage.used_experience_ids == (reference.experience_id,)
