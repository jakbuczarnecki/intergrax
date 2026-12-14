# © Artur Czarnecki. All rights reserved.

"""AHI-ADAS-50 structured event contract."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from intergrax.contracts.execution_identity import mint_event_id
from intergrax.runtime.adaptive.agent_design_search import AgentDesignEvent, AgentDesignEventType
from pydantic import ValidationError

pytestmark = pytest.mark.unit


def _event(**overrides: Any) -> AgentDesignEvent:
    values: dict[str, Any] = {
        "event_type": AgentDesignEventType.CANDIDATE_GENERATED,
        "event_id": mint_event_id(),
        "timestamp": datetime(2026, 1, 1, tzinfo=UTC),
        "tenant_id": "tenant-a",
        "objective_id": "obj-1",
        "search_run_id": "run-1",
        "candidate_id": "cand-1",
        "baseline_agent_id": "agent-base",
        "task_class": "task",
        "correlation_id": "corr-1",
        "trace_id": "trace-1",
        "actor": "operator",
    }
    values.update(overrides)
    return AgentDesignEvent(**values)


def test_event_type_is_the_section_17_set_plus_the_section_1_2_stage_events() -> None:
    expected = {
        "search.started search.completed search.stopped",
        "candidate.generated candidate.scaffolded candidate.static_gate.passed candidate.static_gate.failed",
        "candidate.evaluation.started candidate.evaluation.completed candidate.archived candidate.rejected",
        "candidate.ranked promotion.shadow.requested promotion.shadow.started promotion.canary.requested",
        "promotion.canary.started promotion.production.requested promotion.production.approved",
        "promotion.production.rejected verification.started verification.passed verification.failed",
        "rollback.requested rollback.completed",
    }
    names = {f"agent_design.{name}" for line in expected for name in line.split()}
    stages = (
        "baseline_resolution experience_retrieval baseline_execution diagnosis candidate_proposal"
        " candidate_validation experimental_execution evaluation composition composite_reevaluation"
        " selection evidence_archival experience_qualification experience_publication promotion"
        " verification_and_rollback"
    ).split()
    names |= {
        f"agent_design.stage.{stage}.{status}" for stage in stages for status in ("started", "completed", "stopped")
    }

    assert {member.value for member in AgentDesignEventType} == names


def test_event_carries_scope_and_correlation_and_is_immutable() -> None:
    event = _event()

    assert (event.tenant_id, event.search_run_id, event.candidate_id, event.correlation_id) == (
        "tenant-a",
        "run-1",
        "cand-1",
        "corr-1",
    )
    assert AgentDesignEvent.model_validate_json(event.model_dump_json()) == event
    with pytest.raises(ValidationError):
        event.tenant_id = "tenant-b"


@pytest.mark.parametrize(
    "field",
    [
        "event_id",
        "tenant_id",
        "objective_id",
        "search_run_id",
        "candidate_id",
        "baseline_agent_id",
        "task_class",
        "correlation_id",
        "trace_id",
        "actor",
    ],
)
def test_blank_identifier_is_refused(field: str) -> None:
    with pytest.raises(ValidationError):
        _event(**{field: "  "})


@pytest.mark.parametrize(
    "overrides",
    [
        {"timestamp": datetime(2026, 1, 1)},  # noqa: DTZ001 - naive on purpose
        {"event_type": "agent_design.candidate.unknown"},
        {"tenant_id": None},
        {"extra": "x"},
    ],
)
def test_invalid_event_is_refused(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _event(**overrides)


@pytest.mark.parametrize("event_type", list(AgentDesignEventType))
def test_candidate_id_is_optional_only_for_search_events(event_type: AgentDesignEventType) -> None:
    if event_type.value.startswith(("agent_design.search.", "agent_design.stage.")):
        assert _event(event_type=event_type, candidate_id=None).candidate_id is None
        return
    with pytest.raises(ValidationError):
        _event(event_type=event_type, candidate_id=None)


def test_event_id_must_be_a_canonical_event_id() -> None:
    with pytest.raises(ValidationError):
        _event(event_id="evt-1")


def test_event_references_and_reason_code_are_bounded() -> None:
    assert _event(references=("bundle_1", "sha256:abc")).references == ("bundle_1", "sha256:abc")
    with pytest.raises(ValidationError):
        _event(references=("free text payload",))
    with pytest.raises(ValidationError):
        _event(reason_code="Free Text Reason")
    with pytest.raises(ValidationError):
        _event(payload={"x": 1})
