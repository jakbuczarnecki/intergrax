# © Artur Czarnecki. All rights reserved.

"""A session started in one door resumes in the other (SFX-P6-03)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import pytest
from agents.scenario_factory.contracts import SfxSessionState
from agents.scenario_factory.persistence import ScenarioSessionStore
from agents.scenario_factory.services import SfxError, SfxPolicyError
from agents.scenario_factory.services.operations import build_service_layer
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.tests.persistence.support import Platform, open_scenario, session_state

from scenario_studio_application.serving.door import invoke, request_context
from scenario_studio_application.tests.support import members, principal

pytestmark = pytest.mark.unit

Door = Literal["STUDIO", "MCP"]


def _state(door: Door, author: str = "user-1") -> SfxSessionState:
    fields = session_state(1).model_dump(exclude={"canonical_digest"})
    fields.update(door=door, created_by={"principal_id": author, "actor_kind": "HUMAN"})
    return SfxSessionState.sealed(**fields)


@pytest.mark.parametrize(("first", "second"), [("STUDIO", "MCP"), ("MCP", "STUDIO")])
def test_a_session_resumes_in_the_other_door(tmp_path: Path, first: Door, second: Door) -> None:
    backend = Platform("memory", tmp_path).open()
    open_scenario(backend.records)
    layer = build_service_layer(
        SfxPorts(sessions=ScenarioSessionStore(backend.sessions, backend.records), memberships=members())
    )
    started = request_context(principal(), door=first, host_tenant_id="tenant-a", mode="MANUAL", level=None)
    scenario = {"workspace_id": "workspace-a", "scenario_id": "ref1"}
    opening = {**scenario, "session_id": "chat-1", "work_item_id": "work-item-ref1"}
    invoke(layer, "sfx.open_session", json.dumps(opening).encode(), started)
    state = _state(first)
    saving = {"workspace_id": "workspace-a", "state": state.model_dump(mode="json")}
    invoke(layer, "sfx.save_session", json.dumps(saving).encode(), started)

    resumed = invoke(
        layer,
        "sfx.resume_session",
        json.dumps(scenario).encode(),
        request_context(principal(), door=second, host_tenant_id="tenant-a", mode="MANUAL", level=None),
    )

    assert resumed["canonical_digest"] == state.canonical_digest


@pytest.mark.parametrize(
    ("state", "code"),
    [(_state("MCP"), "sfx.policy.door_mismatch"), (_state("STUDIO", "user-2"), "sfx.policy.author_mismatch")],
)
def test_a_state_in_another_door_or_name_is_refused(state: SfxSessionState, code: str) -> None:
    layer = build_service_layer(SfxPorts(memberships=members()))
    body = json.dumps({"workspace_id": "workspace-a", "state": state.model_dump(mode="json")}).encode()
    with pytest.raises(SfxError) as refused:
        invoke(
            layer,
            "sfx.save_session",
            body,
            request_context(principal(), door="STUDIO", host_tenant_id="tenant-a", mode="MANUAL", level=None),
        )
    assert refused.value.code == code
    assert isinstance(refused.value, SfxPolicyError)


@pytest.mark.parametrize(("door", "named"), [("STUDIO", "MCP"), ("MCP", "STUDIO")])
def test_a_clone_that_names_another_door_is_refused(tmp_path: Path, door: Door, named: Door) -> None:
    """The lineage and the first lifecycle record keep the door; a caller must not choose it."""
    records = Platform("memory", tmp_path).open().records
    layer = build_service_layer(SfxPorts(memberships=members(), records=records))
    request = {
        "schema_version": "sfx.scenario_clone_request.v1",
        "workspace_id": "workspace-a",
        "package_id": "invoice_matching",
        "package_version": "0.1.0",
        "scenario_id": "ref1-copy",
        "work_item_id": "work-item-copy",
    }
    context = request_context(principal(), door=door, host_tenant_id="tenant-a", mode="MANUAL", level=None)

    with pytest.raises(SfxPolicyError) as refused:
        invoke(layer, "sfx.scenario_clone", json.dumps({**request, "door": named}).encode(), context)
    assert refused.value.code == "sfx.policy.door_mismatch"
    with pytest.raises(SfxError) as unknown:
        invoke(layer, "sfx.scenario_clone", json.dumps({**request, "door": door}).encode(), context)
    assert unknown.value.code == "sfx.catalog.not_found"


@pytest.mark.parametrize("door", ["STUDIO", "MCP"])
def test_a_client_saves_the_next_state_as_the_guide_says(tmp_path: Path, door: Door) -> None:
    """The first state after opening, then the returned state changed: new version, no digest."""
    backend = Platform("memory", tmp_path).open()
    open_scenario(backend.records)
    layer = build_service_layer(
        SfxPorts(sessions=ScenarioSessionStore(backend.sessions, backend.records), memberships=members())
    )
    context = request_context(principal(), door=door, host_tenant_id="tenant-a", mode="MANUAL", level=None)

    def call(operation_id: str, body: dict[str, Any]) -> dict[str, Any]:
        return invoke(layer, operation_id, json.dumps(body).encode(), context)

    scenario = {"workspace_id": "workspace-a", "scenario_id": "ref1"}
    call("sfx.open_session", {**scenario, "session_id": "chat-1", "work_item_id": "work-item-ref1"})
    with pytest.raises(SfxError) as nothing:
        call("sfx.resume_session", scenario)
    first = {
        **scenario,
        "schema_version": "sfx.sfx_session_state.v1",
        "work_item_id": "work-item-ref1",
        "artifact_id": "sfx:ref1:session-state",
        "version": 1,
        "created_at": "2027-01-31T09:30:00Z",
        "created_by": {"principal_id": "user-1", "actor_kind": "HUMAN"},
        "chat_session_id": "chat-1",
        "door": door,
        "current_stage": "DESCRIBE",
        "lifecycle_state_snapshot": "DRAFT",
        "active_artifact_refs": [],
        "pending_question_ids": [],
        "resume_cursor": None,
    }
    call("sfx.save_session", {"workspace_id": "workspace-a", "state": first})
    returned = call("sfx.resume_session", scenario)
    changed = {**returned["record"], "version": 2, "created_at": "2027-01-31T10:00:00Z", "current_stage": "DISCOVER"}
    del changed["canonical_digest"]

    saved = call("sfx.save_session", {"workspace_id": "workspace-a", "state": changed})

    assert nothing.value.code == "sfx.persistence.not_found"
    assert returned["record"]["version"] == 1
    assert call("sfx.resume_session", scenario)["canonical_digest"] == saved["canonical_digest"]
    assert saved["canonical_digest"] != returned["canonical_digest"]
