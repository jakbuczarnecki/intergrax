# © Artur Czarnecki. All rights reserved.

"""A session started in one door resumes in the other (SFX-P6-03)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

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
