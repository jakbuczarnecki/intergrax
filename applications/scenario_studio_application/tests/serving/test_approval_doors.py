# © Artur Czarnecki. All rights reserved.

"""OD-SFX-17: only a human-attributable principal records an approval, in either door."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Literal

import pytest
from agents.scenario_factory.services import SfxError
from agents.scenario_factory.services.operations import build_service_layer
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.tests.blueprint.support import proposal
from intergrax.contracts.agent_run_enums import PrincipalType
from intergrax.contracts.decision_record import DecisionProposalRef
from pydantic import TypeAdapter

from scenario_studio_application.serving.door import invoke, request_context
from scenario_studio_application.tests.support import principal

pytestmark = pytest.mark.unit

Door = Literal["STUDIO", "MCP"]


def _approval_body() -> bytes:
    digest = "sha256:" + "1" * 64
    return json.dumps(
        {
            "workspace_id": "workspace-a",
            "scenario_id": "ref1",
            "blueprint_ref": {
                "schema_id": "sfx.scenario_blueprint.v1",
                "artifact_id": "sfx:ref1:blueprint",
                "version": 1,
                "canonical_digest": digest,
            },
            "reviewed_digest": digest,
            "reason": "Reviewed.",
            "decision_proposal": TypeAdapter(DecisionProposalRef).dump_python(proposal(), mode="json"),
        }
    ).encode()


def _refusal(door: Door, caller: object) -> str:
    layer = build_service_layer(SfxPorts())
    with pytest.raises(SfxError) as refused:
        context = request_context(caller, door=door, host_tenant_id="tenant-a", mode="MANUAL", level=None)  # type: ignore[arg-type]
        invoke(layer, "sfx.approve_blueprint", _approval_body(), context)
    return refused.value.code


@pytest.mark.parametrize("door", ["STUDIO", "MCP"])
def test_a_human_bearer_reaches_the_approval_port(door: Door) -> None:
    assert _refusal(door, principal()) == "sfx.port.unbound"


@pytest.mark.parametrize("door", ["STUDIO", "MCP"])
def test_an_api_key_records_no_approval(door: Door) -> None:
    assert _refusal(door, principal(auth_mode="api_key")) == "sfx.policy.authority_exceeded"


@pytest.mark.parametrize("door", ["STUDIO", "MCP"])
def test_a_service_identity_records_no_approval(door: Door) -> None:
    service = replace(principal(), principal_type=PrincipalType.SERVICE)
    assert _refusal(door, service) == "sfx.policy.authority_exceeded"


@pytest.mark.parametrize("door", ["STUDIO", "MCP"])
def test_no_principal_records_no_approval(door: Door) -> None:
    assert _refusal(door, None) == "sfx.policy.principal_required"
