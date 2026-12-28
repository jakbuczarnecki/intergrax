# © Artur Czarnecki. All rights reserved.

"""Every state-changing operation checks workspace membership on both doors."""

from __future__ import annotations

from typing import Literal

import pytest
from agents.scenario_factory.services.operations import SERVICE_CATALOG, build_service_layer
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.tests.parity.samples import WORKSPACE, encode, sample
from intergrax.collaborative_work.in_memory_repository import InMemoryWorkspaceMembershipRepository

from scenario_studio_application.tests.parity.doors import DOORS
from scenario_studio_application.tests.support import principal

pytestmark = pytest.mark.unit

_WRITING = [item.operation_id for item in SERVICE_CATALOG.operations if item.writes_shared_state]


@pytest.mark.parametrize("door", ["STUDIO", "MCP"])
@pytest.mark.parametrize("operation_id", _WRITING)
def test_a_non_member_changes_nothing(operation_id: str, door: Literal["STUDIO", "MCP"]) -> None:
    """No port is composed but the memberships: a handler that ran would not answer this code."""
    layer = build_service_layer(SfxPorts(memberships=InMemoryWorkspaceMembershipRepository()))

    body = DOORS[door](layer, operation_id, encode(sample(operation_id, door)), principal(), workspace=WORKSPACE)

    assert body["sfx.error"]["code"] == "sfx.policy.not_a_workspace_member", body
