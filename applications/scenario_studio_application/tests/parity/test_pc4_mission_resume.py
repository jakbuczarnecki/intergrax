# © Artur Czarnecki. All rights reserved.

"""PC-4 for a mission resume that succeeds.

The composed Studio wires no autonomy activation, so there every resume is refused (``worlds.REFUSED``).
Here the mission control has a test activation and a test delegation; the doors, the service layer and
the control are the real ones.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from agents.scenario_factory.mission import MissionCommand
from agents.scenario_factory.services import registration
from agents.scenario_factory.tests.blueprint.support import APPROVER, Harness
from agents.scenario_factory.tests.mission import support as missions
from agents.scenario_factory.tests.parity.samples import encode

from scenario_studio_application.tests.parity import worlds
from scenario_studio_application.tests.parity.door_rule import (
    assert_only_the_door_differs,
    assert_same,
    with_door,
)
from scenario_studio_application.tests.parity.doors import DOORS
from scenario_studio_application.tests.support import principal

pytestmark = pytest.mark.unit


def _resume(
    transport: str, root: Path, monkeypatch: pytest.MonkeyPatch, door: str | None = None
) -> tuple[dict[str, Any], list[str], str]:
    root.mkdir()
    world = missions.World("in_memory", root)
    try:
        monkeypatch.setattr(registration, "MissionControlService", lambda **_: world.control)
        scope = missions.SCOPE
        layer = worlds._layer(
            scope.tenant_id,
            scope.workspace_id,
            APPROVER,
            records=world.records,
            approvals=Harness().service,
            clock=world.clock,
        )
        layer = layer if door is None else with_door(layer, door)
        caller = principal(tenant_id=scope.tenant_id, user_id=APPROVER)
        command = MissionCommand.sealed(
            tenant_id=scope.tenant_id,
            scenario_id=missions.SCENARIO,
            mission_id=missions.MISSION,
            work_item_id=missions.WORK_ITEM,
            reason="operator request",
        ).model_dump(mode="json", by_alias=True)

        world.steps(1)
        bodies = [
            DOORS[transport](layer, operation_id, encode(command), caller, workspace=scope.workspace_id)
            for operation_id in ("sfx.mission_pause", "sfx.mission_resume")
        ]
        assert [body["record"]["state"] for body in bodies] == ["PAUSED", "ACTIVE"], bodies
        stored = worlds._record_bodies(world.records)
        return bodies[-1], stored, world.control.status(scope, missions.ADDRESS).state
    finally:
        world.close()


def test_a_resumed_mission_is_the_same_through_both_doors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    over_api = _resume("STUDIO", tmp_path / "studio", monkeypatch)
    as_studio = _resume("MCP", tmp_path / "as-studio", monkeypatch, door="STUDIO")
    over_mcp = _resume("MCP", tmp_path / "mcp", monkeypatch)

    assert_same(over_api, as_studio)
    assert_only_the_door_differs(over_api, "STUDIO", over_mcp, "MCP")
    assert over_api[2] == "ACTIVE"
