# © Artur Czarnecki. All rights reserved.

"""PC-4: same result, stored bytes, transitions and side effects through every door.

The door is an input of the operation (OD-SFX-28): for one door value both transports give the
same bytes, and between the doors only the door members and the digests over them differ.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from agents.scenario_factory.services import SfxRequestContext, SfxResult, SfxServiceLayer
from agents.scenario_factory.services.operations import COMMAND_TYPES, SERVICE_CATALOG, build_service_layer
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.tests.parity.samples import encode, sample

from scenario_studio_application.tests.parity import worlds
from scenario_studio_application.tests.parity.door_rule import (
    assert_only_the_door_differs,
    assert_same,
    with_door,
)
from scenario_studio_application.tests.parity.doors import (
    DOORS,
    cli_command,
    comparable,
    via_api,
    via_cli,
    via_mcp,
)
from scenario_studio_application.tests.support import principal

pytestmark = pytest.mark.unit

_OPERATIONS = [item.operation_id for item in SERVICE_CATALOG.operations]


class _Recording(SfxServiceLayer):
    """The real catalog; records what a door passes to the service and answers one result."""

    def __init__(self) -> None:
        real = build_service_layer(SfxPorts())
        super().__init__(real.catalog, real._handlers)
        self.calls: list[tuple[str, bytes, SfxRequestContext]] = []

    def invoke(self, operation_id: str, content: bytes, context: SfxRequestContext) -> SfxResult:
        self.calls.append((operation_id, content, context))
        return SfxResult(operation_id, "sfx.delivery_view.v1", "sha256:" + "0" * 64, {"recorded": True}, b"{}")


@pytest.mark.parametrize("operation_id", _OPERATIONS)
def test_a_door_only_transports_to_the_one_service(operation_id: str) -> None:
    """Covers every operation: a door adds no effect of its own and changes no input or result."""
    layer = _Recording()
    content = encode(sample(operation_id, "STUDIO"))

    over_api = via_api(layer, operation_id, content, principal())
    over_mcp = via_mcp(layer, operation_id, content, principal(), recorded=True)

    (api_id, api_bytes, api_context), (mcp_id, mcp_bytes, mcp_context) = layer.calls
    assert api_id == mcp_id == operation_id
    assert api_bytes == content
    if operation_id in COMMAND_TYPES:
        # A command tool re-serialises its arguments: the same value, not the same bytes.
        assert json.loads(mcp_bytes) == json.loads(content)
    else:
        assert mcp_bytes == content
    assert api_context.model_dump(exclude={"door"}) == mcp_context.model_dump(exclude={"door"})
    assert (api_context.door, mcp_context.door) == ("STUDIO", "MCP")
    assert over_api == over_mcp


@pytest.mark.parametrize("operation_id", worlds.READ_ONLY)
def test_an_artifact_operation_answers_alike_on_three_doors(operation_id: str, tmp_path: Path) -> None:
    content = encode(sample(operation_id, "STUDIO"))
    layer = build_service_layer(SfxPorts())

    over_api = via_api(layer, operation_id, content, principal())
    over_mcp = via_mcp(layer, operation_id, content, principal())
    over_cli = via_cli(operation_id, content, tmp_path)

    assert cli_command(operation_id) is not None
    assert "sfx.error" not in over_api
    assert over_api == over_mcp
    assert comparable(over_api, over_cli) == over_cli


def _run(
    transport: str,
    operation_id: str,
    root: Path,
    *,
    door: str | None = None,
    build: worlds.Build | None = None,
    **changed: Any,
) -> tuple[dict[str, Any], Any, list[worlds.Transition]]:
    """One operation over ``transport``; ``door`` is the door value of its calls, by default its own."""
    root.mkdir()
    world = (build or worlds.WORLDS[operation_id])(root, door or transport)
    layer = world.layer if door is None else with_door(world.layer, door)
    caller = principal(tenant_id=world.tenant_id, user_id=world.user_id)

    def invoke(target: str, command: dict[str, Any]) -> dict[str, Any]:
        body = DOORS[transport](layer, target, encode(command), caller, workspace=world.workspace_id)
        assert ("sfx.error" in body) == (target in worlds.REFUSED), body
        return body

    try:
        command = {**world.prepare(invoke, door or transport), **changed}
        before = set(world.transitions())
        untouched = world.stored()
        body = invoke(operation_id, command)
        added = [item for item in world.transitions() if item not in before]
        stored = world.stored()
        if operation_id in worlds.REFUSED:
            assert stored == untouched
        return body, stored, added
    finally:
        world.close()


def test_every_operation_has_a_world_or_a_reason() -> None:
    listed = [*worlds.WORLDS, *worlds.NO_WORLD, *worlds.READ_ONLY]

    assert sorted(listed) == sorted(_OPERATIONS)


@pytest.mark.parametrize("operation_id", [item for item in _OPERATIONS if item not in worlds.READ_ONLY])
def test_an_operation_has_the_same_effects_through_both_doors(operation_id: str, tmp_path: Path) -> None:
    if operation_id in worlds.NO_WORLD:
        pytest.skip(f"NOT RUN: stored-effect parity of {operation_id}: {worlds.NO_WORLD[operation_id]}")

    studio = _run("STUDIO", operation_id, tmp_path / "studio")
    as_studio = _run("MCP", operation_id, tmp_path / "as-studio", door="STUDIO")
    mcp = _run("MCP", operation_id, tmp_path / "mcp")

    assert_same(studio, as_studio)
    assert_only_the_door_differs(studio[:2], "STUDIO", mcp[:2], "MCP")
    assert studio[2] == mcp[2]
    expected = [worlds.MOVES[operation_id]] if operation_id in worlds.MOVES else []
    assert [(item.scenario_id, item.to) for item in studio[2]] == expected


def test_another_difference_than_the_door_is_found(tmp_path: Path) -> None:
    """The same operation with another objective: neither comparison passes."""
    operation_id = "sfx.open_scenario"
    studio = _run("STUDIO", operation_id, tmp_path / "studio")
    as_studio = _run("MCP", operation_id, tmp_path / "as-studio", door="STUDIO", business_objective="Another")
    mcp = _run("MCP", operation_id, tmp_path / "mcp", business_objective="Another")

    with pytest.raises(AssertionError):
        assert_same(studio, as_studio)
    with pytest.raises(AssertionError):
        assert_only_the_door_differs(studio[:2], "STUDIO", mcp[:2], "MCP")


@pytest.mark.parametrize(
    ("reply", "outcome"),
    [
        pytest.param(
            '{"assumptions":[{"statement":"Invoices are PDF files.","confidence_bp":6000}]}', "PROPOSED", id="proposal"
        ),
        pytest.param("no JSON", "INVALID_REPLY", id="unusable reply"),
        pytest.param(None, "FAILED", id="unreachable model"),
    ],
)
def test_a_replayed_model_reply_has_the_same_effects_through_both_doors(
    reply: str | None, outcome: str, tmp_path: Path
) -> None:
    """PC-5 for the model stage: each door asks the model the same and makes the same record of one recorded reply."""
    asked: dict[str, list[list[tuple[str, str]]]] = {}

    def run(name: str, transport: str, door: str | None = None) -> Any:
        model = worlds.ReplayedModel(reply)
        result = _run(transport, "sfx.discovery_turn", tmp_path / name, door=door, build=worlds.model_world(model))
        # A message carries its own creation time; the model reads the role and the text.
        asked[name] = [[(item.role, item.content) for item in call] for call in model.calls]
        return result

    studio = run("studio", "STUDIO")
    as_studio = run("as-studio", "MCP", "STUDIO")
    mcp = run("mcp", "MCP")

    turn = studio[0]["record"]["discovery"]["turns"][-1]
    assert turn["model_use"]["outcome"] == outcome
    assert len(asked["studio"]) == 1
    assert asked["studio"] == asked["as-studio"] == asked["mcp"]
    assert_same(studio, as_studio)
    assert_only_the_door_differs(studio[:2], "STUDIO", mcp[:2], "MCP")
    assert studio[2] == mcp[2]
