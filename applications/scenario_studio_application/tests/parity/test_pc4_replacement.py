# © Artur Czarnecki. All rights reserved.

"""PC-4: no door replaces a record somebody else changed, and every door says what omitting the version means."""

from __future__ import annotations

import copy
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from agents.scenario_factory.services.operations import COMMAND_TYPES
from agents.scenario_factory.tests.parity.samples import encode

from scenario_studio_application.tests.parity import worlds
from scenario_studio_application.tests.parity.doors import DOORS, require_fastmcp
from scenario_studio_application.tests.support import principal

pytestmark = pytest.mark.unit


def _specification(command: dict[str, Any]) -> None:
    command["edits"] = {"title": "The title another person gave"}


def _blueprint(command: dict[str, Any]) -> None:
    command["agents"][0]["role"] = "matches and explains"


def _integration_plan(command: dict[str, Any]) -> None:
    command["integrations"][0]["adapter_ref"] = "another-fixture"


_CHANGES: dict[str, Callable[[dict[str, Any]], None]] = {
    "sfx.store_specification": _specification,
    "sfx.store_blueprint": _blueprint,
    "sfx.store_integration_plan": _integration_plan,
}
#: The input an operation composes from, and the member that names the version the caller has seen.
_INPUTS = {"sfx.store_specification": "discovery_version", "sfx.store_blueprint": "specification_version"}


def _walk(door: str, operation_id: str, root: Path) -> list[Any]:
    """The refusals of one door to a stale change and a stale input; the change made from the stored version is kept."""
    root.mkdir()
    world = worlds.WORLDS[operation_id](root, door)
    caller = principal(tenant_id=world.tenant_id, user_id=world.user_id)

    def invoke(target: str, command: dict[str, Any]) -> dict[str, Any]:
        return DOORS[door](world.layer, target, encode(command), caller, workspace=world.workspace_id)

    try:
        command = world.prepare(invoke, door)
        first = invoke(operation_id, command)
        assert "sfx.error" not in first, first
        stored = world.stored()
        changed = copy.deepcopy(command)
        _CHANGES[operation_id](changed)
        answers = [invoke(operation_id, changed)]
        if (name := _INPUTS.get(operation_id)) is not None:
            answers.append(invoke(operation_id, {**changed, "expected_version": 1, name: command[name] + 1}))
        for answer in answers:
            assert answer["sfx.error"]["code"] == "sfx.persistence.conflict"
        assert world.stored() == stored
        answers.append(invoke(operation_id, {**changed, "expected_version": 1}))
        assert answers[-1]["record"]["version"] == 2
        # The stored record names its door (PC-4 compares it elsewhere); the refusals may not differ at all.
        return answers[:-1]
    finally:
        world.close()


@pytest.mark.parametrize("operation_id", sorted(_CHANGES))
def test_every_door_refuses_a_change_made_from_an_older_version(operation_id: str, tmp_path: Path) -> None:
    studio, mcp = (_walk(door, operation_id, tmp_path / door) for door in ("STUDIO", "MCP"))

    assert studio == mcp


@pytest.mark.parametrize("operation_id", sorted(_CHANGES))
def test_a_change_without_a_version_replaces_the_stored_one(operation_id: str, tmp_path: Path) -> None:
    """What the member's description says; the version stays optional, so a caller has to know it."""
    world = worlds.WORLDS[operation_id](tmp_path, "STUDIO")
    caller = principal(tenant_id=world.tenant_id, user_id=world.user_id)

    def invoke(target: str, command: dict[str, Any]) -> dict[str, Any]:
        return DOORS["STUDIO"](world.layer, target, encode(command), caller, workspace=world.workspace_id)

    try:
        command = world.prepare(invoke, "STUDIO")
        invoke(operation_id, command)
        _CHANGES[operation_id](command)
        del command["expected_version"]
        assert invoke(operation_id, command)["record"]["version"] == 2
    finally:
        world.close()


@pytest.mark.parametrize("operation_id", sorted(_CHANGES))
def test_an_mcp_caller_reads_what_omitting_a_version_means(operation_id: str) -> None:
    """PC-1 holds the same schema equal to the one of the API document."""
    require_fastmcp()
    from scenario_studio_application.mcp.published_schemas import input_schema

    members = input_schema(operation_id)["properties"]

    for name in {"expected_version", _INPUTS.get(operation_id, "expected_version")}:
        described = COMMAND_TYPES[operation_id].model_fields[name].description
        assert described is not None
        assert "Without this member" in described
        assert members[name]["description"] == described
