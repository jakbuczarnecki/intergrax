# © Artur Czarnecki. All rights reserved.

"""The catalog family doors: another tenant and a non-member are refused, the count is the service's."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from scenario_studio_application.tests.parity import worlds
from scenario_studio_application.tests.parity.doors import DOORS
from scenario_studio_application.tests.parity.test_pc4_semantics import encode
from scenario_studio_application.tests.support import principal

pytestmark = pytest.mark.unit

OPERATIONS = ("sfx.family_instantiate", "sfx.family_reuse_measure", "sfx.family_reuse_read")


def _send(
    world: worlds.World, operation_id: str, command: dict[str, Any], door: str = "STUDIO", **caller: str
) -> dict[str, Any]:
    who = principal(**{"tenant_id": world.tenant_id, "user_id": world.user_id, **caller})
    return DOORS[door](world.layer, operation_id, encode(command), who, workspace=world.workspace_id)


@pytest.mark.parametrize("operation_id", OPERATIONS)
def test_a_family_operation_is_refused_to_another_tenant_and_to_a_non_member(operation_id: str, tmp_path: Path) -> None:
    world = worlds.WORLDS[operation_id](tmp_path, "API")
    command = world.prepare(lambda target, body: _send(world, target, body), "API")
    before = world.stored()

    for door in DOORS:
        for caller in ({"tenant_id": "tenant-other"}, {"user_id": "user-unknown"}):
            body = _send(world, operation_id, command, door, **caller)
            assert "sfx.error" in body, (door, caller, body)
    assert world.stored() == before


def test_the_reuse_is_counted_by_the_service_and_needs_the_approval_of_the_copy(tmp_path: Path) -> None:
    world = worlds.WORLDS["sfx.family_reuse_measure"](tmp_path, "API")
    command = world.prepare(lambda target, body: _send(world, target, body), "API")
    foreign = {**command["approval"], "binding_id": "binding-unknown"}

    refused = _send(world, "sfx.family_reuse_measure", {**command, "approval": foreign})
    assert refused["sfx.error"]["code"] == "sfx.canonical.digest_mismatch"
    counted = _send(world, "sfx.family_reuse_measure", command)["record"]
    assert (counted["reused_bindings"], counted["total_bindings"]) == (1, 2)
