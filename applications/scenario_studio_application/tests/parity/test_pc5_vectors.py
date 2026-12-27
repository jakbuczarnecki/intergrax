# © Artur Czarnecki. All rights reserved.

"""PC-5: the canonicalization vectors give the independent bytes and digest on every door."""

from __future__ import annotations

from pathlib import Path

import pytest
from agents.scenario_factory.services.operations import build_service_layer
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.tests.parity import vectors
from agents.scenario_factory.tests.parity.jcs import expected_canonical, expected_digest

from scenario_studio_application.tests.parity.doors import via_api, via_cli, via_mcp
from scenario_studio_application.tests.support import principal

pytestmark = pytest.mark.unit

_OPERATION = "sfx.canonicalize"


@pytest.mark.parametrize("vector", vectors.accepted_vectors(), ids=lambda item: item.vector)
def test_an_accepted_vector(vector: vectors.Accepted, tmp_path: Path) -> None:
    layer = build_service_layer(SfxPorts())
    data = expected_canonical(vector.expected)

    over_api = via_api(layer, _OPERATION, vector.content, principal())
    over_mcp = via_mcp(layer, _OPERATION, vector.content, principal())
    over_cli = via_cli(_OPERATION, vector.content, tmp_path)

    assert over_api == over_mcp
    assert over_api["canonical_json"].encode("utf-8") == over_cli["canonical_json"].encode("utf-8") == data
    assert over_api["canonical_digest"] == expected_digest(data)


@pytest.mark.parametrize("vector", vectors.refused_vectors(), ids=lambda item: item.vector)
def test_a_refused_vector(vector: vectors.Refused, tmp_path: Path) -> None:
    layer = build_service_layer(SfxPorts())

    bodies = [
        via_api(layer, _OPERATION, vector.content, principal()),
        via_mcp(layer, _OPERATION, vector.content, principal()),
        via_cli(_OPERATION, vector.content, tmp_path),
    ]

    assert all(body == bodies[0] for body in bodies), bodies
    assert bodies[0]["sfx.error"]["code"] == "sfx.validation.failed"
    assert bodies[0]["sfx.error"]["pointer"].startswith(vector.pointer)
