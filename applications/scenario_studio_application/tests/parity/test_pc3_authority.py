# © Artur Czarnecki. All rights reserved.

"""PC-3: authority level x door x operation; the offline CLI rows are in the Tier-2 suite.

Only the memberships are bound, so an allowed cell of a shared operation ends at its owner's port.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from agents.scenario_factory.services import SfxOperation
from agents.scenario_factory.services.operations import COMMAND_TYPES, SERVICE_CATALOG, build_service_layer
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.tests.parity.design import denial
from agents.scenario_factory.tests.parity.samples import WORKSPACE, encode, sample
from intergrax.contracts.agent_run_enums import PrincipalType
from intergrax.http_auth.harness_principal import HarnessAuthenticatedPrincipal

from scenario_studio_application.tests.parity.doors import DOORS
from scenario_studio_application.tests.support import members, principal

pytestmark = pytest.mark.unit


def _caller(kind: str) -> HarnessAuthenticatedPrincipal | None:
    if kind == "none":
        return None
    if kind == "api_key":
        return principal(auth_mode="api_key")
    return replace(principal(), principal_type=PrincipalType.SERVICE) if kind == "service" else principal()


def _cell(door: str, operation: SfxOperation, caller: str, **options: Any) -> str | None:
    content = encode(sample(operation.operation_id, door))  # type: ignore[arg-type]
    layer = build_service_layer(SfxPorts(memberships=members()))
    body = DOORS[door](layer, operation.operation_id, content, _caller(caller), workspace=WORKSPACE, **options)
    return body["sfx.error"]["code"] if "sfx.error" in body else None


@pytest.mark.parametrize("requested", [None, "L0", "L1", "L2", "L3", "L9"])
@pytest.mark.parametrize("caller", ["human", "service", "api_key"])
@pytest.mark.parametrize("door", sorted(DOORS))
@pytest.mark.parametrize("operation", SERVICE_CATALOG.operations, ids=lambda item: item.operation_id)
def test_the_authority_cell(operation: SfxOperation, door: str, caller: str, requested: str | None) -> None:
    expected = denial(door, caller, operation, requested)
    if expected is None and operation.operation_id in COMMAND_TYPES:
        expected = "sfx.port.unbound"

    assert _cell(door, operation, caller, level=requested) == expected


@pytest.mark.parametrize("door", sorted(DOORS))
@pytest.mark.parametrize("operation", SERVICE_CATALOG.operations, ids=lambda item: item.operation_id)
def test_a_caller_without_a_principal_is_denied(operation: SfxOperation, door: str) -> None:
    assert _cell(door, operation, "none") == "sfx.policy.principal_required"


@pytest.mark.parametrize(
    ("mode", "code"),
    [("BOUNDED_AUTONOMOUS", "sfx.policy.mode_not_available"), ("FREE", "sfx.policy.mode_unknown")],
)
@pytest.mark.parametrize("door", sorted(DOORS))
@pytest.mark.parametrize("operation", SERVICE_CATALOG.operations, ids=lambda item: item.operation_id)
def test_an_unavailable_mode_is_denied(operation: SfxOperation, door: str, mode: str, code: str) -> None:
    assert _cell(door, operation, "human", mode=mode) == code
