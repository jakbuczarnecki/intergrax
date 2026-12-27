# © Artur Czarnecki. All rights reserved.

"""Envelope operations: design parity, stable digests and the service layer path."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agents.scenario_factory.autonomy import (
    AUTONOMY_OPERATIONS,
    AutonomyEnvelope,
    GrantQuery,
    autonomy_handlers,
)
from agents.scenario_factory.services import (
    CORE_CATALOG,
    SfxError,
    SfxPolicyError,
    SfxRequestContext,
    SfxServiceLayer,
)
from agents.scenario_factory.services.layer import CORE_HANDLERS
from agents.scenario_factory.tests.autonomy.support import (
    AUTHOR,
    MISSION,
    SCENARIO,
    SCOPE,
    World,
)
from agents.scenario_factory.tests.blueprint.support import TENANT, evidence, principal

_DESIGN = (
    Path(__file__).parents[4]
    / "docs/project/maintainers/qualification/scenario_factory_x/design/schemas/proposed"
    / "sfx.autonomy_envelope.v1.schema.json"
)
_PINNED = {
    "sfx.autonomy_read": "sha256:fc5ae5f6aeec511aadc688c2e3f7e374076d9bfbdcc7c35b609a51302d5edb27",
    "sfx.autonomy_record": "sha256:5cbf5d124503884a409ab57d5b1dedc8d272a11b7a84444226019fd567892300",
    "sfx.autonomy_revoke": "sha256:663fa943d4e77d0037c19f61502362a7a686d8bd713c36330b0400a0f5e10778",
    "sfx.autonomy_status": "sha256:5be8b336473e9766bb4b54e93de461e04da431c70f49b992561dcfb18a91f33e",
}


def test_operation_digests_do_not_drift() -> None:
    assert {operation.operation_id: operation.digest() for operation in AUTONOMY_OPERATIONS} == _PINNED
    assert CORE_CATALOG.extended(*AUTONOMY_OPERATIONS).digest() != CORE_CATALOG.digest()


def test_envelope_matches_the_design_schema_and_carries_no_authority() -> None:
    design = json.loads(_DESIGN.read_text(encoding="utf-8"))

    assert set(AutonomyEnvelope.model_fields) == set(design["properties"])
    required = {name for name, field in AutonomyEnvelope.model_fields.items() if field.is_required()}
    assert required == set(design["required"])


def _layer(world: World) -> SfxServiceLayer:
    handlers = autonomy_handlers(
        world.service,
        scope=SCOPE,
        approver=evidence(),
        principal=principal(),
        contributors=(AUTHOR,),
    )
    return SfxServiceLayer(CORE_CATALOG.extended(*AUTONOMY_OPERATIONS), {**CORE_HANDLERS, **handlers})


def _context(**changes: str) -> SfxRequestContext:
    return SfxRequestContext.model_validate(
        {"door": "STUDIO", "credential": "IDP_BEARER", "tenant_id": TENANT, **changes}
    )


def _query(tenant_id: str = TENANT) -> bytes:
    return json.dumps(
        GrantQuery.sealed(tenant_id=tenant_id, scenario_id=SCENARIO, mission_id=MISSION).model_dump(mode="json")
    ).encode()


def test_record_and_status_through_the_service_layer(world: World) -> None:
    layer = _layer(world)
    request = world.request()
    content = json.dumps(request.model_dump(mode="json", by_alias=True)).encode()

    recorded = layer.invoke("sfx.autonomy_record", content, _context())
    status = layer.invoke("sfx.autonomy_status", _query(), _context())

    assert recorded.record is not None and recorded.record["state"] == "ACTIVE"
    assert status.record is not None and status.record["envelope_digest"] == request.envelope.canonical_digest


@pytest.mark.parametrize("changes", [{"credential": "API_KEY"}, {"actor_kind": "AGENT"}])
def test_key_or_agent_cannot_record(world: World, changes: dict[str, str]) -> None:
    content = json.dumps(world.request().model_dump(mode="json", by_alias=True)).encode()

    with pytest.raises(SfxPolicyError):
        _layer(world).invoke("sfx.autonomy_record", content, _context(**changes))


def test_payload_of_another_tenant_is_refused(world: World) -> None:
    content = json.dumps(
        GrantQuery.sealed(tenant_id="tenant-other", scenario_id=SCENARIO, mission_id=MISSION).model_dump(mode="json")
    ).encode()

    with pytest.raises(SfxError):
        _layer(world).invoke("sfx.autonomy_status", content, _context())
