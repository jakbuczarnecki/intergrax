# © Artur Czarnecki. All rights reserved.

"""The register at the doors of the production composition: tenants, persons and pages (SFP-S13-01)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from agents.scenario_factory.services.operations import build_service_layer
from intergrax.http_auth.harness_principal import HarnessAuthenticatedPrincipal

from scenario_studio_application.tests.parity import register_worlds
from scenario_studio_application.tests.parity.doors import DOORS
from scenario_studio_application.tests.parity.test_pc4_semantics import encode
from scenario_studio_application.tests.serving import lifecycle_support as studio_support
from scenario_studio_application.tests.support import principal

pytestmark = pytest.mark.unit


def _caller(user_id: str, **changes: Any) -> HarnessAuthenticatedPrincipal:
    return principal(tenant_id=changes.pop("tenant_id", studio_support.TENANT), user_id=user_id, **changes)


def _send(
    studio: studio_support.Studio,
    operation_id: str,
    command: dict[str, Any],
    caller: HarnessAuthenticatedPrincipal,
    door: str = "STUDIO",
) -> dict[str, Any]:
    layer = build_service_layer(studio.ports)
    content = encode({"workspace_id": studio_support.WORKSPACE, **command})
    return DOORS[door](layer, operation_id, content, caller, workspace=studio_support.WORKSPACE)


def _code(body: dict[str, Any]) -> str:
    return body["sfx.error"]["code"]


def test_another_tenant_learns_nothing_of_the_register_or_of_a_use(tmp_path: Path) -> None:
    studio = studio_support.Studio(tmp_path)
    approval = register_worlds.seed_use_approval(studio)
    stranger = _caller(studio_support.APPROVER, tenant_id="tenant-b")
    use_query = {"scenario_id": "beta", "system_id": "erp", "source_scenario_id": "alpha"}

    for operation_id, command in (
        ("sfx.register_read", {}),
        ("sfx.register_read_use", use_query),
        ("sfx.register_approve_use", approval),
    ):
        for door in DOORS:
            body = _send(studio, operation_id, command, stranger, door)
            assert "sfx.error" in body, operation_id
            assert not any(word in str(body) for word in ("alpha", "beta", "erp"))


def test_only_another_person_with_a_verified_identity_approves_a_use(tmp_path: Path) -> None:
    studio = studio_support.Studio(tmp_path)
    order = register_worlds.seed_declaration(studio)
    author = _caller(studio_support.OPERATOR)
    approver = _caller(studio_support.APPROVER)
    use = _send(studio, "sfx.register_declare_use", order, author)["record"]
    command = {
        "scenario_id": "beta",
        "use_ref": {
            "schema_id": "sfx.integration_use.v1",
            "artifact_id": use["artifact_id"],
            "version": use["version"],
            "canonical_digest": use["canonical_digest"],
        },
        "reviewed_digest": use["canonical_digest"],
        "reason": "the same system, reading only",
    }
    query = {"scenario_id": "beta", "system_id": "erp", "source_scenario_id": "alpha"}

    assert _code(_send(studio, "sfx.register_approve_use", command, author)) == "sfx.approval.self_approval"
    service = _caller(studio_support.APPROVER, auth_mode="api_key")
    assert _code(_send(studio, "sfx.register_approve_use", command, service)).startswith("sfx.policy.")
    agent = _send(studio, "sfx.register_approve_use", command, service, "MCP")
    assert _code(agent).startswith("sfx.policy.")
    assert _send(studio, "sfx.register_read_use", query, author)["record"]["approved"] is False

    assert "sfx.error" not in _send(studio, "sfx.register_approve_use", command, approver)

    read = _send(studio, "sfx.register_read_use", query, author)["record"]
    assert read["approved"] is True
    assert read["approval"]["approver"]["principal_id"] == studio_support.APPROVER


def test_the_register_is_read_one_page_of_scenarios_at_a_time(tmp_path: Path) -> None:
    studio = studio_support.Studio(tmp_path)
    register_worlds.seed_register(studio)
    caller = _caller(studio_support.OPERATOR)
    seen: list[str] = []
    after: str | None = None

    while True:
        page = _send(studio, "sfx.register_read", {"limit": 1, "after_scenario_id": after}, caller)["record"]
        ids = {item["scenario_id"] for item in [*page["scenarios"], *page["gaps"]]}
        assert len(ids) == 1
        seen.extend(ids)
        after = page["next_after_scenario_id"]
        if after is None:
            break

    assert seen == sorted(set(seen))
    assert {"alpha", "beta", "ref1"} <= set(seen)
