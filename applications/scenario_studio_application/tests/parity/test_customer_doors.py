# © Artur Czarnecki. All rights reserved.

"""Customer closing and the audit export at the doors of the composed Studio (SFP-S13-01)."""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from agents.scenario_factory.services.operations import build_service_layer
from intergrax.http_auth.harness_principal import HarnessAuthenticatedPrincipal

from scenario_studio_application.tests.parity import customer_worlds
from scenario_studio_application.tests.parity.customer_worlds import CUSTOMER_WORKSPACE
from scenario_studio_application.tests.parity.doors import DOORS
from scenario_studio_application.tests.parity.test_pc4_semantics import encode
from scenario_studio_application.tests.parity.test_register_doors import _caller, _code
from scenario_studio_application.tests.serving import lifecycle_support as studio_support

pytestmark = pytest.mark.unit


def _send(
    studio: studio_support.Studio,
    operation_id: str,
    command: dict[str, Any],
    caller: HarnessAuthenticatedPrincipal,
    door: str = "STUDIO",
) -> dict[str, Any]:
    """A call made in the workspace the command names (the customer's, unless it names none)."""
    workspace = command.get("workspace_id", CUSTOMER_WORKSPACE)
    content = encode({"workspace_id": workspace, **command})
    return DOORS[door](build_service_layer(studio.ports), operation_id, content, caller, workspace=workspace)


def test_another_tenant_learns_and_changes_nothing(tmp_path: Path) -> None:
    studio = studio_support.Studio(tmp_path)
    approval = customer_worlds.seed_close(studio)
    stranger = _caller(studio_support.OPERATOR, tenant_id="tenant-b")
    before = studio.stored()

    for operation_id, command in (
        ("sfx.customer_open", {"workspace_id": CUSTOMER_WORKSPACE, "order": customer_worlds.order()}),
        ("sfx.customer_request_closure", {"workspace_id": CUSTOMER_WORKSPACE, "reason_code": "contract-ended"}),
        ("sfx.customer_close", approval),
        (
            "sfx.audit_export_prepare",
            {"workspace_id": studio_support.WORKSPACE, "period": customer_worlds.PERIOD},
        ),
    ):
        for door in DOORS:
            body = _send(studio, operation_id, command, stranger, door)
            assert "sfx.error" in body, operation_id
            assert "contract-ended" not in str(body)

    assert studio.stored() == before
    assert not list((studio.generated / "exports").glob("**/*"))


def test_opening_needs_a_verified_person_who_administers_every_workspace(tmp_path: Path) -> None:
    studio = studio_support.Studio(tmp_path)
    command = customer_worlds.seed_open(studio)
    two = {**command["order"], "workspace_ids": [CUSTOMER_WORKSPACE, "workspace-d"]}
    admin = _caller(studio_support.OPERATOR)
    by_key = _caller(studio_support.OPERATOR, auth_mode="api_key")

    keyed = _send(studio, "sfx.customer_open", command, by_key)
    assert _code(keyed) == "sfx.policy.authority_exceeded"
    outsider = _send(studio, "sfx.customer_open", command, _caller(studio_support.APPROVER))
    assert _code(outsider) == "sfx.policy.not_a_workspace_member"
    wider = _send(studio, "sfx.customer_open", {**command, "order": two}, admin)
    assert _code(wider) == "sfx.policy.not_a_workspace_member"


def test_closing_waits_for_an_approved_export_and_says_what_is_not_proven(tmp_path: Path) -> None:
    studio = studio_support.Studio(tmp_path)
    seed = customer_worlds._with_ticking_clock(customer_worlds.seed_close)
    frozen = customer_worlds.composition.datetime
    try:
        command = seed(studio)
        admin = _caller(studio_support.OPERATOR)
        approver = _caller(studio_support.APPROVER)

        waiting = _send(studio, "sfx.customer_close", command, admin)["record"]
        assert waiting.get("status") == "AWAITING_EXPORT_APPROVAL", waiting
        assert waiting["proof"] is None and waiting["export_directory"] is None
        manifest = waiting["manifest"]
        export_approval = _send(
            studio,
            "sfx.audit_export_approve",
            {"manifest": manifest, "reviewed_digest": manifest["canonical_digest"], "reason": "the customer's copy"},
            approver,
        )["record"]
        closed = _send(studio, "sfx.customer_close", {**command, "export_approval": export_approval}, admin)["record"]
    finally:
        customer_worlds.composition.datetime = frozen

    assert closed["proof"]["not_proven"], closed
    exports = studio.generated / "exports"
    assert list((exports / closed["export_directory"]).iterdir())


def test_an_export_is_refused_by_a_host_without_a_durable_write_ledger(tmp_path: Path) -> None:
    studio = studio_support.Studio(tmp_path)
    studio.ports = replace(studio.ports, audit_export=None)

    command = {"workspace_id": studio_support.WORKSPACE, "period": customer_worlds.PERIOD}

    body = _send(studio, "sfx.audit_export_prepare", command, _caller(studio_support.OPERATOR))

    assert _code(body) == "sfx.port.unbound"
    assert "write ledger" in str(body)


def test_the_author_of_an_export_does_not_approve_it(tmp_path: Path) -> None:
    studio = studio_support.Studio(tmp_path)
    command = customer_worlds.seed_audit_approval(studio)

    command["workspace_id"] = studio_support.WORKSPACE

    body = _send(studio, "sfx.audit_export_approve", command, _caller(studio_support.OPERATOR))

    assert "sfx.error" in body, body


def test_every_file_of_an_approved_package_is_the_one_its_manifest_lists(tmp_path: Path) -> None:
    studio = studio_support.Studio(tmp_path)
    command = customer_worlds.seed_audit_package(studio)
    command["workspace_id"] = studio_support.WORKSPACE

    package = _send(studio, "sfx.audit_export_package", command, _caller(studio_support.OPERATOR))["record"]

    files = {item["path"]: base64.b64decode(item["content_base64"]) for item in package["package_files"]}
    manifest_bytes = files.pop("manifest.json")
    stated = json.loads(manifest_bytes)
    del files["approval.json"]
    # The canonical form of the manifest leaves its digest out, so the bytes hash to it.
    assert "sha256:" + hashlib.sha256(manifest_bytes).hexdigest() == command["manifest"]["canonical_digest"]
    assert {item["path"]: item["sha256"] for item in stated["files"]} == {
        path: "sha256:" + hashlib.sha256(body).hexdigest() for path, body in files.items()
    }
