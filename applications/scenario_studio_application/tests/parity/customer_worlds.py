# © Artur Czarnecki. All rights reserved.

"""Worlds of the customer and audit export doors, over the composed Studio (synthetic tenant only).

The customer is opened in a workspace of its own: opening writes the approval profile of that
workspace, and the walked scenario of the Studio fixture already has its own.
"""

from __future__ import annotations

from datetime import datetime, timedelta, tzinfo
from itertools import count
from pathlib import Path
from typing import Any

from intergrax.collaborative_work.repository import CreateWorkspaceMembershipCommand
from intergrax.contracts.collaborative_work import MembershipStatus, WorkspaceMembershipRole

from scenario_studio_application.host import composition
from scenario_studio_application.tests.parity import worlds
from scenario_studio_application.tests.serving import lifecycle_support as studio_support

CUSTOMER_WORKSPACE = "workspace-c"
PERIOD = {"start": "2000-01-01T00:00:00.000000Z", "end": studio_support.NOW}


def order() -> dict[str, Any]:
    return {
        "workspace_ids": [CUSTOMER_WORKSPACE],
        "members": [
            {"principal_id": studio_support.APPROVER, "role": "member", "approves": True},
            {"principal_id": studio_support.OPERATOR, "role": "admin", "approves": True},
        ],
        "limits": {"retention_days": 30, "max_processings": 1},
    }


def admin_of_new_workspace(studio: studio_support.Studio, workspace_id: str = CUSTOMER_WORKSPACE) -> None:
    """What the host's membership command writes before a customer is opened."""
    studio.memberships.create(
        CreateWorkspaceMembershipCommand(
            tenant_id=studio_support.TENANT,
            workspace_id=workspace_id,
            membership_id=f"membership-{studio_support.OPERATOR}",
            principal_id=studio_support.OPERATOR,
            role=WorkspaceMembershipRole.ADMIN,
            status=MembershipStatus.ACTIVE,
        )
    )


def _ok(studio: studio_support.Studio, operation_id: str, user: str, **body: Any) -> dict[str, Any]:
    return studio.ok(operation_id, user, workspace_id=CUSTOMER_WORKSPACE, **body)


def seed_open(studio: studio_support.Studio) -> dict[str, Any]:
    admin_of_new_workspace(studio)
    return {"workspace_id": CUSTOMER_WORKSPACE, "order": order()}


def seed_request(studio: studio_support.Studio) -> dict[str, Any]:
    _ok(studio, "sfx.customer_open", studio_support.OPERATOR, **{"order": seed_open(studio)["order"]})
    return {"workspace_id": CUSTOMER_WORKSPACE, "reason_code": "contract-ended"}


def seed_approval(studio: studio_support.Studio) -> dict[str, Any]:
    command = seed_request(studio)
    request = _ok(studio, "sfx.customer_request_closure", studio_support.OPERATOR, reason_code=command["reason_code"])
    return {
        "workspace_id": CUSTOMER_WORKSPACE,
        "reviewed_digest": request["canonical_digest"],
        "reason": "the contract ended",
    }


def seed_close(studio: studio_support.Studio) -> dict[str, Any]:
    command = seed_approval(studio)
    approval = _ok(
        studio,
        "sfx.customer_approve_closure",
        studio_support.APPROVER,
        reviewed_digest=command["reviewed_digest"],
        reason=command["reason"],
    )
    return {"workspace_id": CUSTOMER_WORKSPACE, "approval": approval}


def seed_audit(studio: studio_support.Studio) -> dict[str, Any]:
    studio.walk_to("APPROVED")
    return {"period": dict(PERIOD)}


def seed_audit_approval(studio: studio_support.Studio) -> dict[str, Any]:
    command = seed_audit(studio)
    manifest = studio.ok("sfx.audit_export_prepare", **command)
    return {"manifest": manifest, "reviewed_digest": manifest["canonical_digest"], "reason": "handed to the customer"}


def seed_audit_package(studio: studio_support.Studio) -> dict[str, Any]:
    command = seed_audit_approval(studio)
    approval = studio.ok("sfx.audit_export_approve", studio_support.APPROVER, **command)
    return {"manifest": command["manifest"], "approval": approval}


class _Ticking(datetime):
    """A clock that moves by itself and alike in every world: a closing exports an ended period."""

    ticks = count(1)

    @classmethod
    def now(cls, tz: tzinfo | None = None) -> _Ticking:
        return cls.fromisoformat(studio_support.NOW) + timedelta(milliseconds=next(cls.ticks))


def _close_world(root: Path, door: str) -> worlds.World:
    world = worlds._studio_world(
        _with_ticking_clock(seed_close), user_id=studio_support.APPROVER, workspace_id=CUSTOMER_WORKSPACE
    )(root, door)
    return world


def _with_ticking_clock(seed: worlds.Seed) -> worlds.Seed:
    def seeded(studio: studio_support.Studio) -> dict[str, Any]:
        _Ticking.ticks = count(1)
        # Over the frozen clock of the world, which undoes both when it closes.
        composition.datetime = _Ticking
        return seed(studio)

    return seeded


def _customer(seed: worlds.Seed, user_id: str = studio_support.OPERATOR) -> worlds.Build:
    return worlds._studio_world(seed, user_id=user_id, workspace_id=CUSTOMER_WORKSPACE)


CUSTOMER_WORLDS: dict[str, worlds.Build] = {
    "sfx.customer_open": _customer(seed_open),
    "sfx.customer_request_closure": _customer(seed_request),
    "sfx.customer_approve_closure": _customer(seed_approval, studio_support.APPROVER),
    "sfx.customer_close": _close_world,
    "sfx.audit_export_prepare": worlds._studio_world(seed_audit),
    "sfx.audit_export_approve": worlds._studio_world(seed_audit_approval, user_id=studio_support.APPROVER),
    "sfx.audit_export_package": worlds._studio_world(seed_audit_package),
}
