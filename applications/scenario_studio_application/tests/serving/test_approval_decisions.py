# © Artur Czarnecki. All rights reserved.

"""SFS-W4-02: reasons, rejection and the approver's reads through the Studio door."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from scenario_studio_application.tests.serving import lifecycle_support as support

pytestmark = pytest.mark.unit

_WHY = "The plan misses an integration."


def _blueprinted(root: Path) -> support.Studio:
    studio = support.Studio(root)
    studio.walk_to("BLUEPRINTED")
    return studio


def _body(studio: support.Studio, **overrides: Any) -> dict[str, Any]:
    return {"scenario_id": support.SCENARIO, **studio.approval_body(), "reason": _WHY, **overrides}


def _pending(studio: support.Studio) -> list[str]:
    return [item["scenario_id"] for item in studio.ok("sfx.list_pending_approvals")["pending"]]


def _package(studio: support.Studio) -> dict[str, Any]:
    return studio.ok("sfx.read_approval_package", scenario_id=support.SCENARIO, version=studio.blueprint["version"])


@pytest.mark.parametrize("operation_id", ["sfx.approve_blueprint", "sfx.reject_blueprint"])
@pytest.mark.parametrize("reason", ["", "   ", "x" * 2001])
def test_a_decision_needs_a_bounded_reason(tmp_path: Path, operation_id: str, reason: str) -> None:
    studio = _blueprinted(tmp_path)

    code = studio.refused(operation_id, support.APPROVER, **_body(studio, reason=reason))

    assert code == "sfx.validation.failed"
    assert _pending(studio) == [support.SCENARIO]


def test_a_rejection_is_listed_and_is_no_approval(tmp_path: Path) -> None:
    studio = _blueprinted(tmp_path)
    assert _pending(studio) == [support.SCENARIO]

    studio.ok("sfx.reject_blueprint", support.APPROVER, **_body(studio))

    [rejection] = studio.ok("sfx.list_rejections")["rejections"]
    assert (rejection["reason"], rejection["status"]) == (_WHY, "CURRENT")
    assert rejection["rejected_by"]["principal_id"] == support.APPROVER
    assert studio.ok("sfx.list_approvals")["approvals"] == []
    assert studio.state() == "BLUEPRINTED"
    assert _pending(studio) == []
    package = _package(studio)
    assert package["rejection"] == rejection
    assert package["approvals"] == []
    assert studio.refused("sfx.approve_blueprint", support.APPROVER, **_body(studio)) == (
        "sfx.approval.version_rejected"
    )


def test_the_author_and_a_stale_digest_reject_nothing(tmp_path: Path) -> None:
    studio = _blueprinted(tmp_path)

    own = studio.refused("sfx.reject_blueprint", support.OPERATOR, **_body(studio))
    stale = studio.refused(
        "sfx.reject_blueprint", support.APPROVER, **_body(studio, reviewed_digest="sha256:" + "0" * 64)
    )

    assert (own, stale) == ("sfx.approval.self_approval", "sfx.approval.stale_digest")
    assert studio.ok("sfx.list_rejections")["rejections"] == []


def test_the_package_states_the_exact_version_and_who_may_not_decide(tmp_path: Path) -> None:
    studio = _blueprinted(tmp_path)

    package = _package(studio)

    assert package["artifact_ref"]["canonical_digest"] == studio.blueprint["canonical_digest"]
    assert package["status"] == "CURRENT"
    assert support.OPERATOR in [item["principal_id"] for item in package["contributors"]]
    assert all(not point["requires_human_approval"] for point in package["automatic_decision_points"])
    assert package["previous_approved_ref"] is None
    assert package["last_verdict"] is None
