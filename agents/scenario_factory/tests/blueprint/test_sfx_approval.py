# © Artur Czarnecki. All rights reserved.

"""SFS-W1-06: approval as a decision binding (OD-SFX-17, OD-SFX-18)."""

from __future__ import annotations

from typing import Any

import pytest
from intergrax.contracts.agent_run_enums import PrincipalType
from intergrax.contracts.collaborative_work import PrincipalKind
from intergrax.contracts.human_approver import HumanApproverAuthMode

from agents.scenario_factory import contracts as c
from agents.scenario_factory.blueprint import ApprovalError
from agents.scenario_factory.tests.blueprint.support import (
    APPROVER,
    Composed,
    Harness,
    composed,
    evidence,
    principal,
    proposal,
)
from agents.scenario_factory.tests.ref1_fixtures import build

pytestmark = pytest.mark.unit


def _approve(harness: Harness, item: Composed, **overrides: Any) -> c.ScenarioApprovalRef:
    arguments: dict[str, Any] = {
        "approval_kind": "BLUEPRINT_APPROVAL",
        "artifact": item.blueprint,
        "reviewed_digest": item.blueprint.canonical_digest,
        "decision_proposal": proposal(),
        "approver": evidence(),
        "principal": principal(),
        "contributors": (item.spec.created_by,),
        **overrides,
    }
    arguments.setdefault("version_ref", harness.publish(item.blueprint))
    return harness.service.approve(**arguments)


def _require(harness: Harness, item: Composed, approval: c.ScenarioApprovalRef, blueprint=None) -> None:
    harness.service.require_valid(
        approval,
        blueprint or item.blueprint,
        approval_kind="BLUEPRINT_APPROVAL",
        contributors=(item.spec.created_by,),
    )


def test_a_human_approval_binds_the_exact_digest() -> None:
    harness, item = Harness(), composed()
    approval = _approve(harness, item)
    assert approval.approved_artifact_digest == item.blueprint.canonical_digest
    assert approval.approver.principal_id == APPROVER
    _require(harness, item, approval)


@pytest.mark.parametrize(
    "overrides",
    [
        {"approver": evidence(auth_mode=HumanApproverAuthMode.API_KEY)},
        {"approver": evidence(auth_mode=HumanApproverAuthMode.LOCAL_DEVELOPMENT)},
        {"approver": evidence(principal_type=PrincipalType.SERVICE)},
        {"principal": principal(kind=PrincipalKind.AGENT)},
        {"principal": principal("user-other")},
        {"approver": evidence(tenant_id="tenant-other")},
        {"principal": principal(tenant_id="tenant-other")},
        {"decision_proposal": proposal("tenant-other")},
        {"reviewed_digest": "sha256:" + "0" * 64},
    ],
)
def test_non_human_foreign_or_stale_approvals_are_refused(overrides: dict[str, Any]) -> None:
    with pytest.raises(ApprovalError):
        _approve(Harness(), composed(), **overrides)


@pytest.mark.parametrize("author", ["user-composer", "user-author"])
def test_self_approval_is_refused(author: str) -> None:
    with pytest.raises(ApprovalError, match="self-approval"):
        _approve(Harness((author,)), composed(), approver=evidence(author), principal=principal(author))


def test_a_changed_blueprint_invalidates_the_approval() -> None:
    harness, item = Harness(), composed()
    approval = _approve(harness, item)
    changed = composed(objective="Another goal", previous=item.blueprint)
    with pytest.raises(ApprovalError, match="changed after approval"):
        _require(harness, item, approval, changed.blueprint)


def test_an_approval_without_a_binding_is_not_valid() -> None:
    item = composed()
    approval = _approve(Harness(), item)
    with pytest.raises(ApprovalError, match="no decision binding"):
        _require(Harness(), item, approval)


def test_one_decision_cannot_approve_twice() -> None:
    harness, item = Harness((APPROVER, "user-second")), composed()
    version_ref = harness.publish(item.blueprint)
    decision = proposal()
    first = _approve(harness, item, version_ref=version_ref, decision_proposal=decision)
    replay = _approve(harness, item, version_ref=version_ref, decision_proposal=decision)
    assert replay.canonical_digest == first.canonical_digest
    with pytest.raises(ApprovalError, match="another approval"):
        _approve(
            harness,
            item,
            version_ref=version_ref,
            decision_proposal=decision,
            approver=evidence("user-second"),
            principal=principal("user-second"),
        )


def test_dossier_export_needs_its_own_human_decision() -> None:
    harness, item = Harness(), composed()
    decision = proposal()
    _approve(harness, item, decision_proposal=decision)
    dossier = build(c.ScenarioAdmissionDossier)
    version_ref = harness.publish(dossier)
    export: dict[str, Any] = {
        "approval_kind": "DOSSIER_EXPORT",
        "artifact": dossier,
        "reviewed_digest": dossier.canonical_digest,
        "version_ref": version_ref,
    }
    with pytest.raises(ApprovalError, match="another approval"):
        _approve(harness, item, decision_proposal=decision, **export)
    assert _approve(harness, item, **export).approval_kind == "DOSSIER_EXPORT"
