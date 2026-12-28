# © Artur Czarnecki. All rights reserved.

"""SFS-W1-06: approval as a decision binding (OD-SFX-17, OD-SFX-18)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from intergrax.contracts.agent_run_enums import PrincipalType
from intergrax.contracts.collaborative_work import PrincipalKind
from intergrax.contracts.human_approver import HumanApproverAuthMode

from agents.scenario_factory import contracts as c
from agents.scenario_factory.blueprint import ApprovalError
from agents.scenario_factory.blueprint.approval import approval_subject
from agents.scenario_factory.persistence import SfxScope, approval_proposal
from agents.scenario_factory.services.decisions import PlatformApprovalDecisions
from agents.scenario_factory.tests.blueprint.support import (
    APPROVER,
    TENANT,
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
        "approver": evidence(),
        "principal": principal(),
        "contributors": (item.spec.created_by,),
        **overrides,
    }
    if "version_ref" not in arguments:  # publishing one version twice is refused
        arguments["version_ref"] = harness.publish(item.blueprint)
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


def _records(harness: Harness) -> int:
    return harness.human_records.summarize_queue(TENANT).get("approve", 0)


def test_a_retry_finishes_the_same_decision_and_a_second_person_adds_none() -> None:
    harness, item = Harness((APPROVER, "user-second")), composed()
    version_ref = harness.publish(item.blueprint)
    first = _approve(harness, item, version_ref=version_ref)
    replay = _approve(harness, item, version_ref=version_ref)
    assert replay.canonical_digest == first.canonical_digest
    assert _records(harness) == 1
    with pytest.raises(ApprovalError, match="another approval"):
        _approve(
            harness,
            item,
            version_ref=version_ref,
            approver=evidence("user-second"),
            principal=principal("user-second"),
        )
    assert _records(harness) == 1


def test_a_crash_between_the_decision_and_the_binding_is_finished_by_a_retry() -> None:
    harness, item = Harness(), composed()
    version_ref = harness.publish(item.blueprint)
    bindings = harness.service._bindings
    create = bindings.create_binding

    def _crash(request: Any) -> Any:
        raise RuntimeError("crash before the binding")

    bindings.create_binding = _crash  # type: ignore[method-assign]
    with pytest.raises(RuntimeError):
        _approve(harness, item, version_ref=version_ref)
    bindings.create_binding = create  # type: ignore[method-assign]

    _require(harness, item, _approve(harness, item, version_ref=version_ref))
    assert _records(harness) == 1


@pytest.mark.parametrize(
    "overrides",
    [
        {"reviewed_digest": "sha256:" + "0" * 64},
        {"approver": evidence(auth_mode=HumanApproverAuthMode.API_KEY)},
        {"approver": evidence("user-composer"), "principal": principal("user-composer")},
        {"approver": evidence("user-nobody"), "principal": principal("user-nobody")},
        {"decision_proposal": proposal()},
    ],
)
def test_a_refused_caller_leaves_no_decision_record(overrides: dict[str, Any]) -> None:
    harness = Harness()
    with pytest.raises(ApprovalError):
        _approve(harness, composed(), **overrides)
    assert _records(harness) == 0


def test_a_decision_is_approved_only_for_its_subject_and_approver() -> None:
    harness, item = Harness(), composed()
    _approve(harness, item)
    decisions = PlatformApprovalDecisions(human_records=harness.human_records, finalizations=harness.finalizations)
    subject = approval_subject("BLUEPRINT_APPROVAL", item.blueprint)
    scope = SfxScope(subject.tenant_id, subject.workspace_id)
    proposed = approval_proposal(subject)

    assert decisions.is_approved(scope, proposed, subject=subject, approver_principal_id=APPROVER)
    assert not decisions.is_approved(scope, proposed, subject=subject, approver_principal_id="user-second")
    for other in (
        replace(subject, approval_kind="SANDBOX_CERTIFICATION"),
        replace(subject, version=2),
        replace(subject, digest="sha256:" + "0" * 64),
        replace(subject, scenario_id="ref2"),
    ):
        assert not decisions.is_approved(scope, proposed, subject=other, approver_principal_id=APPROVER)
        assert not decisions.is_approved(scope, approval_proposal(other), subject=other, approver_principal_id=APPROVER)


def test_dossier_export_has_its_own_human_decision() -> None:
    harness, item = Harness(), composed()
    _approve(harness, item)
    dossier = build(c.ScenarioAdmissionDossier)
    export: dict[str, Any] = {
        "approval_kind": "DOSSIER_EXPORT",
        "artifact": dossier,
        "reviewed_digest": dossier.canonical_digest,
        "version_ref": harness.publish(dossier),
    }
    assert _approve(harness, item, **export).approval_kind == "DOSSIER_EXPORT"
    assert _records(harness) == 2
