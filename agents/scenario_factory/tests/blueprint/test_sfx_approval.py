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
from agents.scenario_factory.persistence.approval_subject import RecordedRejection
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


def _reject(harness: Harness, item: Composed, **overrides: Any) -> RecordedRejection:
    arguments: dict[str, Any] = {
        "approval_kind": "BLUEPRINT_APPROVAL",
        "artifact": item.blueprint,
        "reviewed_digest": item.blueprint.canonical_digest,
        "approver": evidence(),
        "principal": principal(),
        "contributors": (item.spec.created_by,),
        "reason": "The plan misses an integration.",
        **overrides,
    }
    if "version_ref" not in arguments:
        arguments["version_ref"] = harness.publish(item.blueprint)
    return harness.service.reject(**arguments)


def _decisions(harness: Harness) -> PlatformApprovalDecisions:
    return PlatformApprovalDecisions(human_records=harness.human_records, finalizations=harness.finalizations)


def _proposal(item: Composed):
    return approval_proposal(approval_subject("BLUEPRINT_APPROVAL", item.blueprint))


def test_an_interrupted_approval_is_finished_before_the_other_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    harness, item = Harness(), composed()
    version_ref = harness.publish(item.blueprint)

    def _crash(*_args: Any, **_keywords: Any) -> Any:
        raise RuntimeError("crash after the human record")

    with monkeypatch.context() as mp:
        mp.setattr(PlatformApprovalDecisions, "_commit", _crash)
        with pytest.raises(RuntimeError):
            _approve(harness, item, version_ref=version_ref)
    assert _records(harness) == 1

    with pytest.raises(ApprovalError) as refused:
        _reject(harness, item, version_ref=version_ref)
    assert refused.value.code == "sfx.approval.decision_pending"

    _require(harness, item, _approve(harness, item, version_ref=version_ref))
    assert _records(harness) == 1


def test_the_first_reason_of_an_approval_is_the_one_on_record() -> None:
    harness, item = Harness(), composed()
    version_ref = harness.publish(item.blueprint)

    _approve(harness, item, version_ref=version_ref, reason="Fits the goal.")
    _approve(harness, item, version_ref=version_ref, reason="Another reason.")

    reason = _decisions(harness).recorded_reason(_proposal(item), approver_principal_id=APPROVER)
    assert reason == "Fits the goal."


def test_an_approval_recorded_without_a_reason_states_none() -> None:
    harness, item = Harness(), composed()
    _approve(harness, item)

    assert _decisions(harness).recorded_reason(_proposal(item), approver_principal_id=APPROVER) is None


def test_a_rejection_is_final_and_keeps_the_first_reason() -> None:
    harness, item = Harness(), composed()
    version_ref = harness.publish(item.blueprint)

    first = _reject(harness, item, version_ref=version_ref)
    again = _reject(harness, item, version_ref=version_ref, reason="Another reason.")

    assert again == first
    assert first.reason == "The plan misses an integration."
    assert first.principal_id == APPROVER
    assert _decisions(harness).rejection(_proposal(item)) == first


def test_a_rejected_version_is_not_approved() -> None:
    harness, item = Harness(), composed()
    version_ref = harness.publish(item.blueprint)
    _reject(harness, item, version_ref=version_ref)

    with pytest.raises(ApprovalError) as refused:
        _approve(harness, item, version_ref=version_ref, reason="Fits the goal.")

    assert refused.value.code == "sfx.approval.version_rejected"
    assert _decisions(harness).recorded_reason(_proposal(item), approver_principal_id=APPROVER) is None


def test_an_approved_version_is_not_rejected() -> None:
    harness, item = Harness(), composed()
    version_ref = harness.publish(item.blueprint)
    approval = _approve(harness, item, version_ref=version_ref)

    with pytest.raises(ApprovalError) as refused:
        _reject(harness, item, version_ref=version_ref)

    assert refused.value.code == "sfx.approval.already_approved"
    assert _decisions(harness).rejection(_proposal(item)) is None
    _require(harness, item, approval)


@pytest.mark.parametrize(
    "overrides",
    [
        {"approver": evidence(auth_mode=HumanApproverAuthMode.API_KEY)},
        {"principal": principal(kind=PrincipalKind.AGENT)},
        {"principal": principal(tenant_id="tenant-other")},
        {"reviewed_digest": "sha256:" + "0" * 64},
    ],
)
def test_non_human_foreign_or_stale_rejections_record_nothing(overrides: dict[str, Any]) -> None:
    harness, item = Harness(), composed()

    with pytest.raises(ApprovalError):
        _reject(harness, item, **overrides)

    assert _decisions(harness).rejection(_proposal(item)) is None


def test_the_author_does_not_reject_their_own_design() -> None:
    with pytest.raises(ApprovalError, match="self-approval"):
        _reject(
            Harness(("user-author",)), composed(), approver=evidence("user-author"), principal=principal("user-author")
        )
