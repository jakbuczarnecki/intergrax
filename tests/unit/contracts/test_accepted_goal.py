# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Accepted goal contract (IIS-W2-01)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from datetime import UTC, datetime, timedelta, timezone

import pytest
from intergrax.contracts.accepted_goal import (
    AcceptedGoal,
    AcceptedGoalId,
    ConflictingGoalCriteriaError,
    DuplicateGoalCriterionError,
    GoalChange,
    GoalCriteriaAuthorityRequiredError,
    GoalCriterionId,
    GoalDigestMismatchError,
    GoalIdentityMismatchError,
    GoalSuccessCriterion,
    GoalTenantMismatchError,
    InvalidGoalFieldError,
    MissingGoalFieldError,
    MissingMandatoryCriterionError,
    StaleGoalRevisionError,
    UnchangedGoalRevisionError,
    UnknownGoalFieldError,
    UnknownGoalSchemaVersionError,
    accepted_goal_from_wire,
    revise_accepted_goal,
)
from intergrax.contracts.actor_identity import ActorKind
from intergrax.contracts.decision_verification import VerificationStageKind

pytestmark = pytest.mark.unit

_GOAL_ID = AcceptedGoalId("goal_" + "a" * 32)
_AT = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)


def _criterion(
    criterion_id: str = "c-report",
    *,
    statement: str = "Report lists every open invoice",
    mandatory: bool = True,
    verification_ref: str = "oracle:invoices@1",
) -> GoalSuccessCriterion:
    return GoalSuccessCriterion(
        criterion_id=GoalCriterionId(criterion_id),
        statement=statement,
        mandatory=mandatory,
        verification_stage_kind=VerificationStageKind("deterministic.domain_oracle"),
        verification_ref=verification_ref,
        evidence_expectation="Artifact reference with digest",
    )


_SECOND = _criterion("c-style", statement="Report is readable", mandatory=False)


def _goal(**overrides: object) -> AcceptedGoal:
    values: dict[str, object] = {
        "goal_id": _GOAL_ID,
        "tenant_id": "tenant-a",
        "revision": 1,
        "parent": None,
        "objective": "Reconcile December invoices",
        "success_criteria": (_criterion(), _SECOND),
        "constraints": ("No external writes", "Finish before month close"),
        "scope_refs": ("scope:ledger", "scope:invoices"),
        "input_refs": ("input:export-1",),
        "budget_ref": "budget:grant-1",
        "policy_refs": ("policy:autonomy-1", "policy:capability-1"),
        "accepted_by_kind": ActorKind.USER,
        "accepted_by_actor_id": "user-1",
        "accepted_at": _AT,
    }
    values.update(overrides)
    return AcceptedGoal(**values)


def _change(**overrides: object) -> GoalChange:
    values: dict[str, object] = {
        "goal_id": _GOAL_ID,
        "tenant_id": "tenant-a",
        "expected_revision": 1,
        "accepted_by_kind": ActorKind.USER,
        "accepted_by_actor_id": "user-2",
        "accepted_at": _AT + timedelta(hours=1),
    }
    values.update(overrides)
    return GoalChange(**values)


def test_wire_round_trip_preserves_every_field_and_digest() -> None:
    goal = _goal()

    decoded = accepted_goal_from_wire(goal.to_wire())

    assert decoded == goal
    assert decoded.digest == goal.digest
    assert decoded.to_wire() == goal.to_wire()


def test_round_trip_of_a_revision_keeps_parent_and_authority() -> None:
    revised = revise_accepted_goal(
        _goal(),
        _change(success_criteria=(_criterion(),), authority_ref="approval:42"),
    )

    decoded = accepted_goal_from_wire(revised.to_wire())

    assert decoded == revised
    assert decoded.parent == _goal().revision_ref
    assert decoded.change_authority_ref == "approval:42"


def test_digest_ignores_ordering_without_meaning_and_timezone_notation() -> None:
    first = _goal()
    second = _goal(
        success_criteria=(_SECOND, _criterion()),
        constraints=("Finish before month close", "No external writes"),
        scope_refs=("scope:invoices", "scope:ledger"),
        policy_refs=("policy:capability-1", "policy:autonomy-1"),
        accepted_at=_AT.astimezone(timezone(timedelta(hours=2))),
    )

    assert first == second
    assert first.digest == second.digest
    assert [c.criterion_id for c in second.success_criteria] == ["c-report", "c-style"]


@pytest.mark.parametrize(
    "override",
    [
        {"objective": "Reconcile November invoices"},
        {"tenant_id": "tenant-b"},
        {"success_criteria": (_criterion(verification_ref="oracle:invoices@2"),)},
        {"budget_ref": "budget:grant-2"},
        {"accepted_by_actor_id": "user-9"},
    ],
)
def test_digest_changes_with_content(override: dict[str, object]) -> None:
    assert _goal(**override).digest != _goal().digest


def test_goal_is_immutable() -> None:
    with pytest.raises(FrozenInstanceError):
        _goal().objective = "other"


@pytest.mark.parametrize(
    "second",
    [
        _criterion(),
        _criterion("c-copy", statement="report lists  every open INVOICE"),
    ],
)
def test_duplicate_criteria_are_rejected(second: GoalSuccessCriterion) -> None:
    with pytest.raises(DuplicateGoalCriterionError):
        _goal(success_criteria=(_criterion(), second))


@pytest.mark.parametrize(
    "second",
    [
        _criterion(statement="Report lists only overdue invoices"),
        _criterion("c-other", mandatory=False),
        _criterion("c-other", verification_ref="oracle:other@1"),
    ],
)
def test_conflicting_criteria_are_rejected(second: GoalSuccessCriterion) -> None:
    with pytest.raises(ConflictingGoalCriteriaError):
        _goal(success_criteria=(_criterion(), second))


@pytest.mark.parametrize("criteria", [(), (_SECOND,)])
def test_at_least_one_mandatory_criterion_is_required(
    criteria: tuple[GoalSuccessCriterion, ...],
) -> None:
    with pytest.raises(MissingMandatoryCriterionError):
        _goal(success_criteria=criteria)


@pytest.mark.parametrize(
    "override",
    [
        {"goal_id": "goal_1"},
        {"tenant_id": " tenant-a"},
        {"revision": 0},
        {"revision": True},
        {"revision": 2},
        {"change_authority_ref": "approval:1"},
        {"objective": ""},
        {"budget_ref": "two words"},
        {"constraints": ("same", "same")},
        {"scope_refs": "scope:ledger"},
        {"accepted_at": datetime(2026, 12, 26, 12, 0)},
    ],
)
def test_ill_formed_fields_are_rejected(override: dict[str, object]) -> None:
    with pytest.raises(InvalidGoalFieldError):
        _goal(**override)


def test_revision_is_next_links_parent_and_leaves_current_untouched() -> None:
    current = _goal()
    digest_before = current.digest

    revised = revise_accepted_goal(current, _change(objective="Reconcile Q4 invoices"))

    assert revised.revision == 2
    assert revised.parent == current.revision_ref
    assert revised.objective == "Reconcile Q4 invoices"
    assert revised.success_criteria == current.success_criteria
    assert revised.budget_ref == current.budget_ref
    assert revised.accepted_by_actor_id == "user-2"
    assert current.objective == "Reconcile December invoices"
    assert current.digest == digest_before


def test_stale_expected_revision_is_rejected() -> None:
    second = revise_accepted_goal(_goal(), _change(objective="Second"))

    with pytest.raises(StaleGoalRevisionError):
        revise_accepted_goal(second, _change(objective="Third"))


def test_tenant_mismatch_is_rejected() -> None:
    with pytest.raises(GoalTenantMismatchError):
        revise_accepted_goal(_goal(), _change(tenant_id="tenant-b", objective="x"))


def test_changed_goal_id_is_rejected() -> None:
    with pytest.raises(GoalIdentityMismatchError):
        revise_accepted_goal(
            _goal(),
            _change(goal_id=AcceptedGoalId("goal_" + "b" * 32), objective="x"),
        )


@pytest.mark.parametrize(
    "criteria",
    [
        (_criterion(),),
        (_criterion(mandatory=True, statement="Report exists"), _SECOND),
    ],
)
def test_criterion_change_without_authority_is_rejected(
    criteria: tuple[GoalSuccessCriterion, ...],
) -> None:
    with pytest.raises(GoalCriteriaAuthorityRequiredError):
        revise_accepted_goal(_goal(), _change(success_criteria=criteria))


def test_ill_formed_authority_reference_is_rejected() -> None:
    with pytest.raises(InvalidGoalFieldError):
        revise_accepted_goal(
            _goal(),
            _change(success_criteria=(_criterion(),), authority_ref="   "),
        )


@pytest.mark.parametrize(
    "content",
    [{}, {"success_criteria": (_SECOND, _criterion())}],
)
def test_revision_without_content_change_is_rejected(
    content: dict[str, object],
) -> None:
    with pytest.raises(UnchangedGoalRevisionError):
        revise_accepted_goal(_goal(), _change(**content))


def test_silent_mutation_of_wire_content_is_detected() -> None:
    wire = _goal().to_wire()
    wire["success_criteria"][0]["mandatory"] = False
    wire["success_criteria"][1]["mandatory"] = True

    with pytest.raises(GoalDigestMismatchError):
        accepted_goal_from_wire(wire)


def test_tampered_digest_is_rejected() -> None:
    wire = _goal().to_wire()
    wire["digest"] = "sha256:" + "0" * 64

    with pytest.raises(GoalDigestMismatchError):
        accepted_goal_from_wire(wire)


@pytest.mark.parametrize("version", [2, "1", True, None])
def test_unknown_schema_version_is_rejected(version: object) -> None:
    wire = _goal().to_wire()
    wire["schema_version"] = version
    wire["field_of_a_later_schema"] = 1

    with pytest.raises(UnknownGoalSchemaVersionError):
        accepted_goal_from_wire(wire)


@pytest.mark.parametrize("path", [(), ("success_criteria", 0)])
def test_unknown_wire_field_is_rejected(path: tuple[object, ...]) -> None:
    wire = _goal().to_wire()
    target = wire
    for key in path:
        target = target[key]
    target["status"] = "completed"

    with pytest.raises(UnknownGoalFieldError):
        accepted_goal_from_wire(wire)


@pytest.mark.parametrize("name", ["schema_version", "digest", "budget_ref", "parent"])
def test_missing_wire_field_is_rejected(name: str) -> None:
    wire = _goal().to_wire()
    del wire[name]

    with pytest.raises(MissingGoalFieldError):
        accepted_goal_from_wire(wire)


def test_replace_cannot_produce_a_goal_without_a_mandatory_criterion() -> None:
    with pytest.raises(MissingMandatoryCriterionError):
        replace(_goal(), success_criteria=(_SECOND,))
