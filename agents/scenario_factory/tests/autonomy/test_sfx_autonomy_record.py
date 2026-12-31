# © Artur Czarnecki. All rights reserved.

"""Recording: human only, no self-approval, never widened or renewed, tenant isolation."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from intergrax.contracts.agent_run_enums import PrincipalType
from intergrax.contracts.collaborative_work import PrincipalKind
from intergrax.contracts.human_approver import HumanApproverAuthMode

from agents.scenario_factory import contracts as c
from agents.scenario_factory.autonomy import AutonomyRefused
from agents.scenario_factory.persistence import SfxScope
from agents.scenario_factory.tests.autonomy.support import (
    AGENT,
    AUTHOR,
    MISSION,
    OTHER_TENANT,
    OTHER_WORKSPACE,
    SCENARIO,
    SCOPE,
    START,
    World,
)
from agents.scenario_factory.tests.blueprint.support import APPROVER, evidence, principal


def test_recorded_grant_is_sealed_and_bound_to_the_approval(world: World) -> None:
    record = world.grant()

    assert record.envelope.approval_ref == world.approval.binding_id
    assert record.approval_digest == world.approval.canonical_digest
    assert record.envelope.verify_digest() and record.verify_digest()
    assert world.service.read(SCOPE, SCENARIO, MISSION) == record


@pytest.mark.parametrize(
    ("approver", "actor"),
    [
        (evidence(auth_mode=HumanApproverAuthMode.LOCAL_DEVELOPMENT), principal()),
        (evidence(principal_type=PrincipalType.SERVICE), principal()),
        (evidence(), principal(kind=PrincipalKind.SERVICE)),
        (evidence(), principal(kind=PrincipalKind.AGENT)),
        (evidence("someone-else"), principal()),
    ],
)
def test_non_human_grant_is_refused(world: World, approver: Any, actor: Any) -> None:
    with pytest.raises(AutonomyRefused) as refusal:
        world.service.record(SCOPE, world.request(), approver=approver, principal=actor, contributors=(AUTHOR,))

    assert refusal.value.reason == "not_human"


@pytest.mark.parametrize("role", ["proposer", "contributor"])
def test_self_approval_is_refused(world: World, role: str) -> None:
    approver = c.PrincipalRef(principal_id=world.approval.approver.principal_id, actor_kind="HUMAN")
    request = world.request(proposed_by=approver if role == "proposer" else AGENT)
    contributors = (approver,) if role == "contributor" else (AUTHOR,)

    with pytest.raises(AutonomyRefused) as refusal:
        world.service.record(SCOPE, request, approver=evidence(), principal=principal(), contributors=contributors)

    assert refusal.value.reason == "self_approval"


def test_the_opener_of_the_mission_cannot_grant_its_autonomy(tmp_path: Path) -> None:
    """The declared proposer names an agent; the stored mission history decides."""
    world = World("in_memory", tmp_path, opened_by=APPROVER)
    try:
        with pytest.raises(AutonomyRefused) as refusal:
            world.grant()
    finally:
        world.close()

    assert refusal.value.reason == "self_approval"


def test_another_human_cannot_use_the_approval(world: World) -> None:
    with pytest.raises(AutonomyRefused) as refusal:
        world.service.record(
            SCOPE,
            world.request(),
            approver=evidence("user-other"),
            principal=principal("user-other"),
            contributors=(AUTHOR,),
        )

    assert refusal.value.reason == "approver"


@pytest.mark.parametrize(
    "changes",
    [{"approval_ref": "binding-unknown"}, {"blueprint_digest_pin": "sha256:" + "c" * 64}],
)
def test_envelope_not_covered_by_the_approval_is_refused(world: World, changes: dict[str, Any]) -> None:
    with pytest.raises(AutonomyRefused) as refusal:
        world.grant(world.envelope(**changes))

    assert refusal.value.reason == "approval"


def test_exact_replay_returns_the_same_grant(world: World) -> None:
    assert world.grant() == world.grant()


@pytest.mark.parametrize(
    ("envelope", "request_changes"),
    [
        ({"max_iterations": 99}, {}),
        ({"cost_budget": {"currency": "PLN", "max_amount": 10_000}}, {}),
        ({"max_iterations": 1}, {}),
        ({}, {"expires_at": START + timedelta(hours=7)}),
    ],
)
def test_widening_or_renewal_is_refused(
    world: World, envelope: dict[str, Any], request_changes: dict[str, Any]
) -> None:
    first = world.grant()

    with pytest.raises(AutonomyRefused) as refusal:
        world.grant(world.envelope(**envelope), **request_changes)

    assert refusal.value.reason == "grant_exists"
    assert world.service.read(SCOPE, SCENARIO, MISSION) == first


def test_revoked_grant_is_not_replaced(world: World) -> None:
    world.grant()
    world.revoke()

    with pytest.raises(AutonomyRefused):
        world.grant(world.envelope(max_iterations=4))
    assert world.grant().state == "REVOKED"


@pytest.mark.parametrize("foreign", [OTHER_TENANT, OTHER_WORKSPACE])
def test_other_scope_sees_no_grant(world: World, foreign: SfxScope) -> None:
    world.grant()

    with pytest.raises(AutonomyRefused) as refusal:
        world.service.read(foreign, SCENARIO, MISSION)
    assert refusal.value.reason == "no_grant"
    with pytest.raises(AutonomyRefused):
        world.service.authorize(foreign, world.use(), actor=AGENT)
    with pytest.raises(AutonomyRefused):
        world.service.record(
            foreign, world.request(), approver=evidence(), principal=principal(), contributors=(AUTHOR,)
        )
    assert world.service.read(SCOPE, SCENARIO, MISSION).uses == ()
