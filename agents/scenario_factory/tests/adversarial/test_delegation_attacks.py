# © Artur Czarnecki. All rights reserved.

"""Attacks across the autonomy grant and the delegated engineering submit (SFS-W2-10).

The grant service, mission store, ledger and adapter are the product ones. Doubles stand only
for the owners outside the product: SEF-X (client and grant capability) and, in the delegated
fixtures, the approval owner.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from agents.scenario_factory import contracts as c
from agents.scenario_factory.autonomy import AutonomyRefused, GrantPermit, UseRequest
from agents.scenario_factory.engineering.agentic import (
    AgenticEngineeringSettings,
    SubmissionConflict,
    SubmissionInFlight,
)
from agents.scenario_factory.engineering.delegated import (
    DelegatedEngineeringAdapter,
    DelegatedSubmitSettings,
    GrantRefused,
)
from agents.scenario_factory.tests.adversarial.synthetic import resealed
from agents.scenario_factory.tests.autonomy import support as autonomy
from agents.scenario_factory.tests.blueprint.support import evidence, principal
from agents.scenario_factory.tests.engineering.agentic import support as s
from agents.scenario_factory.tests.engineering.delegated import support as d

pytestmark = pytest.mark.integration


def _other_use(number: int, **changes: Any) -> UseRequest:
    """A sandbox run under the same grant, outside the delegated submit."""
    fields: dict[str, Any] = {
        "scenario_id": d.blueprint().scenario_id,
        "mission_id": d.MISSION,
        "use_id": f"sandbox-{number}",
        "iteration_id": f"sandbox-iteration-{number}",
        "candidate_id": f"other-candidate-{number}",
        "effect_class": "SANDBOX_RUN",
        "asset_refs": [d.ASSET],
        "goal_digest": d.GOAL,
        "blueprint_digest": d.blueprint().canonical_digest,
        "currency": "PLN",
        "estimated_cost": 10,
    }
    fields.update(changes)
    return UseRequest.model_validate(fields)


def _shared_world(tmp_path: Path) -> d.World:
    return d.World(tmp_path, envelope={"allowed_effect_classes": ["SANDBOX_RUN", "SEF_JOB_SANDBOX"]})


def test_a_forged_approval_cannot_back_a_grant(tmp_path: Path) -> None:
    """The attacker rewrites the approver to themself and records the grant under it."""
    world = autonomy.World("in_memory", tmp_path)
    try:
        attacker = world.approval.approver.model_copy(update={"principal_id": "user-attacker"})
        forged = resealed(world.approval, approver=attacker)
        with pytest.raises(AutonomyRefused) as refused:
            world.service.record(
                autonomy.SCOPE,
                world.request(approval=forged),
                approver=evidence("user-attacker"),
                principal=principal("user-attacker"),
                contributors=(autonomy.AUTHOR,),
            )
        assert refused.value.reason == "approval"
        with pytest.raises(AutonomyRefused):
            world.service.read(autonomy.SCOPE, autonomy.SCENARIO, autonomy.MISSION)
    finally:
        world.close()


def test_one_use_id_raced_through_two_service_instances_is_admitted_once(tmp_path: Path) -> None:
    world = autonomy.World("sqlite", tmp_path)
    try:
        world.service.record(
            autonomy.SCOPE,
            world.request(),
            approver=evidence(),
            principal=principal(),
            contributors=(autonomy.AUTHOR,),
        )
        services = (world.service, world.new_service())

        def attempt(number: int) -> GrantPermit | None:
            try:
                return services[number % 2].authorize(autonomy.SCOPE, world.use(), actor=autonomy.AGENT)
            except AutonomyRefused:
                return None

        with ThreadPoolExecutor(max_workers=8) as pool:
            permits = [permit for permit in pool.map(attempt, range(8)) if permit is not None]
        assert len(permits) == 1
        assert len(world.service.read(autonomy.SCOPE, autonomy.SCENARIO, autonomy.MISSION).uses) == 1
    finally:
        world.close()


def test_a_grant_is_not_borrowed_by_another_mission_with_the_same_goal(tmp_path: Path) -> None:
    world = d.World(tmp_path)
    first = world.missions.mission(d.scope(), d.blueprint().scenario_id, d.MISSION)
    assert first is not None
    world.missions.append_mission(
        d.scope(),
        resealed(first, mission_id="mission-2"),
        work_item_id=d.blueprint().work_item_id,
        expected_version=0,
    )
    with pytest.raises(GrantRefused):
        world.draft(mission_id="mission-2")
    with pytest.raises(GrantRefused):
        world.submit(world.draft(), mission_id="mission-2")
    assert not world.client.submits and not world.uses()


@pytest.mark.parametrize(
    ("spent", "reason"),
    [
        ((_other_use(1, estimated_cost=95),), "cost"),
        ((_other_use(1), _other_use(2)), "parallel_candidates"),
    ],
    ids=["shared_budget", "parallel_candidates"],
)
def test_other_effects_under_the_grant_bound_the_delegated_submit(
    tmp_path: Path, spent: tuple[UseRequest, ...], reason: str
) -> None:
    world = _shared_world(tmp_path)
    draft = world.draft()
    for use in spent:
        world.grants.authorize(d.scope(), use, actor=d.AGENT)
    with pytest.raises(GrantRefused, match=reason):
        world.submit(draft)
    assert not world.client.submits
    assert len(world.uses()) == len(spent)


@pytest.mark.parametrize("accepted", [True, False], ids=["answer_lost", "request_lost"])
def test_an_unknown_send_outcome_stops_the_grant_and_is_not_sent_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, accepted: bool
) -> None:
    world = _shared_world(tmp_path)
    draft = world.draft()
    send = world.client.submit_intent
    attempts: list[str] = []

    def lost(*, tenant_id: str, intent: c.SefIntentDraft) -> c.SefJobRef:
        attempts.append(intent.intent_id)
        if accepted:
            send(tenant_id=tenant_id, intent=intent)
        raise ConnectionError("no answer from SEF-X")

    monkeypatch.setattr(world.client, "submit_intent", lost)
    with pytest.raises(ConnectionError):
        world.submit(draft)
    assert world.uses() == ["UNMEASURED"]
    with pytest.raises(AutonomyRefused) as refused:
        world.grants.authorize(d.scope(), _other_use(1), actor=d.AGENT)
    assert refused.value.reason == "consumption_unmeasured"
    try:
        assert world.submit(draft).intent_id == draft.intent_id
    except SubmissionInFlight:
        pass  # the claim of the lost send still holds; recovery is not a second send
    assert attempts == [draft.intent_id]
    assert world.uses() == ["UNMEASURED"]


def test_a_stale_adapter_clock_does_not_outlive_the_grant(tmp_path: Path) -> None:
    """The adapter believes the grant is fresh; the grant owner's clock decides."""
    world = d.World(tmp_path)
    stale = DelegatedEngineeringAdapter(
        approvals=d.Approvals(),
        ledger=world.ledger,
        missions=world.missions,
        actor=d.AGENT,
        grants=world.grants,
        sef_grant_validation=world.capability,
        delegation=DelegatedSubmitSettings(enabled=True),
        settings=AgenticEngineeringSettings(enabled=True),
        client=world.client,
        gates=s.Gates(),
        clock=lambda: d.START,
    )
    draft = world.draft()
    world.clock.now = d.START + timedelta(hours=5)
    world.adapter = stale
    with pytest.raises(GrantRefused, match="expired"):
        world.submit(draft)
    assert not world.client.submits and not world.uses()


def test_a_human_submitted_blueprint_is_not_submitted_again_by_delegation(tmp_path: Path) -> None:
    """One approved blueprint, one engineering job, whichever path came first."""
    world = d.World(tmp_path)
    human = world.adapter.prepare_draft(
        tenant_id=s.TENANT,
        approval_ref="approval-1",
        blueprint=d.blueprint(),
        specification=d.specification(),
        test_plan=d.test_plan(),
    )
    world.adapter.submit(
        tenant_id=s.TENANT,
        request=d.request(human),
        blueprint=d.blueprint(),
        specification=d.specification(),
        test_plan=d.test_plan(),
        evidence=s.evidence(),
    )
    with pytest.raises(SubmissionConflict, match="other submit path"):
        world.submit(world.draft())
    assert len(world.client.submits) == 1
