# © Artur Czarnecki. All rights reserved.

"""REF-1 rounds under the grant: activation, STOP rules, champion and isolation."""

from __future__ import annotations

from collections.abc import Callable
from datetime import timedelta

import pytest

from agents.scenario_factory.mission import MissionRefused, StopCode, decode_status
from agents.scenario_factory.persistence import MissionRecord, SfxNotFound
from agents.scenario_factory.safety import SafetyGate
from agents.scenario_factory.tests.mission.support import (
    JOB_COST,
    OTHER_TENANT,
    RUN_COST,
    SCOPE,
    START,
    WORK_ITEM,
    World,
)

Make = Callable[..., World]


def _refused(world: World, *, accepted: bool = True) -> str:
    version = world.mission()
    with pytest.raises(MissionRefused) as refusal:
        world.new_driver(accepted=accepted).step(SCOPE, world.order)
    assert world.mission() == version
    assert not world.engineering.submitted and not world.runner.runs
    return refusal.value.reason


def test_off_without_the_signed_decisions(world: World) -> None:
    assert _refused(world, accepted=False) == "delegation_not_accepted"


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        ({"execution_mode": "ASSISTED"}, "mode"),
        ({"grant": False}, "no_grant"),
    ],
)
def test_start_is_refused(make: Make, options: dict[str, object], reason: str) -> None:
    assert _refused(make(**options)) == reason


def test_one_round_reaches_acceptance(world: World) -> None:
    result = world.drive()
    assert result.state == "ACCEPTANCE_MET"
    assert result.decision is not None and result.decision.code is StopCode.OK
    assert world.mission().lifecycle_phase == "CHAMPION_FROZEN"
    assert world.mission().champion_candidate_id == world.engineering.submitted[0]
    assert world.uses() == [
        ("CW_WRITE", "SETTLED", 0),
        ("SEF_JOB_SANDBOX", "SETTLED", JOB_COST),
        ("SANDBOX_RUN", "SETTLED", RUN_COST),
    ]
    assert world.step().action == "IDLE"
    assert len(world.engineering.submitted) == len(world.runner.runs) == 1


def test_stagnation_keeps_the_champion(make: Make) -> None:
    world = make(stop_on_stagnation_rounds=1)
    world.runner.failing = {world.first_test()}
    result = world.drive()
    assert result.decision is not None and result.decision.code is StopCode.STAGNATE
    assert result.state == "BOUND_REACHED"
    assert world.mission().champion_candidate_id in (None, world.engineering.submitted[0])
    assert len(world.engineering.submitted) <= 2


def test_iteration_limit(make: Make) -> None:
    world = make(max_iterations=1)
    world.runner.failing = {world.first_test()}
    result = world.drive()
    assert result.decision is not None and result.decision.reason == "max_iterations"
    assert len(world.engineering.submitted) == len(world.runner.runs) == 1


def test_cost_exactly_at_the_budget_is_admitted(make: Make) -> None:
    world = make(cost_budget={"currency": "PLN", "max_amount": JOB_COST + RUN_COST})
    assert world.drive().state == "ACCEPTANCE_MET"


def test_cost_beyond_the_budget_stops_before_the_effect(make: Make) -> None:
    world = make(cost_budget={"currency": "PLN", "max_amount": JOB_COST + RUN_COST - 1})
    result = world.drive()
    assert result.decision is not None and result.decision.reason == "cost_budget"
    assert world.runner.runs == []


def test_unknown_cost_bound_is_refused(world: World) -> None:
    world.engineering.bound = None
    assert world.drive().state == "BOUND_REACHED"
    assert world.engineering.submitted == []


def test_unmeasured_cost_stops(world: World) -> None:
    world.engineering.cost = None
    result = world.drive()
    assert result.decision is not None and result.decision.reason == "consumption_unmeasured"
    assert world.runner.runs == []


def test_deadline(world: World) -> None:
    world.clock.now = START + timedelta(hours=8)
    result = world.drive()
    assert result.state in ("BOUND_REACHED", "PAUSED")
    assert world.engineering.submitted == []


def test_expired_grant_pauses(world: World) -> None:
    world.clock.now = START + timedelta(hours=4)
    result = world.drive()
    assert result.decision is not None and result.decision.code is StopCode.REVOKE
    assert result.state == "PAUSED"


def test_scope_beyond_the_grant(make: Make) -> None:
    world = make(allowed_effect_classes=["SANDBOX_RUN", "SEF_JOB_SANDBOX"])
    result = world.drive()
    assert result.decision is not None and result.decision.code is StopCode.SCOPE
    assert world.engineering.submitted == []


def test_rejected_safety_gates_escalate_without_a_run(world: World) -> None:
    world.gates.failed = (SafetyGate.EGRESS_DENY,)
    result = world.drive()
    assert result.state == "ESCALATED"
    assert world.runner.runs == []
    assert world.mission().champion_candidate_id is None


def test_policy_blocked_run_escalates(world: World) -> None:
    world.runner.blocked_reason = "POLICY"
    assert world.drive().state == "ESCALATED"


def test_a_job_without_a_reservation_is_a_bypass(world: World) -> None:
    world.engineering.reserve = False
    result = world.drive()
    assert result.state == "ESCALATED"
    assert world.runner.runs == []


def test_pending_job_is_submitted_once(world: World) -> None:
    world.engineering.state = "PENDING"
    assert [item.action for item in world.steps(3)] == ["PLANNED", "WAITING", "WAITING"]
    assert len(world.engineering.submitted) == 1
    world.engineering.state = "SUCCEEDED"
    assert world.drive().state == "ACCEPTANCE_MET"
    assert len(world.engineering.submitted) == 1


def test_failed_build_is_archived(make: Make) -> None:
    world = make()
    world.engineering.state = "FAILED"
    result = world.drive()
    assert result.state == "BOUND_REACHED"
    assert world.runner.runs == []
    assert world.mission().champion_candidate_id is None


def test_unreadable_state_stops(world: World) -> None:
    fields = world.mission().model_dump(exclude={"canonical_digest"})
    fields["state_projection"] = "garbage"
    world.missions.append_mission(SCOPE, MissionRecord.sealed(**fields), work_item_id=WORK_ITEM, expected_version=1)
    result = world.step()
    assert result.state == "ESCALATED"
    assert decode_status(world.mission().state_projection) is not None
    assert world.engineering.submitted == []


def test_other_tenant_sees_no_mission(world: World) -> None:
    with pytest.raises((SfxNotFound, MissionRefused)):
        world.driver.step(OTHER_TENANT, world.order)
    assert world.mission().state_projection is None
    assert world.engineering.submitted == []
