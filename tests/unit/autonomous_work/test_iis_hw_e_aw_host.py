# © Artur Czarnecki. All rights reserved.

"""HW-E — unresolved reservations and the accepted goal reference of a worker goal."""

from __future__ import annotations

import pytest
from intergrax.autonomous_work.serialization import worker_goal_from_json, worker_goal_to_json, worker_goal_to_payload
from intergrax.contracts.accepted_goal import AcceptedGoalId, GoalRevisionRef
from intergrax.contracts.autonomous_work import (
    WorkerExecutionDispatchDisposition,
    WorkerExecutionDispatchRejectionReason,
)
from tests.unit.autonomous_work import repository_contracts as contract_suite
from tests.unit.autonomous_work.test_iis_w8_06_goal_integration import _Host, _woken

pytestmark = pytest.mark.unit


class _DyingLauncher:
    def __init__(self) -> None:
        self.calls = 0

    async def launch(self, request):
        self.calls += 1
        raise RuntimeError("process lost before the execution id was bound")


@pytest.mark.asyncio
async def test_unbound_reservation_is_not_accepted_again() -> None:
    host = _Host()
    launcher = _DyingLauncher()
    host.inputs["root_execution_launcher"] = launcher
    goals = host.compose()
    wake_up, decision = _woken(host, goals)
    request = host.goal_request(decision)
    with pytest.raises(RuntimeError):
        await goals.dispatch_goal_work(wake_up=wake_up, decision=decision, request=request)

    replay = await host.compose().dispatch_goal_work(wake_up=wake_up, decision=decision, request=request)

    assert replay.disposition is WorkerExecutionDispatchDisposition.REJECTED
    assert replay.rejection_reason is WorkerExecutionDispatchRejectionReason.RESERVATION_UNRESOLVED
    assert launcher.calls == 1


def test_worker_goal_without_reference_keeps_its_stored_form() -> None:
    goal = contract_suite.worker_goal()

    assert "accepted_goal_ref" not in worker_goal_to_payload(goal)
    assert worker_goal_from_json(worker_goal_to_json(goal)) == goal


def test_worker_goal_reference_round_trips() -> None:
    reference = GoalRevisionRef(goal_id=AcceptedGoalId("goal_" + "a" * 32), revision=2, digest="sha256:" + "b" * 64)
    goal = contract_suite.worker_goal(accepted_goal_ref=reference)

    assert worker_goal_from_json(worker_goal_to_json(goal)).accepted_goal_ref == reference
