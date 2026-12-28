# © Artur Czarnecki. All rights reserved.

"""One mission step as a queued job, and the typed interventions it leaves."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.queueing.providers.document_store.document_store_task_queue import DocumentStoreTaskQueue

from agents.scenario_factory.contracts import PrincipalRef
from agents.scenario_factory.mission.errors import MissionRefused
from agents.scenario_factory.mission.ports import MissionOrder
from agents.scenario_factory.mission.step_job import MissionStepService
from agents.scenario_factory.persistence import SfxScope
from agents.scenario_factory.tests.blueprint.support import APPROVER, evidence, principal
from agents.scenario_factory.tests.mission.support import (
    ADDRESS,
    MISSION,
    SCENARIO,
    SCOPE,
    World,
)

WORKER = PrincipalRef(principal_id="worker-1", actor_kind="SYSTEM")


class Orders:
    def __init__(self, world: World) -> None:
        self._world = world

    def order(self, scope: SfxScope, scenario_id: str, mission_id: str) -> MissionOrder | None:
        return self._world.order


def steps(world: World) -> MissionStepService:
    return MissionStepService(
        records=world.records,
        grants=world.grants,
        queue=DocumentStoreTaskQueue(InMemoryDocumentStore()),
        drivers=lambda _scope, _order: world.new_driver(),
        orders=Orders(world),
    )


def step(service: MissionStepService, scope: SfxScope = SCOPE) -> Any:
    return service.step(scope, SCENARIO, MISSION, worker=WORKER)


@pytest.mark.parametrize("mode", ["BOUNDED_AUTONOMOUS", "ASSISTED"])
def test_every_step_is_refused_while_autonomy_is_not_activated(make: Callable[..., World], mode: str) -> None:
    world = make(enabled=False, execution_mode=mode)
    service = steps(world)

    with pytest.raises(MissionRefused) as refused:
        step(service)

    assert refused.value.reason == "not_activated"
    assert world.engineering.submitted == []
    assert world.uses() == []


def test_a_step_without_composed_order_is_refused(make: Callable[..., World]) -> None:
    world = make()
    service = MissionStepService(
        records=world.records, grants=world.grants, queue=DocumentStoreTaskQueue(InMemoryDocumentStore())
    )

    with pytest.raises(MissionRefused) as refused:
        step(service)

    assert refused.value.reason == "order_unavailable"


def test_a_stop_reached_by_queued_steps_is_readable_in_the_mission_status(make: Callable[..., World]) -> None:
    world = make(max_iterations=1)
    service = steps(world)

    for _ in range(40):
        result = step(service)
        if result.action in ("STOPPED", "IDLE"):
            break

    status = world.control.status(SCOPE, ADDRESS)
    assert (status.state, status.code) == ("ACCEPTANCE_MET", "STOP-OK")
    # A mission that met its criteria asked nobody for anything.
    assert world.control.interventions(SCOPE, ADDRESS) == ()


def test_pause_resume_and_stop_are_two_interventions(make: Callable[..., World]) -> None:
    world = make()
    human = {"approver": evidence(APPROVER), "principal": principal()}
    world.control.pause(SCOPE, ADDRESS, reason="look", by=WORKER)
    paused = world.control.interventions(SCOPE, ADDRESS)
    world.control.resume(SCOPE, ADDRESS, reason="go", **human)
    world.control.stop(SCOPE, ADDRESS, reason="enough", **human)

    assert [item.state for item in paused] == ["PAUSED"]
    assert paused[0].resolved_at is None and paused[0].resolved_by is None
    assert paused[0].requested_by == WORKER.principal_id
    entries = world.control.interventions(SCOPE, ADDRESS)
    assert [(item.state, item.reason_code) for item in entries] == [("PAUSED", "PAUSED"), ("STOPPED", "STOPPED")]
    assert entries[0].resolved_at is not None and entries[0].resolved_by == APPROVER
    assert entries[1].resolved_at is None


def test_another_tenant_sees_no_mission(make: Callable[..., World]) -> None:
    world = make()
    other = SfxScope(tenant_id="tenant-other", workspace_id=SCOPE.workspace_id)

    with pytest.raises(MissionRefused) as refused:
        step(steps(world), other)

    assert refused.value.reason == "unknown"
    assert world.control.interventions(other, ADDRESS) == ()
