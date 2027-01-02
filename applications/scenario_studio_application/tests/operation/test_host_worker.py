# © Artur Czarnecki. All rights reserved.

"""SFP-S13-05: the host runs the schedule; a due diagnosis runs once, reaches the portfolio once."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from agents.scenario_factory import contracts as c
from agents.scenario_factory.deployment import ComposedScenario, StartJob
from agents.scenario_factory.persistence.scope import OPPORTUNITY_SIGHTING_KIND
from agents.scenario_factory.tests.deployment.support import DEPLOYMENT, PERSON, World
from agents.scenario_factory.tests.persistence.support import (
    SCENARIO,
    SCOPE,
    WORK_ITEM,
    Backend,
    Platform,
    open_scenario,
)
from agents.scenario_factory.tests.ref1_fixtures import payloads
from agents.scenario_factory.tests.scheduling.support import CoveringApprovals, schedule
from fastapi.testclient import TestClient
from intergrax.queueing.contracts.task_queue import TaskRequest, TaskStatus

from scenario_studio_application.host import factory
from scenario_studio_application.host.deployment_runtime import PlatformScenarioRuntimeBuilder, ScenarioWork
from scenario_studio_application.host.factory import create_scenario_studio_application
from scenario_studio_application.host.settings import ScenarioStudioApplicationSettings
from scenario_studio_application.operation.host_worker import compose_host_worker
from scenario_studio_application.operation.worker import (
    CycleReport,
    ScenarioHosting,
    ScheduleWorker,
    SupervisedLoop,
    WorkerState,
    build_schedule_worker,
)
from scenario_studio_application.tests.host.test_deployment_runtime import Loader, _host_of_the_test
from scenario_studio_application.tests.support import FakeIdentityProvider

pytestmark = pytest.mark.unit

__all__ = ["_host_of_the_test"]


class Measured:
    def measurement_sha(self) -> str:
        return "a" * 40


@pytest.fixture
def backend(tmp_path: Path) -> Iterator[Backend]:
    platform = Platform("sqlite", tmp_path)
    opened = platform.open()
    open_scenario(opened.records)
    yield opened
    platform.close()


@pytest.fixture
def world(tmp_path: Path, backend: Backend) -> World:
    built = World(tmp_path, backend, builder=PlatformScenarioRuntimeBuilder(Loader()))
    built.service.deploy(SCOPE, built.order(), deployed_by=PERSON)
    schedule(built)
    return built


def stored_plan(world: World) -> c.ScenarioTestPlan:
    plan = c.ScenarioTestPlan.sealed(
        **{
            **payloads()[c.ScenarioTestPlan],
            "tenant_id": SCOPE.tenant_id,
            "workspace_id": SCOPE.workspace_id,
            "work_item_id": WORK_ITEM,
            "scenario_id": SCENARIO,
            "artifact_id": f"sfx:{SCENARIO}:test-plan",
            "scenario_type": "diagnostic",
        }
    )
    world.backend.records.append(SCOPE, plan)
    return plan


def host(world: World, plan: c.ScenarioTestPlan) -> ScheduleWorker:
    """One host process over the durable stores of the world."""

    def work(composed: ComposedScenario, job: StartJob) -> ScenarioWork:
        return ScenarioWork("hello", "echo.basic", test_plan_ref=plan.artifact_ref())

    return build_schedule_worker(
        ScenarioHosting(world.decisions, world.packages, world.builder, work),
        tenant_id=SCOPE.tenant_id,
        workspaces=(SCOPE.workspace_id,),
        records=world.backend.records,
        approvals=CoveringApprovals(),  # type: ignore[arg-type]
        content=world.backend.content,  # type: ignore[arg-type]
        documents=world.documents,
        measurement=Measured(),
        data_dir=world.tmp_path,
        clock=world.clock,
    )


def sightings(world: World) -> list[str]:
    ids = world.backend.records.workspace_artifact_ids(SCOPE)
    return [item for item in ids if item.split(":")[2] == OPPORTUNITY_SIGHTING_KIND]


def test_a_due_schedule_runs_reaches_the_portfolio_once_and_survives_a_restart(world: World) -> None:
    plan = stored_plan(world)

    first = host(world, plan).cycle()

    assert (first.started, first.handled, first.refused) == (1, 1, ())
    (sighting,) = sightings(world)

    world.restart()
    again = host(world, plan).cycle()

    assert (again.started, again.handled, again.refused) == (0, 0, ())
    assert sightings(world) == [sighting]


def test_a_start_queued_before_the_host_died_runs_after_the_restart(world: World) -> None:
    plan = stored_plan(world)
    worker = host(world, plan)
    assert worker.starter.tick(SCOPE, SCENARIO, DEPLOYMENT).started

    world.restart()
    report = host(world, plan).cycle()

    assert (report.started, report.handled) == (0, 1)
    assert len(sightings(world)) == 1


def test_two_hosts_start_one_occurrence_once(world: World) -> None:
    plan = stored_plan(world)
    one, other = host(world, plan), host(world, plan)

    reports = [one.cycle(), other.cycle()]
    world.clock.move(hours=1)
    reports += [other.cycle(), one.cycle()]

    assert [item.started for item in reports] == [1, 0, 1, 0]
    assert len(sightings(world)) == 2


def test_the_start_worker_leaves_the_mission_jobs_of_the_shared_queue(world: World) -> None:
    plan = stored_plan(world)
    mission = world.queue.enqueue(
        TaskRequest(tenant_id=SCOPE.tenant_id, run_id="mission-run", task_name="sfx.mission.step", payload=b"{}")
    )

    host(world, plan).cycle()

    assert world.queue.get_status(mission) is TaskStatus.PENDING


def test_a_stopping_worker_claims_no_job(world: World) -> None:
    plan = stored_plan(world)

    report = host(world, plan).cycle(lambda: True)

    assert (report.started, report.handled) == (0, 0)


def test_a_failed_cycle_is_shown_and_the_loop_goes_on() -> None:
    state = WorkerState()
    seen: list[str | None] = []
    second = threading.Event()

    class Failing:
        def cycle(self, stopping: Callable[[], bool]) -> CycleReport:
            seen.append(state.fault)
            if len(seen) == 1:
                raise OSError("the store is gone")
            second.set()
            return CycleReport()

    loop = SupervisedLoop(Failing(), interval_seconds=0.01, state=state)  # type: ignore[arg-type]
    loop.start()

    assert second.wait(timeout=60) and loop.alive
    assert seen[1] == "OSError"
    assert loop.stop() and not state.running
    assert state.fault is None and state.last_cycle_at is not None


def _serving() -> ScenarioStudioApplicationSettings:
    return ScenarioStudioApplicationSettings(include_mcp=False, host_tenant_id="tenant-a")


def test_the_delivered_host_states_why_it_runs_no_worker() -> None:
    app = create_scenario_studio_application(settings=_serving(), identity_provider=FakeIdentityProvider())

    state = app.state.scenario_studio_worker

    assert not state.running
    assert "OD-P-05" in state.missing[0]
    assert any("SCENARIO_STUDIO_SCHEDULE_WORKSPACES" in item for item in state.missing)


def test_a_complete_composition_has_a_worker(world: World) -> None:
    settings = replace(
        ScenarioStudioApplicationSettings(include_mcp=False),
        data_dir=str(world.tmp_path),
        measurement_repo_root=str(world.tmp_path),
        schedule_workspaces=frozenset({SCOPE.workspace_id}),
    )
    resources = SimpleNamespace(
        sandbox=None,
        collaborative_work=SimpleNamespace(content=world.backend.content),
        jobs=SimpleNamespace(documents=world.documents),
    )
    ports = SimpleNamespace(records=world.backend.records, approvals=CoveringApprovals())
    hosting = ScenarioHosting(world.decisions, world.packages, world.builder, lambda composed, job: None)  # type: ignore[arg-type,return-value]

    state, loop = compose_host_worker(settings, resources, ports, hosting, tenant_id=SCOPE.tenant_id)  # type: ignore[arg-type]

    assert loop is not None and state.missing == ()


def test_the_host_runs_the_loop_while_it_serves_and_stops_it(monkeypatch: pytest.MonkeyPatch) -> None:
    class Idle:
        def cycle(self, stopping: Callable[[], bool]) -> CycleReport:
            return CycleReport()

    loop = SupervisedLoop(Idle(), interval_seconds=0.01, state=WorkerState())  # type: ignore[arg-type]
    monkeypatch.setattr(factory, "compose_host_worker", lambda *_args, **_kwargs: (WorkerState(), loop))
    app = create_scenario_studio_application(settings=_serving(), identity_provider=FakeIdentityProvider())

    with TestClient(app):
        assert loop.alive

    assert not loop.alive
