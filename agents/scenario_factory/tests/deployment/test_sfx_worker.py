# © Artur Czarnecki. All rights reserved.

"""SFP-S11-02: one start job gives one run of the admitted version on the platform worker."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from intergrax.queueing.contracts.task_queue import TaskHandle, TaskRequest, TaskStatus

from agents.scenario_factory.deployment import RollbackTarget, RunRef, RunState
from agents.scenario_factory.deployment.starter import START_TASK_NAME
from agents.scenario_factory.tests.deployment.stop_support import TARGET, Runner, worker
from agents.scenario_factory.tests.deployment.support import DEPLOYMENT, PERSON, World
from agents.scenario_factory.tests.persistence.support import SCENARIO, SCOPE, Platform, open_scenario

pytestmark = pytest.mark.unit


@pytest.fixture
def world(tmp_path: Path) -> Iterator[World]:
    platform = Platform("memory", tmp_path)
    backend = platform.open()
    open_scenario(backend.records)
    world = World(tmp_path, backend)
    world.service.deploy(SCOPE, world.order(), deployed_by=PERSON)
    yield world
    platform.close()


def started(world: World, request_id: str = "request-1") -> TaskHandle:
    outcome = world.starter.person(*TARGET, request_id=request_id, requested_by=PERSON)
    assert outcome.task_id is not None
    return TaskHandle(task_id=outcome.task_id, provider="document_store", tenant_id=SCOPE.tenant_id)


def run_of(request_id: str = "request-1") -> RunRef:
    return RunRef(SCOPE, SCENARIO, DEPLOYMENT, f"PERSON:{request_id}")


def row_code(world: World) -> object:
    row = world.board.journal.run_row(run_of())
    assert row is not None
    return row["code"]


def test_one_job_gives_one_run_of_the_admitted_version(world: World) -> None:
    runner = Runner()
    job = started(world)
    started(world)  # the same start delivered again
    consumer = worker(world, runner)

    consumer.drain_once()
    consumer.drain_once()

    assert runner.runs == [("1.1.0", "PERSON:request-1")]
    assert world.queue.get_status(job) is TaskStatus.SUCCEEDED
    assert world.board.journal.run_state(run_of()) is RunState.DONE


def test_a_run_that_does_not_complete_fails_the_job(world: World) -> None:
    runner = Runner()
    runner.completed = False
    job = started(world)

    worker(world, runner).drain_once()

    assert world.queue.get_status(job) is TaskStatus.FAILED
    assert world.board.journal.run_state(run_of()) is RunState.FAILED


@pytest.mark.parametrize("change", ["revoked", "expired"])
def test_the_admission_decision_is_checked_again_at_the_run(world: World, change: str) -> None:
    runner = Runner()
    job = started(world)
    if change == "revoked":
        world.decisions.issue("decision-new", world.new, revoked=True)
    else:
        world.clock.move(days=31)

    worker(world, runner).drain_once()

    assert runner.runs == []
    assert world.queue.get_status(job) is TaskStatus.FAILED
    assert world.board.journal.run_state(run_of()) is RunState.REFUSED
    assert row_code(world) == f"sfx.deployment.decision_{change}"


def test_a_decision_revoked_during_composition_stops_the_run(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    runner = Runner()
    started(world)
    compose = type(world.composer).compose

    def revoke_while_composing(*args: object, **kwargs: object) -> object:
        composed = compose(*args, **kwargs)  # type: ignore[arg-type]
        world.decisions.issue("decision-new", world.new, revoked=True)
        return composed

    monkeypatch.setattr(type(world.composer), "compose", revoke_while_composing)

    worker(world, runner).drain_once()

    assert runner.runs == []


def test_a_job_of_another_version_is_not_run(world: World) -> None:
    runner = Runner()
    started(world)
    order = world.order(
        package=world.old,
        decision_id="decision-old",
        rollback=RollbackTarget(package=world.new, decision_id="decision-new"),
    )
    world.service.deploy(SCOPE, order, deployed_by=PERSON)

    worker(world, runner).drain_once()

    assert runner.runs == []
    assert row_code(world) == "sfx.deployment.job_superseded"


def enqueue(world: World, payload: bytes) -> TaskHandle:
    return world.queue.enqueue(
        TaskRequest(tenant_id=SCOPE.tenant_id, run_id="sfx-start-hostile", task_name=START_TASK_NAME, payload=payload)
    )


@pytest.mark.parametrize("payload", [b"", b"{}", b'{"workspace_id": 1}', b"\xff\xfe", b"[" * 10000])
def test_a_malformed_job_runs_nothing(world: World, payload: bytes) -> None:
    runner = Runner()
    handle = enqueue(world, payload)

    worker(world, runner).drain_once()

    assert runner.runs == []
    assert world.queue.get_status(handle) is TaskStatus.FAILED


def test_a_job_that_no_start_admitted_is_refused(world: World) -> None:
    runner = Runner()
    checksum = world.service.current(*TARGET).package.package_checksum
    payload = (
        f'{{"workspace_id": "{SCOPE.workspace_id}", "scenario_id": "{SCENARIO}", "deployment_id": "{DEPLOYMENT}",'
        f' "package_checksum": "{checksum}", "start": "PERSON:forged"}}'
    ).encode()
    enqueue(world, payload)

    worker(world, runner).drain_once()

    assert runner.runs == []


def restart_worker(world: World, runner: Runner) -> None:
    world.restart()
    consumer = worker(world, runner)
    consumer.start()
    assert consumer.stop()


def test_a_crash_between_claim_and_run_leaves_the_run_recorded_as_not_run(world: World) -> None:
    runner = Runner()
    job = started(world)
    assert len(world.queue.claim_pending(limit=1)) == 1  # the process dies here

    restart_worker(world, runner)

    assert runner.runs == []
    assert world.board.journal.run_state(run_of()) is RunState.NOT_RUN
    assert world.queue.get_status(job) is TaskStatus.FAILED


def test_a_crash_during_the_run_leaves_an_unknown_outcome_and_no_second_run(world: World) -> None:
    runner = Runner()
    started(world)
    assert len(world.queue.claim_pending(limit=1)) == 1
    assert world.board.journal.claim_run(run_of())  # the process dies inside the run

    restart_worker(world, runner)

    assert runner.runs == []
    assert world.board.journal.run_state(run_of()) is RunState.OUTCOME_UNKNOWN


def test_a_delivery_of_a_run_that_already_began_does_not_run_again(world: World) -> None:
    runner = Runner()
    job = started(world)
    assert world.board.journal.claim_run(run_of())

    worker(world, runner).drain_once()

    assert runner.runs == []
    assert world.board.journal.run_state(run_of()) is RunState.OUTCOME_UNKNOWN
    assert world.queue.get_status(job) is TaskStatus.FAILED


def test_a_runner_that_fails_midway_leaves_an_unknown_outcome(world: World) -> None:
    runner = Runner()

    def broken() -> None:
        raise ConnectionError("lost")

    runner.during = broken
    job = started(world)

    worker(world, runner).drain_once()

    assert world.board.journal.run_state(run_of()) is RunState.OUTCOME_UNKNOWN
    assert world.queue.get_status(job) is not TaskStatus.SUCCEEDED
