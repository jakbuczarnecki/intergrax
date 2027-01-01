# © Artur Czarnecki. All rights reserved.

"""SFP-S11-05: suspension, nothing begins after it, the person's resume, rollback and incident records."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pytest
from intergrax.integrations.contracts.document_store import DocumentRecord

from agents.scenario_factory.contracts import PrincipalRef
from agents.scenario_factory.deployment import (
    SUSPENSION_LIMIT_SECONDS,
    DeploymentRefused,
    IncidentEvidence,
    IncidentRecord,
)
from agents.scenario_factory.deployment.partitions import suspension_partition
from agents.scenario_factory.execution.errors import ActionRefused
from agents.scenario_factory.tests.deployment.stop_support import (
    TARGET,
    Runner,
    incidents,
    resume,
    suspend,
    worker,
)
from agents.scenario_factory.tests.deployment.support import DEPLOYMENT, PERSON, World
from agents.scenario_factory.tests.persistence.support import SCENARIO, SCOPE, Platform, open_scenario

pytestmark = pytest.mark.unit

AUTOMATION = PrincipalRef(principal_id="monitor-1", actor_kind="SYSTEM")
KEY = "sha256:" + "a" * 64


@pytest.fixture
def world(tmp_path: Path) -> Iterator[World]:
    platform = Platform("memory", tmp_path)
    backend = platform.open()
    open_scenario(backend.records)
    world = World(tmp_path, backend)
    world.service.deploy(SCOPE, world.order(), deployed_by=PERSON)
    yield world
    platform.close()


def start(world: World, request_id: str) -> object:
    return world.starter.person(*TARGET, request_id=request_id, requested_by=PERSON)


def begin_write(world: World, scenario_id: str = SCENARIO) -> str:
    return world.board.begin_write(SCOPE, scenario_id, key=KEY)


def refused(code: str, call: Callable[[], object]) -> None:
    with pytest.raises((DeploymentRefused, ActionRefused)) as caught:
        call()
    assert caught.value.code == code


def roll_back(world: World, by: PrincipalRef) -> object:
    return world.service.roll_back(*TARGET, rolled_back_by=by)


def test_no_start_of_any_kind_begins_after_a_suspension(world: World) -> None:
    suspend(world)

    refused("sfx.suspension.suspended", lambda: start(world, "request-2"))
    refused(
        "sfx.suspension.suspended",
        lambda: world.starter.event(*TARGET, event_type="invoice.received", event_id="event-1"),
    )
    tick = world.starter.tick(*TARGET)
    assert tick.started == () and len(tick.refused) == 1
    assert world.queue.job_ids == set()


def test_a_job_accepted_before_the_stop_is_not_picked_up_even_after_a_resume(world: World) -> None:
    runner = Runner()
    start(world, "request-1")
    suspend(world)
    resume(world)

    worker(world, runner).drain_once()

    assert runner.runs == []


def test_no_job_runs_while_suspended_and_a_new_start_runs_after_the_resume(world: World) -> None:
    runner = Runner()
    start(world, "request-1")
    suspend(world)
    consumer = worker(world, runner)

    consumer.drain_once()
    assert runner.runs == []
    resume(world)
    start(world, "request-2")
    consumer.drain_once()

    assert runner.runs == [("1.1.0", "PERSON:request-2")]


def test_a_suspension_during_composition_stops_the_run(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    runner = Runner()
    start(world, "request-1")
    compose = type(world.composer).compose

    def suspend_while_composing(*args: object, **kwargs: object) -> object:
        composed = compose(*args, **kwargs)  # type: ignore[arg-type]
        suspend(world)
        return composed

    monkeypatch.setattr(type(world.composer), "compose", suspend_while_composing)

    worker(world, runner).drain_once()

    assert runner.runs == []


def test_the_suspension_is_in_force_within_the_declared_time(world: World) -> None:
    def write_until_refused() -> float:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                begin_write(world)
            except ActionRefused:
                return time.monotonic()
        raise AssertionError("writes kept starting")

    with ThreadPoolExecutor(max_workers=1) as pool:
        writer = pool.submit(write_until_refused)
        asked = time.monotonic()
        incident = suspend(world)
        returned = time.monotonic()
        first_refusal = writer.result(timeout=15)

    assert first_refusal - asked < SUSPENSION_LIMIT_SECONDS
    assert returned - asked < SUSPENSION_LIMIT_SECONDS
    assert incident.confirmed_after_ms is not None
    assert incident.confirmed_after_ms <= incident.limit_ms == SUSPENSION_LIMIT_SECONDS * 1000
    refused("sfx.suspension.suspended", lambda: begin_write(world))


def test_the_suspension_survives_a_restart(world: World) -> None:
    suspend(world)
    world.restart()

    refused("sfx.suspension.suspended", lambda: start(world, "request-2"))


def test_deploying_again_does_not_resume(world: World) -> None:
    suspend(world)
    world.service.deploy(SCOPE, world.order(), deployed_by=PERSON)

    refused("sfx.suspension.suspended", lambda: start(world, "request-2"))


def test_a_damaged_state_means_stop(world: World) -> None:
    partition = suspension_partition(SCOPE, SCENARIO)
    world.documents.put(DocumentRecord(partition_key=partition, row_key="state", data={"suspended": 7}))

    refused("sfx.suspension.state_unreadable", lambda: start(world, "request-2"))
    refused("sfx.suspension.state_unreadable", lambda: begin_write(world))


def test_a_store_that_does_not_answer_means_stop(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    def gone(partition_key: str, row_key: str) -> None:
        raise ConnectionError("the store is gone")

    monkeypatch.setattr(world.documents, "get", gone)

    refused("sfx.suspension.state_unreadable", lambda: world.board.require_active(*TARGET))
    refused("sfx.suspension.state_unreadable", lambda: begin_write(world))


def test_a_missing_state_means_stop(world: World) -> None:
    refused("sfx.suspension.state_unknown", lambda: world.board.require_active(SCOPE, SCENARIO, "dep-other"))
    refused("sfx.suspension.state_unknown", lambda: begin_write(world, "scenario-never-deployed"))


def test_an_automatic_actor_suspends_and_never_resumes(world: World) -> None:
    service = incidents(world)
    incident = service.suspend(*TARGET, cause_code="alert", suspended_by=AUTOMATION)

    assert incident.suspended_by == AUTOMATION
    refused(
        "sfx.deployment.not_a_person",
        lambda: service.resume(*TARGET, resumed_by=AUTOMATION, reason_code="alert-cleared"),
    )
    refused("sfx.suspension.suspended", lambda: start(world, "request-2"))
    resumed = service.resume(*TARGET, resumed_by=PERSON, reason_code="checked")
    assert resumed.resumption is not None and resumed.resumption.resumed_by == PERSON
    assert (resumed.version, resumed.cause_code) == (incident.version + 1, "alert")


def test_a_second_suspension_keeps_the_first_incident(world: World) -> None:
    first = suspend(world, "wrong-results")

    assert suspend(world, "other-cause") == first
    resume(world)
    refused("sfx.suspension.not_suspended", lambda: resume(world))


def test_a_failed_record_leaves_the_deployment_suspended_and_can_be_written_again(world: World) -> None:
    refused("sfx.incident.invalid", lambda: suspend(world, "x" * 300))
    refused("sfx.suspension.suspended", lambda: start(world, "request-2"))
    refused("sfx.incident.missing", lambda: resume(world))

    incident = suspend(world, "wrong-results")

    assert incident.cause_code == "wrong-results"
    assert resume(world).resumption is not None


def test_the_incident_keeps_cause_time_person_runs_writes_and_evidence_digests(world: World) -> None:
    runner = Runner()
    held: list[IncidentRecord] = []

    def stop_during_the_run() -> None:
        begin_write(world)
        held.append(
            incidents(world).suspend(
                *TARGET,
                cause_code="wrong-results",
                suspended_by=PERSON,
                evidence=(IncidentEvidence(evidence_id="ticket-1", digest="sha256:" + "c" * 64),),
            )
        )

    runner.during = stop_during_the_run
    start(world, "request-1")
    start(world, "request-queued")
    consumer = worker(world, runner)
    consumer.drain_once()

    incident = held[0]
    assert (incident.cause_code, incident.suspended_by) == ("wrong-results", PERSON)
    assert datetime.fromisoformat(incident.suspended_at) == world.clock.now
    ran = runner.runs[0][1]  # the queue does not promise which of the two jobs is claimed first
    waiting = ({"PERSON:request-1", "PERSON:request-queued"} - {ran}).pop()
    first_states = {item.run_key: item.state for item in incident.runs}
    assert first_states == {ran: "STARTED", waiting: "QUEUED"}
    assert [item.state for item in incident.writes] == ["IN_PROGRESS"]
    digests = {item.evidence_id: item.digest for item in incident.evidence}
    assert set(digests) == {"deployment-record", "ticket-1"}
    assert digests["deployment-record"] == world.service.current(*TARGET).canonical_digest

    consumer.drain_once()
    refused("sfx.suspension.suspended", lambda: begin_write(world))
    assessed = incidents(world).assess(SCOPE, SCENARIO, incident.incident_id, assessed_by=PERSON)

    assert {item.run_key: item.state for item in assessed.runs} == {ran: "DONE", waiting: "REFUSED"}
    assert len(runner.runs) == 1
    assert sorted(item.state for item in assessed.writes) == ["IN_PROGRESS", "REFUSED"]
    assert assessed.evidence == incident.evidence


def test_evidence_is_never_replaced(world: World) -> None:
    incident = suspend(world)
    forged = IncidentEvidence(evidence_id="deployment-record", digest="sha256:" + "e" * 64)

    refused(
        "sfx.incident.evidence_changed",
        lambda: incidents(world).assess(SCOPE, SCENARIO, incident.incident_id, assessed_by=PERSON, evidence=(forged,)),
    )


def test_rehearsal_suspend_return_to_the_target_and_start_it(world: World) -> None:
    runner = Runner()
    consumer = worker(world, runner)
    start(world, "request-1")
    consumer.drain_once()

    refused("sfx.deployment.rollback_needs_suspension", lambda: roll_back(world, PERSON))
    suspend(world)
    refused("sfx.deployment.not_a_person", lambda: roll_back(world, AUTOMATION))
    roll_back(world, PERSON)
    refused("sfx.suspension.suspended", lambda: start(world, "request-2"))
    resume(world)
    start(world, "request-3")
    consumer.drain_once()

    record = world.service.current(SCOPE, SCENARIO, DEPLOYMENT)
    assert record.package == world.old
    assert record.rollback.package == world.new
    assert runner.runs == [("1.1.0", "PERSON:request-1"), ("1.0.0", "PERSON:request-3")]


def test_a_revoked_target_decision_refuses_the_rollback(world: World) -> None:
    suspend(world)
    world.decisions.issue("decision-old", world.old, revoked=True)

    refused("sfx.deployment.decision_revoked", lambda: roll_back(world, PERSON))
    assert world.service.current(SCOPE, SCENARIO, DEPLOYMENT).package == world.new
