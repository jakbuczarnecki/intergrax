# © Artur Czarnecki. All rights reserved.

"""SFP-S11-02: schedule, event and person start the scenario; missed and double starts are recorded."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from datetime import timedelta
from pathlib import Path

import pytest
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.queueing.contracts.task_queue import TaskHandle, TaskStatus

from agents.scenario_factory.contracts import PrincipalRef
from agents.scenario_factory.deployment import (
    DeploymentRefused,
    StartLedger,
    StartOutcome,
    event_key,
    person_key,
)
from agents.scenario_factory.tests.deployment.support import DEPLOYMENT, PERSON, T0, DurableStore, World, plan
from agents.scenario_factory.tests.persistence.support import SCENARIO, SCOPE

pytestmark = pytest.mark.unit

TARGET = (SCOPE, SCENARIO, DEPLOYMENT)
AGENT = PrincipalRef(principal_id="agent-1", actor_kind="AGENT")


def arrive(world: World, event_id: str = "e-1") -> StartOutcome:
    return world.starter.event(*TARGET, event_type="invoice.received", event_id=event_id)


def ask(world: World, request_id: str = "r-1") -> StartOutcome:
    return world.starter.person(*TARGET, request_id=request_id, requested_by=PERSON)


def job_status(world: World, outcome: StartOutcome) -> TaskStatus:
    assert outcome.task_id is not None
    return world.queue.get_status(TaskHandle(outcome.task_id, "document_store", SCOPE.tenant_id))


@pytest.mark.parametrize("start", [arrive, ask], ids=["event", "person"])
def test_an_event_or_a_person_starts_one_job_and_a_second_delivery_is_recorded(deployed: World, start) -> None:
    first, second = start(deployed), start(deployed)

    assert (first.status, second.status) == ("STARTED", "DUPLICATE")
    assert second.task_id == first.task_id
    assert deployed.queue.job_ids == {first.task_id}
    assert job_status(deployed, first) is TaskStatus.PENDING
    assert deployed.kinds() == ["DOUBLE_DELIVERY"]


def test_the_schedule_starts_each_occurrence_once(deployed: World) -> None:
    first = deployed.starter.tick(*TARGET)
    again = deployed.starter.tick(*TARGET)
    deployed.clock.move(hours=1)
    second = deployed.starter.tick(*TARGET)

    assert [item.status for item in first.started] == ["STARTED"]
    assert again.started == ()
    assert [item.status for item in second.started] == ["STARTED"]
    assert len(deployed.queue.job_ids) == 2
    assert deployed.kinds() == []


def test_occurrences_missed_while_the_process_was_down_are_recorded(deployed: World) -> None:
    deployed.starter.tick(*TARGET)
    deployed.clock.move(hours=3, seconds=10)
    deployed.restart()

    result = deployed.starter.tick(*TARGET)

    assert result.missed == ("SCHEDULE:2027-03-01T13:00:00.000000Z", "SCHEDULE:2027-03-01T14:00:00.000000Z")
    assert [item.key for item in result.started] == ["SCHEDULE:2027-03-01T15:00:00.000000Z"]
    assert deployed.kinds() == ["MISSED_START", "MISSED_START"]
    assert deployed.starter.tick(*TARGET).missed == ()


def test_a_clock_that_jumps_forward_is_examined_in_full_over_several_ticks(deployed: World) -> None:
    deployed.starter.tick(*TARGET)
    deployed.clock.move(hours=10)
    starter = deployed.new_starter(tick_limit=4)

    results = [starter.tick(*TARGET) for _ in range(3)]

    assert [item.complete for item in results] == [False, False, True]
    assert sum(len(item.missed) for item in results) == 9
    assert sum(len(item.started) for item in results) == 1


def test_a_clock_that_goes_back_starts_nothing_until_a_person_accepts_it(deployed: World) -> None:
    deployed.clock.move(hours=2)
    deployed.starter.tick(*TARGET)
    deployed.clock.move(hours=-2)
    deployed.restart()

    back = deployed.starter.tick(*TARGET)

    assert back.clock_went_back
    assert back.started == ()
    assert "CLOCK_WENT_BACK" in deployed.kinds()
    with pytest.raises(DeploymentRefused, match="sfx.deployment.not_a_person"):
        deployed.starter.accept_clock(*TARGET, accepted_by=AGENT)
    deployed.starter.accept_clock(*TARGET, accepted_by=PERSON)
    jobs = set(deployed.queue.job_ids)
    deployed.clock.move(hours=1)
    assert deployed.starter.tick(*TARGET).started == ()  # 13:00 was recorded as missed: it is not run again
    assert deployed.queue.job_ids == jobs
    deployed.clock.move(hours=2)
    assert [item.status for item in deployed.starter.tick(*TARGET).started] == ["STARTED"]
    assert "CLOCK_ACCEPTED" in deployed.kinds()


def test_a_clock_set_back_revives_no_expired_decision(deployed: World) -> None:
    deployed.clock.move(days=31)
    with pytest.raises(DeploymentRefused, match="sfx.deployment.decision_expired"):
        arrive(deployed, "e-1")
    deployed.clock.move(days=-31)

    with pytest.raises(DeploymentRefused, match="sfx.deployment.decision_expired"):
        arrive(deployed, "e-2")
    assert deployed.queue.job_ids == set()


@pytest.mark.parametrize("changes", [{"revoked": True}, {"expires_at": T0}], ids=["revoked", "expired"])
def test_no_start_without_a_live_decision(deployed: World, changes: dict[str, object]) -> None:
    deployed.decisions.issue("decision-new", deployed.new, **changes)

    with pytest.raises(DeploymentRefused):
        arrive(deployed)
    with pytest.raises(DeploymentRefused):
        ask(deployed)
    tick = deployed.starter.tick(*TARGET)

    assert tick.refused == ("SCHEDULE:2027-03-01T12:00:00.000000Z",)
    assert deployed.queue.job_ids == set()
    assert deployed.kinds() == ["REFUSED_START"] * 3


def test_the_same_event_delivered_at_the_same_moment_starts_once(deployed: World) -> None:
    barrier = threading.Barrier(8)
    outcomes: list[StartOutcome] = []

    def deliver() -> None:
        starter = deployed.new_starter()
        barrier.wait()
        outcomes.append(starter.event(*TARGET, event_type="invoice.received", event_id="e-1"))

    threads = [threading.Thread(target=deliver) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    assert sorted(item.status for item in outcomes) == ["DUPLICATE"] * 7 + ["STARTED"]
    assert len({item.task_id for item in outcomes}) == 1
    assert deployed.kinds() == ["DOUBLE_DELIVERY"] * 7


def test_a_second_delivery_is_still_recognised_after_a_restart(deployed: World) -> None:
    first = arrive(deployed)
    deployed.restart()

    second = arrive(deployed)

    assert (second.status, second.task_id) == ("DUPLICATE", first.task_id)
    assert deployed.kinds() == ["DOUBLE_DELIVERY"]


def test_an_accepted_start_that_never_reached_the_queue_is_recorded_as_missed(deployed: World) -> None:
    deployed.queue.broken = True
    with pytest.raises(ConnectionError):
        arrive(deployed)
    deployed.restart()
    deployed.clock.move(minutes=5)

    found = deployed.starter.reconcile(*TARGET)
    late = arrive(deployed)

    assert found.missed == (event_key("invoice.received", "e-1"),)
    assert found.source_coverage == "NOT_MEASURED"
    assert (late.status, late.task_id) == ("LATE", None)
    assert deployed.queue.job_ids == set()
    assert deployed.kinds() == ["LATE_DELIVERY", "MISSED_START"]
    assert deployed.starter.reconcile(*TARGET).missed == ()


def test_a_redelivery_before_reconciliation_completes_the_start_as_one_job(deployed: World) -> None:
    deployed.queue.broken = True
    with pytest.raises(ConnectionError):
        ask(deployed)
    deployed.restart()

    again = ask(deployed)

    assert again.status == "DUPLICATE"
    assert deployed.queue.job_ids == {again.task_id}
    assert deployed.starter.reconcile(*TARGET).missed == ()


def test_what_the_source_sent_and_never_arrived_is_recorded_as_missed(deployed: World) -> None:
    arrive(deployed, "e-1")
    sent = [event_key("invoice.received", "e-1"), event_key("invoice.received", "e-2"), person_key("r-9")]

    found = deployed.starter.reconcile(*TARGET, sent_by_source=sent)

    assert found.missed == (sent[1], sent[2])
    assert found.source_coverage == "CHECKED_AGAINST_SOURCE"
    assert arrive(deployed, "e-2").status == "LATE"
    assert deployed.kinds() == ["LATE_DELIVERY", "MISSED_START", "MISSED_START"]


def test_a_sent_list_with_something_else_records_nothing(deployed: World) -> None:
    with pytest.raises(DeploymentRefused, match="sfx.deployment.start_invalid"):
        deployed.starter.reconcile(*TARGET, sent_by_source=[person_key("r-1"), "SCHEDULE:2027-03-01"])

    assert deployed.kinds() == []


def test_a_start_kept_through_the_end_of_a_process_is_known_to_the_next_one(tmp_path: Path) -> None:
    journal = tmp_path / "documents.jsonl"
    program = (
        "import os, sys\n"
        "from datetime import UTC, datetime\n"
        "from pathlib import Path\n"
        "from agents.scenario_factory.deployment import StartLedger\n"
        "from agents.scenario_factory.tests.deployment.support import DurableStore\n"
        "ledger = StartLedger(DurableStore(Path(sys.argv[1])))\n"
        "ledger.claim('p', 'PERSON:r-1', 'PERSON', datetime(2027, 3, 1, tzinfo=UTC), missed=False)\n"
        "os._exit(0)\n"
    )
    root = Path(__file__).resolve().parents[4]
    path = json.dumps([str(root), str(root / "agents")])
    subprocess.run(
        [sys.executable, "-c", f"import sys; sys.path[:0] = {path}\n{program}", str(journal)],
        cwd=root,
        check=True,
        timeout=300,
    )

    ledger = StartLedger(DurableStore(journal))

    assert not ledger.claim("p", "PERSON:r-1", "PERSON", T0 + timedelta(1), missed=False)
    assert not ledger.admitted("p", "PERSON:r-1")


def test_a_store_that_forgets_on_restart_is_refused() -> None:
    with pytest.raises(DeploymentRefused, match="sfx.deployment.store_not_durable"):
        StartLedger(InMemoryDocumentStore())


@pytest.mark.parametrize("value", ["", " padded", "a" * 257, "line\nbreak", "ę"])
def test_a_malformed_identifier_starts_nothing(deployed: World, value: str) -> None:
    with pytest.raises(DeploymentRefused, match="sfx.deployment.start_invalid"):
        arrive(deployed, value)
    with pytest.raises(DeploymentRefused, match="sfx.deployment.start_invalid"):
        ask(deployed, value)
    assert deployed.queue.job_ids == set()


def test_only_the_planned_ways_start_the_scenario(world: World) -> None:
    order = world.order(start=plan(schedule=None, event_types=("invoice.received",), person=False))
    world.service.deploy(SCOPE, order, deployed_by=PERSON)

    with pytest.raises(DeploymentRefused, match="sfx.deployment.trigger_not_planned"):
        ask(world)
    with pytest.raises(DeploymentRefused, match="sfx.deployment.trigger_not_planned"):
        world.starter.tick(*TARGET)
    with pytest.raises(DeploymentRefused, match="sfx.deployment.trigger_not_planned"):
        world.starter.event(*TARGET, event_type="order.placed", event_id="e-1")


def test_an_agent_is_not_a_person(deployed: World) -> None:
    with pytest.raises(DeploymentRefused, match="sfx.deployment.not_a_person"):
        deployed.starter.person(*TARGET, request_id="r-1", requested_by=AGENT)
