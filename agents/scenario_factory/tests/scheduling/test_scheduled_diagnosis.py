# © Artur Czarnecki. All rights reserved.

"""SFP-S8-09: only an approved diagnostic version is started, once per key, within its limits."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from agents.scenario_factory.deployment import DeploymentRefused, RollbackTarget, StartOutcome
from agents.scenario_factory.execution.read_only import ReadOnlyScenarioPolicy, scenario_authorization
from agents.scenario_factory.persistence import SfxScope
from agents.scenario_factory.tests.deployment.stop_support import Runner, worker
from agents.scenario_factory.tests.deployment.support import DEPLOYMENT, PERSON, World, plan
from agents.scenario_factory.tests.persistence.support import (
    FOREIGN_SCOPES,
    SCENARIO,
    SCOPE,
    Platform,
    at,
    open_scenario,
)
from agents.scenario_factory.tests.scheduling.support import (
    approval_of,
    limits,
    order,
    qualify,
    schedule,
    schedules,
    starter,
)

pytestmark = pytest.mark.unit

AGENT = PERSON.model_copy(update={"actor_kind": "AGENT"})


@pytest.fixture
def world(tmp_path: Path) -> Iterator[World]:
    platform = Platform("sqlite", tmp_path)
    backend = platform.open()
    open_scenario(backend.records)
    built = World(tmp_path, backend)
    built.service.deploy(SCOPE, built.order(), deployed_by=PERSON)
    yield built
    platform.close()


def event(world: World, event_id: str = "e-1", scope: SfxScope = SCOPE) -> StartOutcome:
    return starter(world).event(scope, SCENARIO, DEPLOYMENT, event_type="invoice.received", event_id=event_id)


def refusal(call: object) -> str:
    assert callable(call)
    with pytest.raises(DeploymentRefused) as caught:
        call()
    return caught.value.code


class NoAdmission:
    """A scheduled worker must admit its run; these tests count runs, ``test_completion`` checks admission."""

    def admit(self, scope: SfxScope, *, scenario_id: str, run_id: str, run_digest: str) -> None:
        return None


def drain(world: World) -> Runner:
    runner = Runner()
    running = worker(world, runner, NoAdmission())
    running.drain_once()
    running.drain_once()
    return runner


def test_nothing_starts_before_a_schedule_of_an_approved_version(world: World) -> None:
    assert refusal(lambda: event(world)) == "sfx.diagnosis.not_scheduled"
    assert "REFUSED_START" in world.kinds() and not world.queue.job_ids


@pytest.mark.parametrize(
    ("evidence", "code"),
    [
        ({"scenario_type": "measuring"}, "sfx.diagnosis.not_diagnostic"),
        ({"scenario_type": None}, "sfx.diagnosis.not_diagnostic"),
        ({"verdict": "FAIL"}, "sfx.diagnosis.not_qualified"),
    ],
)
def test_only_a_passing_diagnostic_version_is_scheduled(world: World, evidence: dict[str, str], code: str) -> None:
    blueprint, qualification = qualify(world, world.new, **evidence)  # type: ignore[arg-type]
    assert (
        refusal(
            lambda: schedules(world).schedule(SCOPE, order(blueprint, qualification), scheduled_by=PERSON, at=at(1))
        )
        == code
    )


def test_the_approval_must_cover_exactly_this_qualification(world: World) -> None:
    blueprint, qualification = qualify(world, world.new)
    _, other = qualify(world, world.new, name="other")
    service = schedules(world)
    stale = order(blueprint, qualification, approval=approval_of(other))
    assert refusal(lambda: service.schedule(SCOPE, stale, scheduled_by=PERSON, at=at(1))) == (
        "sfx.diagnosis.approval_invalid"
    )
    unrelated = order(blueprint, other)
    assert refusal(lambda: service.schedule(SCOPE, unrelated, scheduled_by=PERSON, at=at(1))) == (
        "sfx.diagnosis.blueprint_mismatch"
    )
    good = order(blueprint, qualification)
    assert refusal(lambda: service.schedule(SCOPE, good, scheduled_by=AGENT, at=at(1))) == "sfx.diagnosis.not_a_person"


def test_a_qualification_of_another_version_is_refused(world: World) -> None:
    blueprint, qualification = qualify(world, world.old)
    wrong = order(blueprint, qualification)
    assert refusal(lambda: schedules(world).schedule(SCOPE, wrong, scheduled_by=PERSON, at=at(1))) == (
        "sfx.diagnosis.version_not_qualified"
    )


def test_a_changed_version_needs_a_new_approval(world: World) -> None:
    schedule(world)
    assert event(world).status == "STARTED"
    back = RollbackTarget(package=world.new, decision_id="decision-new")
    changed = world.order(package=world.old, decision_id="decision-old", rollback=back)
    world.service.deploy(SCOPE, changed, deployed_by=PERSON)
    assert refusal(lambda: event(world, "e-2")) == "sfx.diagnosis.version_changed"
    blueprint, qualification = qualify(world, world.old)
    schedules(world).schedule(SCOPE, order(blueprint, qualification), scheduled_by=PERSON, at=at(2))
    assert event(world, "e-3").status == "STARTED"


def test_a_requalified_version_needs_a_new_approval(world: World) -> None:
    schedule(world)
    qualify(world, world.new, verdict="FAIL")
    assert refusal(lambda: event(world)) == "sfx.diagnosis.not_qualified"


def test_the_same_event_twice_starts_one_run(world: World) -> None:
    schedule(world)
    first, second = event(world), event(world)
    assert (first.status, second.status) == ("STARTED", "DUPLICATE") and first.task_id == second.task_id
    assert len(drain(world).runs) == 1


def test_the_same_event_delivered_concurrently_starts_one_run(world: World) -> None:
    schedule(world, limits=limits(max_starts=1))
    gate = Barrier(4)

    def deliver(_: int) -> StartOutcome:
        gate.wait()
        return event(world)

    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(deliver, range(4)))
    assert [item.status for item in outcomes].count("STARTED") == 1
    assert len({item.task_id for item in outcomes}) == 1
    assert len(drain(world).runs) == 1


def test_a_crash_between_receiving_and_starting_still_starts_one_run(world: World) -> None:
    schedule(world, limits=limits(max_starts=1))
    world.queue.broken = True
    with pytest.raises(OSError):
        event(world)
    world.restart()
    assert event(world).status == "DUPLICATE" and event(world).status == "DUPLICATE"
    assert len(drain(world).runs) == 1


def test_a_stop_by_a_person_ends_further_starts_and_the_waiting_job(world: World) -> None:
    schedule(world)
    event(world)
    assert refusal(lambda: schedules(world).stop(SCOPE, SCENARIO, DEPLOYMENT, stopped_by=AGENT)) == (
        "sfx.diagnosis.not_a_person"
    )
    schedules(world).stop(SCOPE, SCENARIO, DEPLOYMENT, stopped_by=PERSON)
    assert refusal(lambda: event(world, "e-2")) == "sfx.suspension.suspended"
    assert refusal(
        lambda: starter(world).person(SCOPE, SCENARIO, DEPLOYMENT, request_id="p-1", requested_by=PERSON)
    ) == ("sfx.suspension.suspended")
    world.clock.move(hours=1)
    assert not starter(world).tick(SCOPE, SCENARIO, DEPLOYMENT).started
    assert not drain(world).runs


def test_the_frequency_limit_is_checked_before_a_start_of_every_trigger(world: World) -> None:
    schedule(world, limits=limits(max_starts=2, window_seconds=7200))
    assert event(world).status == "STARTED"
    asked = starter(world).person(SCOPE, SCENARIO, DEPLOYMENT, request_id="p-1", requested_by=PERSON)
    assert asked.status == "STARTED"
    assert refusal(lambda: event(world, "e-2")) == "sfx.diagnosis.frequency_limit"
    world.clock.move(hours=1)
    ticked = starter(world).tick(SCOPE, SCENARIO, DEPLOYMENT)
    assert ticked.refused and not ticked.started and len(world.queue.job_ids) == 2
    world.clock.move(hours=2)
    assert event(world, "e-2").status == "STARTED"


def test_the_cost_limit_is_checked_before_a_start(world: World) -> None:
    schedule(world, limits=limits(cost_per_start_minor_units=40, cost_budget_minor_units=100))
    event(world, "e-1")
    event(world, "e-2")
    assert refusal(lambda: event(world, "e-3")) == "sfx.diagnosis.cost_limit"
    assert len(world.queue.job_ids) == 2


def test_a_budget_below_one_start_is_no_limit_at_all() -> None:
    with pytest.raises(ValueError):
        limits(cost_per_start_minor_units=100, cost_budget_minor_units=99)


def test_a_schedule_needs_a_deployment_with_a_schedule_or_event(world: World) -> None:
    world.service.deploy(SCOPE, world.order(start=plan(schedule=None, event_types=())), deployed_by=PERSON)
    assert refusal(lambda: schedule(world)) == "sfx.diagnosis.no_trigger"


@pytest.mark.parametrize("foreign", FOREIGN_SCOPES)
def test_another_tenant_or_workspace_cannot_schedule_or_start(world: World, foreign: SfxScope) -> None:
    schedule(world)
    assert schedules(world).current(foreign, SCENARIO, DEPLOYMENT) is None
    assert refusal(lambda: event(world, scope=foreign)) == "sfx.deployment.unknown"


def test_a_scheduled_diagnosis_is_read_only(world: World) -> None:
    policy = scenario_authorization("diagnostic", object())  # type: ignore[arg-type]
    assert isinstance(policy, ReadOnlyScenarioPolicy)
    blueprint, _ = qualify(world, world.new)
    writing = {**blueprint.model_dump(mode="json"), "tool_allowlist": [{"tool_id": "erp.post", "side_effect": "WRITE"}]}
    with pytest.raises(ValueError, match="diagnostic_write_tool"):
        type(blueprint).sealed(**{key: value for key, value in writing.items() if key != "canonical_digest"})


def test_a_scheduled_deployment_starts_only_through_the_guard(world: World) -> None:
    plain = world.starter
    schedule(world)
    for start in (
        lambda: plain.event(SCOPE, SCENARIO, DEPLOYMENT, event_type="invoice.received", event_id="e-1"),
        lambda: plain.person(SCOPE, SCENARIO, DEPLOYMENT, request_id="p-1", requested_by=PERSON),
    ):
        assert refusal(start) == "sfx.diagnosis.guard_required"
    world.clock.move(hours=2)
    ticked = plain.tick(SCOPE, SCENARIO, DEPLOYMENT)
    assert ticked.refused and not ticked.started and not world.queue.job_ids
    assert event(world).status == "STARTED"
