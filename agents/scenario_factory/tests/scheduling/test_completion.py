# © Artur Czarnecki. All rights reserved.

"""SFP-S8-09: a completed scheduled diagnosis reaches the portfolio from the worker alone, once."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest
from intergrax.queueing.contracts.task_queue import TaskHandle, TaskStatus
from intergrax.runtime.background_execution.bootstrap import BackgroundExecutionIdentity

from agents.scenario_factory.deployment import ComposedScenario, RunRef, RunResult, RunState, StartJob
from agents.scenario_factory.discovery.finding_service import DiagnosticFindingService
from agents.scenario_factory.execution.recorded import RecordedSandboxRuns
from agents.scenario_factory.persistence import SfxScope
from agents.scenario_factory.portfolio import PortfolioService
from agents.scenario_factory.scheduling import DiagnosisCompletion
from agents.scenario_factory.tests.blueprint.support import Harness
from agents.scenario_factory.tests.deployment.stop_support import Runner, start_handler, worker
from agents.scenario_factory.tests.deployment.support import DEPLOYMENT, PERSON, World
from agents.scenario_factory.tests.discovery import finding_support as found
from agents.scenario_factory.tests.persistence.support import SCENARIO, SCOPE, WORK_ITEM, Platform, open_scenario
from agents.scenario_factory.tests.scheduling.support import schedule, starter

pytestmark = pytest.mark.unit


@pytest.fixture
def world(tmp_path: Path) -> Iterator[World]:
    platform = Platform("sqlite", tmp_path)
    backend = platform.open()
    open_scenario(backend.records)
    built = World(tmp_path, backend)
    built.service.deploy(SCOPE, built.order(), deployed_by=PERSON)
    schedule(built)
    yield built
    platform.close()


class Diagnosing(Runner):
    """Records the sandbox run and its finding, as the runner of a diagnostic host does."""

    def __init__(self, world: World) -> None:
        super().__init__()
        self.world = world
        self.reported: str | None = None
        self.digest: str | None = None

    def record(self, run_id: str) -> RunResult:
        backend = self.world.backend
        found.add_run(backend, run_id=run_id, plan_id=f"sfx:ref1:test-plan-{run_id}")
        fixtures = found.Fixtures(dict(found.CONTENT))
        service = DiagnosticFindingService(records=backend.records, inputs=fixtures)
        lines = {"l1": found.overcharge("E1")}
        finding = found.draft("f1", "15", lines)
        found.World(backend, fixtures, service).record(finding, run_id=run_id, minute=5)
        record = RecordedSandboxRuns(backend.records).get(SCOPE, SCENARIO, run_id)
        assert record is not None
        return RunResult(completed=True, run_id=run_id, run_digest=record.run.canonical_digest)

    def run(self, composed: ComposedScenario, job: StartJob, *, tenant_id: str) -> RunResult:
        super().run(composed, job, tenant_id=tenant_id)
        if not self.completed:
            return RunResult(completed=False)
        result = self.record(f"run-{len(self.runs)}")
        return result.model_copy(
            update={"run_id": self.reported or result.run_id, "run_digest": self.digest or result.run_digest}
        )


class Completion:
    """The real completion, counted; ``broken`` fails it as a storage fault would."""

    def __init__(self, world: World) -> None:
        self.world = world
        self.calls: list[str] = []
        self.broken = False

    def admit(self, scope: SfxScope, *, scenario_id: str, run_id: str, run_digest: str) -> None:
        self.calls.append(run_id)
        if self.broken:
            raise OSError("the store is gone")
        records = self.world.backend.records
        DiagnosisCompletion(
            runs=RecordedSandboxRuns(records),
            portfolio=portfolio(self.world),
            admitted_by=PERSON,
            clock=self.world.clock,
        ).admit(scope, scenario_id=scenario_id, run_id=run_id, run_digest=run_digest)


def portfolio(world: World) -> PortfolioService:
    records = world.backend.records
    findings = DiagnosticFindingService(records=records, inputs=found.Fixtures(dict(found.CONTENT)))
    approvals = Harness(("user-approver",), WORK_ITEM, tenant=SCOPE.tenant_id, workspace=SCOPE.workspace_id).service
    return PortfolioService(records=records, findings=findings, approvals=approvals)


def start(world: World, event_id: str = "e-1") -> TaskHandle:
    outcome = starter(world).event(SCOPE, SCENARIO, DEPLOYMENT, event_type="invoice.received", event_id=event_id)
    assert outcome.task_id is not None
    return TaskHandle(task_id=outcome.task_id, provider="document_store", tenant_id=SCOPE.tenant_id)


def runs(world: World) -> dict[str, tuple[str, str | None, str | None]]:
    """Per start: run state, admission and the code that explains either."""
    partition = RunRef(SCOPE, SCENARIO, DEPLOYMENT, "any").partition
    return {
        str(row["start"]): (row["state"], row.get("admission"), row.get("admission_code") or row["code"])
        for row in world.board.journal.run_rows(partition).values()
    }


def drain(world: World, runner: Runner, completion: Completion | None) -> None:
    consumer = worker(world, runner, completion)
    consumer.drain_once()
    consumer.drain_once()


def redeliver(world: World, runner: Runner, completion: Completion) -> bool:
    partition = RunRef(SCOPE, SCENARIO, DEPLOYMENT, "any").partition
    (row,) = world.board.journal.accepted_rows(partition).values()
    job = StartJob(
        workspace_id=SCOPE.workspace_id,
        scenario_id=SCENARIO,
        deployment_id=DEPLOYMENT,
        package_checksum=world.new.package_checksum,
        start=str(row["start"]),
    )
    result = start_handler(world, runner, completion)(
        tenant_id=SCOPE.tenant_id,
        run_id="redelivery",
        payload=job.model_dump_json().encode(),
        idempotency_key=None,
        execution_identity=cast(BackgroundExecutionIdentity, None),
    )
    return result.success


def test_a_scheduled_diagnosis_reaches_the_portfolio_without_a_call(world: World) -> None:
    runner, completion = Diagnosing(world), Completion(world)
    job = start(world)

    drain(world, runner, completion)

    assert world.queue.get_status(job) is TaskStatus.SUCCEEDED
    assert [item[:2] for item in runs(world).values()] == [("DONE", "ADMITTED")]
    (row,) = world.board.journal.run_rows(RunRef(SCOPE, SCENARIO, DEPLOYMENT, "any").partition).values()
    assert row["run_id"] == "run-1" and row["run_digest"].startswith("sha256:")
    (entry,) = portfolio(world).rebuild(SCOPE).entries
    assert entry.findings[0].run_id == "run-1" and completion.calls == ["run-1"]

    assert not redeliver(world, runner, completion)
    assert completion.calls == ["run-1"] and len(runner.runs) == 1


def test_a_crash_between_the_run_and_the_admission_is_completed_once_at_restart(world: World) -> None:
    runner, completion = Diagnosing(world), Completion(world)
    job = start(world)
    assert len(world.queue.claim_pending(limit=1)) == 1
    partition = RunRef(SCOPE, SCENARIO, DEPLOYMENT, "any").partition
    (accepted,) = world.board.journal.accepted_rows(partition).values()
    run = RunRef(SCOPE, SCENARIO, DEPLOYMENT, str(accepted["start"]))
    assert world.board.journal.claim_run(run)
    result = runner.record("run-crash")
    recorded = {"run_id": result.run_id, "run_digest": result.run_digest, "admission": "PENDING"}
    world.board.journal.finish_run(run, RunState.DONE, result=recorded)  # the process dies here
    assert not portfolio(world).rebuild(SCOPE).entries

    for _ in range(2):
        world.restart()
        consumer = worker(world, runner, completion)
        consumer.start()
        assert consumer.stop()

    assert completion.calls == ["run-crash"] and runner.runs == []
    assert len(portfolio(world).rebuild(SCOPE).entries) == 1
    assert [item[:2] for item in runs(world).values()] == [("DONE", "ADMITTED")]
    assert world.queue.get_status(job) is TaskStatus.FAILED


def test_a_fault_leaves_the_admission_pending_and_a_redelivery_finishes_it(world: World) -> None:
    runner, completion = Diagnosing(world), Completion(world)
    completion.broken = True
    job = start(world)
    drain(world, runner, completion)
    assert world.queue.get_status(job) is TaskStatus.FAILED
    assert [item[:2] for item in runs(world).values()] == [("DONE", "PENDING")]

    completion.broken = False
    assert redeliver(world, runner, completion)

    assert len(runner.runs) == 1 and len(portfolio(world).rebuild(SCOPE).entries) == 1
    assert [item[:2] for item in runs(world).values()] == [("DONE", "ADMITTED")]


def test_the_next_scheduled_run_finishes_an_admission_left_pending(world: World) -> None:
    runner, completion = Diagnosing(world), Completion(world)
    completion.broken = True
    start(world)
    drain(world, runner, completion)
    completion.broken = False

    start(world, "e-2")
    drain(world, runner, completion)

    assert [item[:2] for item in runs(world).values()] == [("DONE", "ADMITTED")] * 2
    assert completion.calls == ["run-1", "run-2", "run-1"]


def test_a_failed_run_admits_nothing_and_says_why(world: World) -> None:
    runner, completion = Diagnosing(world), Completion(world)
    runner.completed = False
    start(world)

    drain(world, runner, completion)

    assert list(runs(world).values()) == [("FAILED", None, "sfx.deployment.run_failed")]
    assert completion.calls == [] and not portfolio(world).rebuild(SCOPE).entries


@pytest.mark.parametrize(
    ("reported", "digest", "code"),
    [
        ("run-never-recorded", None, "sfx.diagnosis.run_unrecorded"),
        (None, "sha256:" + "0" * 64, "sfx.diagnosis.run_altered"),
    ],
)
def test_a_run_the_record_does_not_back_is_refused_and_stays_visible(
    world: World, reported: str | None, digest: str | None, code: str
) -> None:
    runner, completion = Diagnosing(world), Completion(world)
    runner.reported, runner.digest = reported, digest
    job = start(world)

    drain(world, runner, completion)

    assert world.queue.get_status(job) is TaskStatus.FAILED
    assert list(runs(world).values()) == [("DONE", "REFUSED", code)]
    assert not portfolio(world).rebuild(SCOPE).entries


def test_a_runner_that_records_no_run_is_refused(world: World) -> None:
    completion = Completion(world)
    start(world)

    drain(world, Runner(), completion)

    assert list(runs(world).values()) == [("DONE", "REFUSED", "sfx.diagnosis.run_unrecorded")]
    assert completion.calls == []


def test_a_worker_without_a_follow_up_does_not_run_a_scheduled_diagnosis(world: World) -> None:
    runner = Runner()
    start(world)

    drain(world, runner, None)

    assert runner.runs == []
    assert list(runs(world).values()) == [("REFUSED", None, "sfx.diagnosis.completion_required")]
