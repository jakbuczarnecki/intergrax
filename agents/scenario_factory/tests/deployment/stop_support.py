# © Artur Czarnecki. All rights reserved.

"""The worker and the incident service over the deployment test world. The runner is a test double."""

from __future__ import annotations

from collections.abc import Callable

from intergrax.queueing.providers.document_store.colocated_worker import DocumentStoreTaskWorker

from agents.scenario_factory.deployment import (
    ComposedScenario,
    IncidentRecord,
    IncidentService,
    RunFollowUp,
    RunResult,
    StartJob,
    StartJobHandler,
    StartLedger,
    build_start_worker,
)
from agents.scenario_factory.tests.deployment.support import DEPLOYMENT, PERSON, World
from agents.scenario_factory.tests.persistence.support import SCENARIO, SCOPE

TARGET = (SCOPE, SCENARIO, DEPLOYMENT)


class Runner:
    def __init__(self) -> None:
        self.runs: list[tuple[str, str]] = []
        self.completed = True
        self.during: Callable[[], None] | None = None

    def run(self, composed: ComposedScenario, job: StartJob, *, tenant_id: str) -> RunResult:
        self.runs.append((composed.package.package_version, job.start))
        if self.during is not None:
            self.during()
        return RunResult(completed=self.completed)


def start_handler(world: World, runner: Runner, follow_up: RunFollowUp | None = None) -> StartJobHandler:
    return StartJobHandler(
        records=world.backend.records,
        gate=world.gate,
        board=world.board,
        ledger=StartLedger(world.documents),
        composer=world.composer,
        runner=runner,
        clock=world.clock,
        follow_up=follow_up,
    )


def worker(world: World, runner: Runner, follow_up: RunFollowUp | None = None) -> DocumentStoreTaskWorker:
    handler = start_handler(world, runner, follow_up)
    return build_start_worker(world.queue, handler, document_store=world.documents)


def incidents(world: World) -> IncidentService:
    return IncidentService(records=world.backend.records, board=world.board, clock=world.clock)


def suspend(world: World, cause: str = "wrong-results") -> IncidentRecord:
    return incidents(world).suspend(*TARGET, cause_code=cause, suspended_by=PERSON)


def resume(world: World) -> IncidentRecord:
    return incidents(world).resume(*TARGET, resumed_by=PERSON, reason_code="cause-fixed")
