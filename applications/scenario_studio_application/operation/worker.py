# © Artur Czarnecki. All rights reserved.

"""The start worker and the diagnosis schedules of the host, as one supervised loop.

One cycle settles jobs whose worker died, ticks every scheduled deployment of the named workspaces
and runs the queued starts. The ledger claims one start per occurrence and the queue claims every job
under a lease, so two hosts over one data directory and one document store start nothing twice.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from agents.scenario_factory.blueprint import ScenarioApprovalService
from agents.scenario_factory.contracts import PrincipalRef
from agents.scenario_factory.deployment import (
    AdmissionDecisionSource,
    AdmissionGate,
    ComposedScenario,
    DeploymentRefused,
    DeploymentService,
    DeploymentStarter,
    IncidentService,
    PackageRoots,
    ScenarioComposer,
    ScenarioRunner,
    ScenarioRuntimeBuilder,
    StartJob,
    StartJobHandler,
    StartLedger,
    SuspensionBoard,
    build_start_worker,
)
from agents.scenario_factory.deployment.starter import START_TASK_NAME
from agents.scenario_factory.discovery.finding_service import DiagnosticFindingService
from agents.scenario_factory.execution import MeasurementShaSource, SandboxRunRecorder
from agents.scenario_factory.execution.recorded import RecordedSandboxRuns
from agents.scenario_factory.intake.masking import masked_logger
from agents.scenario_factory.measurement.service import LaunchGate
from agents.scenario_factory.persistence import SfxArtifactStore, SfxScope
from agents.scenario_factory.persistence.scope import DIAGNOSIS_SCHEDULE_KIND
from agents.scenario_factory.portfolio import PortfolioService
from agents.scenario_factory.scheduling import DiagnosisCompletion, DiagnosisScheduleService, diagnosis_starter
from agents.scenario_factory.services.case_inputs import ReleasedFixtures
from intergrax.collaborative_work.content_storage import ArtifactContentStore
from intergrax.integrations.contracts.document_store import ConditionalDocumentStore
from intergrax.queueing.providers.document_store.colocated_worker import DocumentStoreTaskWorker
from intergrax.queueing.providers.document_store.document_store_task_queue import DocumentStoreTaskQueue
from intergrax.runtime.tools.sqlite_idempotency_store import SQLiteIdempotencyStore

from scenario_studio_application.host.deployment_runtime import PlatformScenarioRunner, ScenarioWork
from scenario_studio_application.host.scheduled_run import ScheduledRunRecording
from scenario_studio_application.operation.queue_store import PrefixedDocumentStore

_LOGGER = masked_logger(__name__)

WORKER_PRINCIPAL_ID = "scenario-studio-diagnosis-worker"
CLAIMS_DB = "worker_claims.sqlite"
RUNTIME_DIR = "deployments"
_QUEUE_PREFIX = "sfx.start-jobs:"
_NOT_SCHEDULED = "sfx.deployment.trigger_not_planned"


@dataclass(frozen=True)
class ScenarioHosting:
    """What runs deployed scenarios. The delivered host composes only the LAB one (``lab_hosting``).

    Production composition waits for OD-P-05.
    """

    decisions: AdmissionDecisionSource
    packages: PackageRoots
    builder: ScenarioRuntimeBuilder
    work: Callable[[ComposedScenario, StartJob], ScenarioWork]
    #: How a composed scenario runs; ``None`` runs it as a platform scenario runtime of this process.
    runner: Callable[[Callable[[ComposedScenario, StartJob], ScenarioWork], ScheduledRunRecording], ScenarioRunner] | (
        None
    ) = None
    #: What logs and readiness say about the decisions of this hosting.
    note: str | None = None


@dataclass(frozen=True, slots=True)
class CycleReport:
    started: int = 0
    handled: int = 0
    #: Codes of the refusals of this cycle; they hold no content.
    refused: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScheduleWorker:
    tenant_id: str
    workspaces: tuple[str, ...]
    records: SfxArtifactStore
    starter: DeploymentStarter
    handler: StartJobHandler
    queue: DocumentStoreTaskQueue
    consumer: DocumentStoreTaskWorker
    #: Filled by the handler while a job runs; taken by the cycle that ran it.
    job_refusals: list[str] = field(default_factory=list)
    #: The deploying side of the same gate, board and composer the starts use.
    deployments: DeploymentService | None = None

    def cycle(self, stopping: Callable[[], bool] = lambda: False) -> CycleReport:
        for handle, request in self.queue.recover_interrupted_running():
            if request.task_name == START_TASK_NAME:
                _LOGGER.warning("scenario studio worker: interrupted start %s", handle.task_id)
                self.handler.interrupted(handle, request)
        started = 0
        refused: list[str] = []
        for workspace_id in self.workspaces:
            scope = SfxScope(self.tenant_id, workspace_id)
            for scenario_id, deployment_id in self._scheduled(scope):
                if stopping():
                    break
                try:
                    result = self.starter.tick(scope, scenario_id, deployment_id)
                except DeploymentRefused as exc:
                    if exc.code != _NOT_SCHEDULED:
                        refused.append(exc.code)
                    continue
                started += len(result.started)
                refused.extend(self._codes(scope, scenario_id, deployment_id, result.refused))
                if result.clock_went_back:
                    refused.append("sfx.deployment.clock_went_back")
        handled = 0
        self.job_refusals.clear()
        # One job at a time, so a stop waits for the run in progress only.
        while not stopping():
            taken = self.consumer.drain_once()
            if not taken:
                break
            handled += taken
        refused.extend(self.job_refusals)
        if refused:
            _LOGGER.warning("scenario studio worker: starts refused: %s", ", ".join(sorted(set(refused))))
        return CycleReport(started, handled, tuple(refused))

    def _codes(self, scope: SfxScope, scenario_id: str, deployment_id: str, keys: tuple[str, ...]) -> Sequence[str]:
        """The cause of each refused occurrence, as the ledger recorded it."""
        if not keys:
            return ()
        recorded = self.starter.anomalies(scope, scenario_id, deployment_id)
        return sorted({str(row["detail"]) for row in recorded if row["kind"] == "REFUSED_START" and row["key"] in keys})

    def _scheduled(self, scope: SfxScope) -> Sequence[tuple[str, str]]:
        found = []
        for artifact_id in self.records.workspace_artifact_ids(scope):
            parts = artifact_id.split(":")
            if len(parts) == 4 and parts[2] == DIAGNOSIS_SCHEDULE_KIND:
                found.append((parts[1], parts[3]))
        return found


def build_schedule_worker(
    hosting: ScenarioHosting,
    *,
    tenant_id: str,
    workspaces: Sequence[str],
    records: SfxArtifactStore,
    approvals: ScenarioApprovalService,
    content: ArtifactContentStore,
    documents: ConditionalDocumentStore,
    measurement: MeasurementShaSource,
    data_dir: Path,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> ScheduleWorker:
    principal = PrincipalRef(principal_id=WORKER_PRINCIPAL_ID, actor_kind="SYSTEM")
    gate = AdmissionGate(source=hosting.decisions, test_tenant_id=tenant_id)
    board = SuspensionBoard(documents)
    queue = DocumentStoreTaskQueue(
        PrefixedDocumentStore(documents, _QUEUE_PREFIX),
        idempotency_store=SQLiteIdempotencyStore(str(data_dir / CLAIMS_DB)),
    )
    schedules = DiagnosisScheduleService(
        records=records, approvals=approvals, incidents=IncidentService(records=records, board=board, clock=clock)
    )
    starter = diagnosis_starter(
        schedules=schedules,
        records=records,
        gate=gate,
        store=documents,
        queue=queue,
        board=board,
        clock=clock,
    )
    recording = ScheduledRunRecording(
        records, SandboxRunRecorder(records=records, clock=clock, source=measurement, recorded_by=principal)
    )
    completion = DiagnosisCompletion(
        runs=RecordedSandboxRuns(records),
        portfolio=PortfolioService(
            records=records,
            findings=DiagnosticFindingService(records=records, inputs=ReleasedFixtures(records, content)),
            approvals=approvals,
        ),
        admitted_by=principal,
        clock=clock,
    )
    job_refusals: list[str] = []
    composer = ScenarioComposer(
        packages=hosting.packages,
        builder=hosting.builder,
        storage_root=data_dir / RUNTIME_DIR,
        document_store=lambda _tenant: documents,
    )
    deployments = DeploymentService(
        records=records,
        gate=gate,
        composer=composer,
        board=board,
        launch_gate=LaunchGate(records=records, approvals=approvals),
        clock=clock,
    )
    handler = StartJobHandler(
        records=records,
        gate=gate,
        board=board,
        ledger=StartLedger(documents),
        composer=composer,
        runner=(
            PlatformScenarioRunner(hosting.work, recording)
            if hosting.runner is None
            else hosting.runner(hosting.work, recording)
        ),
        clock=clock,
        follow_up=completion,
        on_refused=job_refusals.append,
    )
    consumer = build_start_worker(queue, handler, document_store=documents)
    return ScheduleWorker(
        tenant_id, tuple(sorted(workspaces)), records, starter, handler, queue, consumer, job_refusals, deployments
    )


@dataclass
class WorkerState:
    """What health states about the loop; ``missing`` says why no loop runs."""

    missing: tuple[str, ...] = ()
    running: bool = False
    last_cycle_at: datetime | None = None
    #: Class name of the fault of the last cycle; ``None`` when it completed.
    fault: str | None = None
    refused: tuple[str, ...] = field(default_factory=tuple)
    #: The event start of the scheduled diagnoses the loop runs; ``None`` while no loop runs them.
    starter: DeploymentStarter | None = None
    #: Deploying through the doors; ``None`` while the host composes no scenario hosting.
    deployments: DeploymentService | None = None


class SupervisedLoop:
    """Runs ``worker.cycle`` until stopped; a failed cycle is recorded and the next one still runs."""

    def __init__(self, worker: ScheduleWorker, *, interval_seconds: float, state: WorkerState) -> None:
        self._worker = worker
        self._interval = interval_seconds
        self._state = state
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.alive:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="scenario-studio-worker", daemon=True)
        self._state.running = True
        self._thread.start()

    def stop(self, *, timeout_seconds: float = 60.0) -> bool:
        """No further job is claimed; True when the loop has ended."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout_seconds)
        ended = not self.alive
        self._state.running = not ended
        return ended

    def _run(self) -> None:
        # The executor hands a fault back as a value, so no fault ends the loop unseen.
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="scenario-studio-cycle") as pool:
            while not self._stop.is_set():
                cycle = pool.submit(self._worker.cycle, self._stop.is_set)
                fault = cycle.exception()
                if fault is None:
                    report = cycle.result()
                    self._state.refused = report.refused
                    self._state.fault = None
                else:
                    self._state.fault = type(fault).__name__
                    _LOGGER.error("scenario studio worker cycle failed: %s", type(fault).__name__)
                self._state.last_cycle_at = datetime.now(UTC)
                self._stop.wait(self._interval)
