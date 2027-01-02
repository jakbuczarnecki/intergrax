# © Artur Czarnecki. All rights reserved.

"""The consumer of start jobs on the platform ``DocumentStoreTaskWorker`` (SFP-S11-02).

One job gives one run of the version it was admitted for. The run is claimed in the journal before
anything is done, and the suspension and the admission decision are read again directly before it. A
job lost to a crash is not run afterwards: its run is recorded as ``NOT_RUN`` or ``OUTCOME_UNKNOWN``.
A completed scheduled diagnosis is admitted to the portfolio from its run row (``follow_up``).
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from intergrax.integrations.contracts.document_store import DocumentStore
from intergrax.queueing.contracts.task_queue import TaskHandle, TaskRequest
from intergrax.queueing.providers.document_store.colocated_worker import DocumentStoreTaskWorker
from intergrax.queueing.providers.document_store.document_store_task_queue import DocumentStoreTaskQueue
from intergrax.queueing.worker.registry import (
    TaskExecutionRegistry,
    mark_background_task_without_external_side_effects,
)
from intergrax.runtime.background_execution.admission_wiring import (
    wire_background_execution_admission_dependencies,
)
from intergrax.runtime.background_execution.bootstrap import BackgroundExecutionIdentity
from intergrax.runtime.observability.document_store_causal_evidence_persistence import (
    wire_causal_evidence_persistence,
)
from intergrax.tools.execution_models import ToolExecutionResult
from pydantic import BaseModel, ConfigDict, ValidationError

from ..contracts import Digest, Identifier
from ..persistence.artifacts import SfxArtifactStore
from ..persistence.scope import SfxScope
from .admission import AdmissionGate
from .composition import ComposedScenario, ScenarioComposer
from .contracts import DeploymentRecord
from .errors import DeploymentRefused
from .follow_up import PENDING, RunFollowUp, admit_pending, is_scheduled
from .journal import RunRef, RunState
from .ledger import CLOCK_ROW, StartLedger
from .service import read_deployment
from .starter import START_TASK_NAME, start_partition
from .suspension import SuspensionBoard


class StartJob(BaseModel):
    """The payload of one start job."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    workspace_id: Identifier
    scenario_id: Identifier
    deployment_id: Identifier
    package_checksum: Digest
    start: Identifier


class RunResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    completed: bool
    #: The recorded sandbox run of this start, where the runner records one.
    run_id: Identifier | None = None
    run_digest: Digest | None = None


class ScenarioRunner(Protocol):
    """Runs the composed scenario once. The Tier-3 host implements it; the worker closes the runtime."""

    def run(self, composed: ComposedScenario, job: StartJob, *, tenant_id: str) -> RunResult: ...


@dataclass(frozen=True, slots=True)
class StartJobHandler:
    records: SfxArtifactStore
    gate: AdmissionGate
    board: SuspensionBoard
    ledger: StartLedger
    composer: ScenarioComposer
    runner: ScenarioRunner
    clock: Callable[[], datetime]
    #: Without it a scheduled diagnosis is refused before it runs.
    follow_up: RunFollowUp | None = None
    #: Told the code of each job this handler refused; the queue keeps it to itself.
    on_refused: Callable[[str], None] | None = None

    def __call__(
        self,
        *,
        tenant_id: str,
        run_id: str,
        payload: bytes,
        idempotency_key: str | None,
        execution_identity: BackgroundExecutionIdentity,
    ) -> ToolExecutionResult[BaseModel]:
        try:
            job, run = self._read(tenant_id, payload)
            return self._once(job, run)
        except DeploymentRefused as exc:
            if self.on_refused is not None:
                self.on_refused(exc.code)
            return ToolExecutionResult.fail(exc.code, str(exc))

    def interrupted(self, handle: TaskHandle, request: TaskRequest) -> None:
        """A job the platform found running after a restart: record what is known about its run."""
        if request.task_name != START_TASK_NAME:
            return
        _, run = self._read(request.tenant_id, request.payload)
        journal = self.board.journal
        if not journal.claim_run(run, RunState.NOT_RUN, "sfx.deployment.interrupted_before_run"):
            if journal.run_state(run) is RunState.STARTED:
                journal.finish_run(run, RunState.OUTCOME_UNKNOWN, "sfx.deployment.run_interrupted")
            else:
                self._complete(run)

    def _complete(self, run: RunRef) -> RunResult | None:
        """Admit the recorded run of a completed diagnosis that is still waiting for it."""
        if self.follow_up is None:
            return None
        admitted = admit_pending(self.board.journal, run, self.follow_up)
        return None if admitted is None else RunResult(completed=True, run_id=admitted[0], run_digest=admitted[1])

    def _read(self, tenant_id: str, payload: bytes) -> tuple[StartJob, RunRef]:
        try:
            job = StartJob.model_validate_json(payload)
        except ValidationError as exc:
            raise DeploymentRefused("sfx.deployment.job_invalid", "the payload is not a start job") from exc
        scope = SfxScope(tenant_id, job.workspace_id)
        return job, RunRef(scope, job.scenario_id, job.deployment_id, job.start)

    def _once(self, job: StartJob, run: RunRef) -> ToolExecutionResult[BaseModel]:
        journal = self.board.journal
        if not journal.claim_run(run):
            if journal.run_state(run) is RunState.STARTED:
                journal.finish_run(run, RunState.OUTCOME_UNKNOWN, "sfx.deployment.run_interrupted")
                raise DeploymentRefused(
                    "sfx.deployment.run_outcome_unknown", "an earlier delivery began this run; reconcile it"
                )
            completed = self._complete(run)
            if completed is not None:
                return ToolExecutionResult.ok(completed)
            raise DeploymentRefused("sfx.deployment.already_run", "this start has its run; send a new start")
        scheduled = is_scheduled(self.records, run)
        state, code = RunState.OUTCOME_UNKNOWN, "sfx.deployment.run_interrupted"
        refused_by: str | None = None
        result: dict[str, str | None] = {}
        try:
            if scheduled and self.follow_up is None:
                raise DeploymentRefused(
                    "sfx.diagnosis.completion_required",
                    "a scheduled diagnosis needs a worker that admits its run; compose the follow-up",
                )
            report = self._run(job, run)
            if report.completed:
                state, code = RunState.DONE, None
            else:
                state, code = RunState.FAILED, "sfx.deployment.run_failed"
            result = {"run_id": report.run_id, "run_digest": report.run_digest}
            if scheduled and report.completed:
                result["admission"] = PENDING
        except DeploymentRefused as exc:
            state, code = RunState.REFUSED, exc.code
            refused_by = self.board.holder(run.scope, run.scenario_id, run.deployment_id)
            raise
        finally:
            journal.finish_run(run, state, code, refused_by, result)
        if not report.completed:
            return ToolExecutionResult.fail("sfx.deployment.run_failed", "the scenario did not complete")
        if self.follow_up is not None and scheduled:
            self._complete(run)
            # An earlier run of this deployment whose admission a fault left open is finished here.
            for earlier in journal.pending_admissions(run):
                with suppress(DeploymentRefused):
                    self._complete(earlier)
        return ToolExecutionResult.ok(report)

    def _run(self, job: StartJob, run: RunRef) -> RunResult:
        accepted = self.board.journal.accepted_epoch(run)
        if accepted is None:
            raise DeploymentRefused("sfx.deployment.job_not_accepted", "no start admitted this job")
        record = read_deployment(self.records, run.scope, run.scenario_id, run.deployment_id)
        if record.package.package_checksum != job.package_checksum:
            raise DeploymentRefused(
                "sfx.deployment.job_superseded", "the deployment names another version than this job; start again"
            )
        self._require_allowed(run, record, accepted)
        composed = self.composer.compose(run.scope, record.package, deployment_id=run.deployment_id)
        try:
            # Composition takes time: the stop and the decision are read again at the moment of the run.
            self._require_allowed(run, record, accepted)
            return self.runner.run(composed, job, tenant_id=run.scope.tenant_id)
        finally:
            composed.runtime.close()

    def _require_allowed(self, run: RunRef, record: DeploymentRecord, accepted: int) -> None:
        if self.board.require_active(run.scope, run.scenario_id, run.deployment_id) != accepted:
            raise DeploymentRefused(
                "sfx.suspension.suspended_since_start", "the deployment was suspended after this start; start again"
            )
        self.gate.require(
            record.admission.decision_id,
            tenant_id=run.scope.tenant_id,
            environment_class=record.environment_class,
            package=record.package,
            at=self._now(run.scope, record),
        )

    def _now(self, scope: SfxScope, record: DeploymentRecord) -> datetime:
        """Never earlier than the latest time the starts saw, so a clock set back revives no decision."""
        now = self.clock()
        if now.utcoffset() is None:
            raise DeploymentRefused("sfx.deployment.clock_naive", "the clock has no time zone; hand in a UTC clock")
        seen = self.ledger.read_instant(start_partition(scope, record), CLOCK_ROW)
        return now if seen is None or seen < now else seen


def build_start_worker(
    queue: DocumentStoreTaskQueue,
    handler: StartJobHandler,
    *,
    document_store: DocumentStore,
    poll_interval_seconds: float = 0.25,
) -> DocumentStoreTaskWorker:
    """The platform worker over the start jobs; it takes one job at a time and repeats none."""
    registry = TaskExecutionRegistry()

    # LAB has no effects outside: the platform refuses outbound egress inside the handler.
    def handle(
        *,
        tenant_id: str,
        run_id: str,
        payload: bytes,
        idempotency_key: str | None,
        execution_identity: BackgroundExecutionIdentity,
    ) -> ToolExecutionResult[BaseModel]:
        return handler(
            tenant_id=tenant_id,
            run_id=run_id,
            payload=payload,
            idempotency_key=idempotency_key,
            execution_identity=execution_identity,
        )

    registry.register(START_TASK_NAME, mark_background_task_without_external_side_effects(handle))
    admission = wire_background_execution_admission_dependencies(document_store=document_store)
    return DocumentStoreTaskWorker(
        queue,
        registry,
        poll_interval_seconds=poll_interval_seconds,
        claim_limit=1,
        on_interrupted=handler.interrupted,
        identity_persistence=admission.identity_persistence,
        attempt_lifecycle=admission.attempt_lifecycle,
        execution_terminal=admission.execution_terminal,
        causal_evidence_persistence=wire_causal_evidence_persistence(document_store=document_store),
    )
