# © Artur Czarnecki. All rights reserved.

"""Engineering jobs (SFX-CON-15) over the platform owners; no queue or state machine of its own.

* Collaborative Work: the job record versions, the ``Assignment`` and the execution link.
* ``DocumentStoreTaskQueue``: idempotent enqueue, fenced claim, retry budget and dead letter.
* Long-running checkpoints: what is known about the effect of the handoff.

An effect is never repeated blindly. ``DETERMINISTIC_SCAFFOLD`` is replay safe (same blueprint,
same tree, different content is never overwritten), so an interrupted delivery is run again. Any
other mode is not: once the port was called and no result is known, the job fails as uncertain.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from intergrax.collaborative_work.repository import (
    AssignmentAlreadyExists,
    AssignmentRepository,
    AssignmentRevisionConflict,
    AssignmentScopeKey,
    CreateAssignmentCommand,
    CreateWorkItemExecutionLinkCommand,
    UpdateAssignmentCommand,
    WorkItemExecutionLinkAlreadyExists,
    WorkItemExecutionLinkRepository,
)
from intergrax.contracts.collaborative_work import AssignmentState
from intergrax.contracts.execution_provenance import ExecutionProvenanceRef
from intergrax.contracts.lease_claim import LeaseOwnership, StaleClaimError
from intergrax.integrations.contracts.document_store import ConditionalDocumentStore
from intergrax.queueing.contracts.task_queue import (
    TaskHandle,
    TaskRequest,
    TaskStatus,
    is_terminal_task_status,
)
from intergrax.queueing.providers.document_store.document_store_task_queue import (
    DocumentStoreTaskQueue,
    TaskRowClaimContext,
)
from intergrax.queueing.worker.retry_policy import RetryPolicy

from agents.scenario_factory.canonical import canonical_json_bytes
from agents.scenario_factory.contracts import (
    ArtifactVersionRef,
    EngineeringHandoffRequest,
    EngineeringJobFailure,
    EngineeringJobOutput,
    EngineeringJobRecord,
    PrincipalRef,
    ScenarioBlueprint,
    SefJobRef,
    TaskCheckpointRef,
)
from agents.scenario_factory.engineering import (
    EngineeringHandoffError,
    EngineeringHandoffPort,
    EngineeringHandoffResult,
)
from agents.scenario_factory.persistence import (
    ScenarioCheckpointStore,
    SfxArtifactStore,
    SfxConflict,
    SfxIntegrityError,
    SfxNotFound,
    SfxScope,
    sfx_artifact_id,
)
from agents.scenario_factory.persistence.scope import ENGINEERING_JOB_KIND

from .errors import ATTEMPT_FAILED, DEAD_LETTER_PREFIX, EFFECT_UNCERTAIN, SfxJobConfigurationError
from .lease import LeaseKeeper
from .progress import JobCheckpoint, JobProgress, read_progress, save_progress

JOB_KIND = ENGINEERING_JOB_KIND
JOB_TASK_NAME = "sfx.engineering.job"

_TERMINAL_JOB_STATES = frozenset({"SUCCEEDED", "FAILED", "DEAD_LETTERED"})
_REPLAY_SAFE_MODES = frozenset({"DETERMINISTIC_SCAFFOLD"})

JobState = Literal["QUEUED", "RUNNING", "WAITING", "SUCCEEDED", "FAILED", "DEAD_LETTERED"]


def _port_failure(error: Exception, outcome: str) -> str:
    """The only text of a port failure that is stored: its type and a fixed sentence."""
    return f"{type(error).__name__[:200]}: {outcome}; the port's text is not recorded"


class EngineeringJobService:
    """Submit and drive engineering jobs; every call is scoped to one tenant and workspace."""

    def __init__(
        self,
        *,
        records: SfxArtifactStore,
        checkpoints: ScenarioCheckpointStore,
        queue: DocumentStoreTaskQueue,
        assignments: AssignmentRepository,
        execution_links: WorkItemExecutionLinkRepository,
        port: EngineeringHandoffPort,
        retry_policy: RetryPolicy,
        lease_seconds: int = 900,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        if not isinstance(queue.document_store, ConditionalDocumentStore):
            raise SfxJobConfigurationError("the job queue needs a compare-and-set document store")
        retry_policy.validate()
        self._records = records
        self._checkpoints = checkpoints
        self._queue = queue
        self._assignments = assignments
        self._links = execution_links
        self._port = port
        self._retry_policy = retry_policy
        self._lease_seconds = lease_seconds
        self._clock = clock

    # Assignment.

    def submit(
        self,
        scope: SfxScope,
        *,
        scenario_id: str,
        handoff_request_ref: ArtifactVersionRef,
        submitted_by: PrincipalRef,
        assignee_principal_id: str,
    ) -> EngineeringJobRecord:
        """Assign a persisted handoff request to its one job; a repeated call returns that job."""
        request = self._load_request(scope, scenario_id, handoff_request_ref)
        job_id = self._request_job_id(handoff_request_ref)
        existing = self._head(scope, scenario_id, job_id)
        if existing is not None:
            if existing.handoff_request_ref != handoff_request_ref:
                raise SfxIntegrityError("the job belongs to another handoff request")
            if existing.job_state not in _TERMINAL_JOB_STATES:
                self._enqueue(scope, existing)
            return existing
        assignment_id = f"sfx:{job_id}"
        self._assign(scope, request, assignment_id, submitted_by, assignee_principal_id)
        record = EngineeringJobRecord.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=request.work_item_id,
            scenario_id=scenario_id,
            artifact_id=sfx_artifact_id(scenario_id, JOB_KIND, job_id),
            version=1,
            created_at=self._clock(),
            created_by=submitted_by,
            handoff_request_ref=handoff_request_ref,
            mode=request.mode,
            job_state="QUEUED",
            assignment_id=assignment_id,
            execution_link_id=None,
            task_checkpoint_ref=None,
            sef_job_ref=None,
            attempt=1,
            max_attempts=self._retry_policy.max_retries + 1,
            output=None,
            failure=None,
        )
        try:
            self._records.append_envelope(scope, record)
        except SfxConflict:
            record = self._require(scope, scenario_id, job_id)
        self._enqueue(scope, record)
        return record

    def find(
        self, scope: SfxScope, scenario_id: str, handoff_request_ref: ArtifactVersionRef
    ) -> EngineeringJobRecord | None:
        """The one job of this handoff request, if it has one."""
        return self._head(scope, scenario_id, self._request_job_id(handoff_request_ref))

    def record_delivery(
        self,
        scope: SfxScope,
        *,
        scenario_id: str,
        handoff_request_ref: ArtifactVersionRef,
        sef_job_ref: SefJobRef,
        output: EngineeringJobOutput | None,
        recorded_by: PrincipalRef,
        assignee_principal_id: str,
    ) -> EngineeringJobRecord:
        """Record the finished job of an external build; ``output`` is ``None`` for a failed delivery.

        Nothing is queued or executed. A recorded result is final and is returned unchanged.
        """
        request = self._load_request(scope, scenario_id, handoff_request_ref)
        job_id = self._request_job_id(handoff_request_ref)
        existing = self._head(scope, scenario_id, job_id)
        if existing is not None:
            if existing.handoff_request_ref != handoff_request_ref or existing.job_state not in _TERMINAL_JOB_STATES:
                raise SfxConflict("another job is open for this handoff request")
            self._complete_assignment(scope, existing)
            return existing
        assignment_id = f"sfx:{job_id}"
        self._assign(scope, request, assignment_id, recorded_by, assignee_principal_id)
        failure = None
        if output is None:
            failure = EngineeringJobFailure(code="sfx.job.delivery_failed", message="SEF-X reports a failed delivery")
        record = EngineeringJobRecord.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=request.work_item_id,
            scenario_id=scenario_id,
            artifact_id=sfx_artifact_id(scenario_id, JOB_KIND, job_id),
            version=1,
            created_at=self._clock(),
            created_by=recorded_by,
            handoff_request_ref=handoff_request_ref,
            mode=request.mode,
            job_state="FAILED" if output is None else "SUCCEEDED",
            assignment_id=assignment_id,
            execution_link_id=None,
            task_checkpoint_ref=None,
            sef_job_ref=sef_job_ref,
            attempt=1,
            max_attempts=1,
            output=output,
            failure=failure,
        )
        try:
            self._records.append_envelope(scope, record)
        except SfxConflict:
            return self._require(scope, scenario_id, job_id)
        self._complete_assignment(scope, record)
        return record

    @staticmethod
    def _request_job_id(handoff_request_ref: ArtifactVersionRef) -> str:
        return f"job-{handoff_request_ref.canonical_digest.removeprefix('sha256:')}"

    def job(self, scope: SfxScope, scenario_id: str, job_id: str) -> EngineeringJobRecord:
        """Current record; ``SfxNotFound`` for a job of another tenant or workspace."""
        return self._require(scope, scenario_id, job_id)

    # Execution.

    def run(
        self,
        scope: SfxScope,
        *,
        scenario_id: str,
        job_id: str,
        worker: PrincipalRef,
        workspace_root: Path,
        execution: ExecutionProvenanceRef | None = None,
    ) -> EngineeringJobRecord:
        """Deliver the job once, or return its current record when there is nothing to do.

        Nothing is done for a finished or waiting job, a job another worker holds, or a job whose
        retry back-off has not passed. An error that is not a refusal of the port and not a lost
        claim is recorded as a failed attempt.
        """
        record = self._require(scope, scenario_id, job_id)
        if record.job_state in _TERMINAL_JOB_STATES or record.job_state == "WAITING":
            self._complete_assignment(scope, record)
            return record
        request = self._load_request(scope, scenario_id, record.handoff_request_ref)
        blueprint = self._load_blueprint(scope, scenario_id, request)
        handle = self._enqueue(scope, record)
        self._recover(handle, record)
        known = read_progress(self._checkpoints, scope, job_id)
        if known.progress is not None and known.progress.phase != "STARTED":
            self._settle_known(handle, known.progress, worker)
            return self._write_outcome(scope, record, known, worker)
        if is_terminal_task_status(self._queue.get_status(handle)):
            return self._write_queue_terminal(scope, record, handle, known, worker)
        claim = self._queue.claim_task_for_wake(handle, claim_context=self._claim_context(worker))
        if claim is None:
            return self._require(scope, scenario_id, job_id)

        # Re-read under the claim: the previous holder may have written since the first read.
        known = read_progress(self._checkpoints, scope, job_id)
        if known.progress is not None and known.progress.phase != "STARTED":
            self._settle(handle, known.progress, claim.presented_claim)
            return self._write_outcome(scope, record, known, worker)
        if known.progress is not None and record.mode not in _REPLAY_SAFE_MODES:
            return self._finish(
                scope,
                record,
                handle,
                claim.presented_claim,
                known,
                self._uncertain(known.progress.attempt, "an earlier delivery called the handoff"),
                worker,
            )

        attempt = 1 if known.progress is None else known.progress.attempt + 1
        try:
            known = save_progress(
                self._checkpoints,
                scope,
                job_id,
                JobProgress(phase="STARTED", attempt=attempt),
                previous=known,
                at=self._clock(),
            )
        except SfxConflict:
            return self._require(scope, scenario_id, job_id)
        link_id = self._link(scope, record, execution)
        record = self._write(
            scope,
            record,
            worker,
            job_state="RUNNING",
            attempt=attempt,
            execution_link_id=link_id,
            task_checkpoint_ref=self._checkpoint_ref(record, known),
            failure=None,
        )

        lease = LeaseKeeper(self._queue, handle, claim.presented_claim, lease_seconds=self._lease_seconds)
        try:
            with lease:
                result = self._port.hand_off(
                    tenant_id=scope.tenant_id,
                    request=request,
                    blueprint=blueprint,
                    workspace_root=workspace_root,
                )
        except EngineeringHandoffError as refusal:
            # The port is injected and its text may quote a provider or the caller: never persisted.
            message = _port_failure(refusal, "the handoff was refused")
            outcome = JobProgress(
                phase="REFUSED",
                attempt=attempt,
                failure=EngineeringJobFailure(code=refusal.code, message=message),
            )
        except Exception as error:  # an unknown failure of the port: the effect may or may not exist
            message = _port_failure(error, "the handoff failed")
            if record.mode in _REPLAY_SAFE_MODES:
                return self._retry(scope, record, handle, lease.claim, message, worker)
            outcome = self._uncertain(attempt, message)
        else:
            outcome = self._outcome_of(result, record, attempt)
        return self._finish(scope, record, handle, lease.claim, known, outcome, worker)

    # Outcomes.

    def _outcome_of(self, result: EngineeringHandoffResult, record: EngineeringJobRecord, attempt: int) -> JobProgress:
        if result.handoff_request_ref != record.handoff_request_ref or result.mode != record.mode:
            return self._uncertain(attempt, "the handoff answered for another request or mode")
        sef_job_ref = None if record.mode in _REPLAY_SAFE_MODES else result.sef_job_ref
        if result.output is None and sef_job_ref is None:
            return self._uncertain(attempt, "the handoff returned neither an output nor an engineering job")
        return JobProgress(phase="DONE", attempt=attempt, output=result.output, sef_job_ref=sef_job_ref)

    @staticmethod
    def _uncertain(attempt: int, message: str) -> JobProgress:
        return JobProgress(
            phase="UNCERTAIN",
            attempt=attempt,
            failure=EngineeringJobFailure(code=EFFECT_UNCERTAIN, message=message[:2000]),
        )

    def _finish(
        self,
        scope: SfxScope,
        record: EngineeringJobRecord,
        handle: TaskHandle,
        claim: LeaseOwnership,
        known: JobCheckpoint,
        outcome: JobProgress,
        worker: PrincipalRef,
    ) -> EngineeringJobRecord:
        """Checkpoint the outcome first (it fences a stale worker), then settle and record it."""
        job_id = self._job_id(record)
        try:
            saved = save_progress(self._checkpoints, scope, job_id, outcome, previous=known, at=self._clock())
        except SfxConflict:
            return self._require(scope, record.scenario_id, job_id)
        self._settle(handle, outcome, claim)
        return self._write_outcome(scope, record, saved, worker)

    def _retry(
        self,
        scope: SfxScope,
        record: EngineeringJobRecord,
        handle: TaskHandle,
        claim: LeaseOwnership,
        message: str,
        worker: PrincipalRef,
    ) -> EngineeringJobRecord:
        try:
            status = self._queue.retry_or_dead_letter(
                handle,
                error_message=message,
                retry_policy=replace(self._retry_policy, max_retries=record.max_attempts - 1),
                presented_claim=claim,
            )
        except StaleClaimError:
            return self._require(scope, record.scenario_id, self._job_id(record))
        if status is TaskStatus.DEAD_LETTERED:
            return self._write_queue_terminal(
                scope, record, handle, read_progress(self._checkpoints, scope, self._job_id(record)), worker
            )
        return self._write(
            scope,
            record,
            worker,
            job_state="QUEUED",
            failure=EngineeringJobFailure(code=ATTEMPT_FAILED, message=message),
        )

    def _write_outcome(
        self,
        scope: SfxScope,
        record: EngineeringJobRecord,
        known: JobCheckpoint,
        worker: PrincipalRef,
    ) -> EngineeringJobRecord:
        progress = known.progress
        if progress is None:
            raise SfxIntegrityError("a finished job has no progress checkpoint")
        state: JobState = "FAILED"
        if progress.phase == "DONE":
            state = "SUCCEEDED" if progress.output is not None else "WAITING"
        return self._write(
            scope,
            record,
            worker,
            job_state=state,
            attempt=progress.attempt,
            output=progress.output,
            sef_job_ref=progress.sef_job_ref,
            failure=progress.failure,
            task_checkpoint_ref=self._checkpoint_ref(record, known),
        )

    def _write_queue_terminal(
        self,
        scope: SfxScope,
        record: EngineeringJobRecord,
        handle: TaskHandle,
        known: JobCheckpoint,
        worker: PrincipalRef,
    ) -> EngineeringJobRecord:
        """The queue ended the task and no result is known: never a success."""
        result = self._queue.get_result(handle)
        if result is None:
            return self._require(scope, record.scenario_id, self._job_id(record))
        dead = result.dead_letter
        if result.status is TaskStatus.DEAD_LETTERED and dead is not None:
            state: JobState = "DEAD_LETTERED"
            code = DEAD_LETTER_PREFIX + dead.reason.value
        else:
            state, code = "FAILED", EFFECT_UNCERTAIN
        return self._write(
            scope,
            record,
            worker,
            job_state=state,
            attempt=min(max(result.attempts, 1), record.max_attempts),
            task_checkpoint_ref=self._checkpoint_ref(record, known),
            failure=EngineeringJobFailure(
                code=code, message=(result.error_message or "the delivery ended without a result")[:2000]
            ),
        )

    # Queue.

    def _enqueue(self, scope: SfxScope, record: EngineeringJobRecord) -> TaskHandle:
        """Idempotent: one key, one task row, whoever calls."""
        job_id = self._job_id(record)
        return self._queue.enqueue(
            TaskRequest(
                tenant_id=scope.tenant_id,
                run_id=job_id,
                task_name=JOB_TASK_NAME,
                payload=canonical_json_bytes(
                    {"workspace_id": scope.workspace_id, "scenario_id": record.scenario_id, "job_id": job_id}
                ),
                idempotency_key=f"{JOB_TASK_NAME}:{len(scope.workspace_id)}:{scope.workspace_id}:{job_id}",
            )
        )

    def _claim_context(self, worker: PrincipalRef) -> TaskRowClaimContext:
        return TaskRowClaimContext(owner_id=worker.principal_id, lease_seconds=self._lease_seconds)

    def _recover(self, handle: TaskHandle, record: EngineeringJobRecord) -> None:
        """Settle a delivery whose lease ran out against the retry budget; a live one is left alone."""
        if self._queue.get_status(handle) is TaskStatus.RUNNING:
            self._queue.recover_interrupted_wake(
                handle,
                error_message="the delivery was interrupted",
                max_retries=record.max_attempts - 1,
            )

    def _settle(self, handle: TaskHandle, outcome: JobProgress, claim: LeaseOwnership) -> None:
        """Close the queue task. A lost claim is ignored: the checkpoint already holds the outcome."""
        with suppress(StaleClaimError):
            if outcome.failure is None:
                self._queue.mark_succeeded(handle, presented_claim=claim)
            else:
                self._queue.mark_failed(handle, error_message=outcome.failure.message, presented_claim=claim)

    def _settle_known(self, handle: TaskHandle, progress: JobProgress, worker: PrincipalRef) -> None:
        claim = self._queue.claim_task_for_wake(handle, claim_context=self._claim_context(worker))
        if claim is not None:
            self._settle(handle, progress, claim.presented_claim)

    # Records.

    def _head(self, scope: SfxScope, scenario_id: str, job_id: str) -> EngineeringJobRecord | None:
        return self._records.current(scope, sfx_artifact_id(scenario_id, JOB_KIND, job_id), EngineeringJobRecord)

    def _require(self, scope: SfxScope, scenario_id: str, job_id: str) -> EngineeringJobRecord:
        record = self._head(scope, scenario_id, job_id)
        if record is None:
            raise SfxNotFound("the engineering job does not exist in the caller scope")
        return record

    @staticmethod
    def _job_id(record: EngineeringJobRecord) -> str:
        return record.artifact_id.rsplit(":", 1)[1]

    def _write(
        self,
        scope: SfxScope,
        record: EngineeringJobRecord,
        worker: PrincipalRef,
        **changes: Any,
    ) -> EngineeringJobRecord:
        """Append the next version; a finished job is never rewritten and a lost race is re-read."""
        job_id = self._job_id(record)
        head = self._require(scope, record.scenario_id, job_id)
        if head.job_state in _TERMINAL_JOB_STATES:
            return head
        fields = head.model_dump(exclude={"canonical_digest"})
        fields.update(
            changes,
            version=head.version + 1,
            created_at=max(self._clock(), datetime.fromisoformat(head.created_at)),
            created_by=worker,
        )
        updated = EngineeringJobRecord.sealed(**fields)
        try:
            self._records.append_envelope(scope, updated)
        except SfxConflict:
            return self._require(scope, record.scenario_id, job_id)
        self._complete_assignment(scope, updated)
        return updated

    def _load_request(self, scope: SfxScope, scenario_id: str, ref: ArtifactVersionRef) -> EngineeringHandoffRequest:
        self._records.require_reference(scope, scenario_id, ref)
        request = self._records.get(scope, ref.artifact_id, ref.version, EngineeringHandoffRequest)
        if request is None:
            raise SfxNotFound("the handoff request does not exist in the caller scope")
        return request

    def _load_blueprint(
        self, scope: SfxScope, scenario_id: str, request: EngineeringHandoffRequest
    ) -> ScenarioBlueprint:
        ref = request.blueprint_ref
        self._records.require_reference(scope, scenario_id, ref)
        blueprint = self._records.get(scope, ref.artifact_id, ref.version, ScenarioBlueprint)
        if blueprint is None:
            raise SfxNotFound("the blueprint does not exist in the caller scope")
        return blueprint

    def _assign(
        self,
        scope: SfxScope,
        request: EngineeringHandoffRequest,
        assignment_id: str,
        submitted_by: PrincipalRef,
        assignee_principal_id: str,
    ) -> None:
        at = self._clock()
        # An existing assignment is the one of this job: its id is derived from the request digest.
        with suppress(AssignmentAlreadyExists):
            self._assignments.create(
                CreateAssignmentCommand(
                    tenant_id=scope.tenant_id,
                    workspace_id=scope.workspace_id,
                    assignment_id=assignment_id,
                    work_item_id=request.work_item_id,
                    principal_id=assignee_principal_id,
                    created_by_principal_id=submitted_by.principal_id,
                    created_at=at,
                    updated_at=at,
                )
            )

    def _complete_assignment(self, scope: SfxScope, record: EngineeringJobRecord) -> None:
        """A succeeded job completes its assignment; repeated by any later call after a crash."""
        if record.job_state != "SUCCEEDED" or record.assignment_id is None:
            return
        assignment = self._assignments.get(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            assignment_id=record.assignment_id,
        )
        if assignment is None or assignment.state is not AssignmentState.ACTIVE:
            return
        with suppress(AssignmentRevisionConflict):  # another worker settled it first
            self._assignments.update(
                UpdateAssignmentCommand(
                    scope=AssignmentScopeKey(
                        tenant_id=scope.tenant_id,
                        workspace_id=scope.workspace_id,
                        assignment_id=record.assignment_id,
                    ),
                    expected_revision=assignment.revision,
                    state=AssignmentState.COMPLETED,
                    updated_at=self._clock(),
                )
            )

    def _link(
        self, scope: SfxScope, record: EngineeringJobRecord, execution: ExecutionProvenanceRef | None
    ) -> str | None:
        """Link the work item to the caller's Unified Execution; identities are never minted here."""
        if execution is None:
            return record.execution_link_id
        link_id = f"sfx:{self._job_id(record)}:{execution.execution_id}"
        with suppress(WorkItemExecutionLinkAlreadyExists):
            self._links.create(
                CreateWorkItemExecutionLinkCommand(
                    tenant_id=scope.tenant_id,
                    workspace_id=scope.workspace_id,
                    execution_link_id=link_id,
                    work_item_id=record.work_item_id,
                    execution=execution,
                    linked_at=self._clock(),
                )
            )
        return link_id

    @staticmethod
    def _checkpoint_ref(record: EngineeringJobRecord, known: JobCheckpoint) -> TaskCheckpointRef | None:
        """CON-15 carries a checkpoint reference for scaffold jobs only."""
        checkpoint = known.checkpoint
        if record.mode != "DETERMINISTIC_SCAFFOLD" or checkpoint is None or checkpoint.revision is None:
            return None
        return TaskCheckpointRef(
            task_id=checkpoint.task_id,
            checkpoint_id=checkpoint.checkpoint_id,
            revision=checkpoint.revision,
        )
