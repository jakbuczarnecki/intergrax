# © Artur Czarnecki. All rights reserved.

"""Engineering job lifecycle: no duplicate effect, dead letter, refusal and tenant isolation.

The handoff port is a test double that counts effects; every other owner is the platform
reference or SQLite implementation.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pytest
from intergrax.collaborative_work.in_memory_repository import (
    InMemoryAssignmentRepository,
    InMemoryWorkItemExecutionLinkRepository,
)
from intergrax.contracts.collaborative_work import AssignmentState
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.queueing.providers.document_store.document_store_task_queue import (
    DocumentStoreTaskQueue,
)
from intergrax.queueing.worker.retry_policy import RetryPolicy
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore

from agents.scenario_factory import contracts as c
from agents.scenario_factory.engineering import (
    ApprovalRefused,
    EngineeringHandoffError,
    TenantMismatch,
)
from agents.scenario_factory.jobs import (
    ATTEMPT_FAILED,
    EFFECT_UNCERTAIN,
    EngineeringJobService,
    SfxJobConfigurationError,
)
from agents.scenario_factory.persistence import (
    ScenarioCheckpointStore,
    SfxNotFound,
    SfxScope,
    sfx_artifact_id,
)
from agents.scenario_factory.tests.persistence.support import (
    FOREIGN_SCOPES,
    SCENARIO,
    SCOPE,
    Backend,
    Platform,
    at,
    blueprint,
    open_scenario,
)
from agents.scenario_factory.tests.ref1_fixtures import payloads

WORKER = c.PrincipalRef(principal_id="worker-1", actor_kind="SYSTEM")
OTHER_WORKER = c.PrincipalRef(principal_id="worker-2", actor_kind="SYSTEM")
SUBMITTER = c.PrincipalRef(principal_id="user-1", actor_kind="HUMAN")
Mode = Literal["DETERMINISTIC_SCAFFOLD", "AGENTIC_ENGINEERING"]


class _Crash(BaseException):
    """Test double of a process death: no handler of the service may catch it."""


@dataclass
class _Result:
    handoff_request_ref: c.ArtifactVersionRef
    mode: Mode
    output: c.EngineeringJobOutput | None
    sef_job_ref: c.SefJobRef | None


class _Port:
    """Counts the effects: one per request, however often it is called, plus every call."""

    def __init__(self) -> None:
        self.calls = 0
        self.effects: list[str] = []
        self.fail: list[BaseException] = []
        self.during: Callable[[], None] | None = None
        self.empty_result = False

    def hand_off(
        self,
        *,
        tenant_id: str,
        request: c.EngineeringHandoffRequest,
        blueprint: c.ScenarioBlueprint,
        workspace_root: Path,
    ) -> _Result:
        self.calls += 1
        digest = request.canonical_digest
        # A scaffold replay rewrites identical content; an agentic call starts a new build.
        if request.mode == "AGENTIC_ENGINEERING" or digest not in self.effects:
            self.effects.append(digest)
        if self.during is not None:
            during, self.during = self.during, None
            during()
        if self.fail:
            raise self.fail.pop(0)
        if self.empty_result:
            return _Result(request.artifact_ref(), request.mode, None, None)
        if request.mode == "AGENTIC_ENGINEERING":
            sef = c.SefJobRef(job_id="sef-1", intent_id="intent-1", execution_record_digest=None)
            return _Result(request.artifact_ref(), request.mode, None, sef)
        output = c.EngineeringJobOutput(
            package=c.PackageIdentity(
                package_id="ref1_app", package_version="0.0.0", package_checksum="sha256:" + "c" * 64
            ),
            generated_tree_digest="sha256:" + "d" * 64,
            delivery_manifest_digest=None,
            evidence_bundle_digest=None,
        )
        return _Result(request.artifact_ref(), request.mode, output, None)


@dataclass
class _Harness:
    backend: Backend
    queue: DocumentStoreTaskQueue
    checkpoints: ScenarioCheckpointStore
    port: _Port
    workspace: Path

    def service(self, *, max_retries: int = 2, lease_seconds: int = 900) -> EngineeringJobService:
        return EngineeringJobService(
            records=self.backend.records,
            checkpoints=self.checkpoints,
            queue=self.queue,
            assignments=InMemoryAssignmentRepository(),
            execution_links=InMemoryWorkItemExecutionLinkRepository(),
            port=self.port,
            retry_policy=RetryPolicy(
                max_retries=max_retries,
                initial_backoff_seconds=0.0,
                backoff_multiplier=1.0,
                max_backoff_seconds=None,
                jitter=False,
                retry_on_lock_conflict=True,
                retry_on_handler_exception=True,
            ),
            lease_seconds=lease_seconds,
        )

    def request_ref(self, mode: Mode = "DETERMINISTIC_SCAFFOLD") -> c.ArtifactVersionRef:
        design = blueprint()
        self.backend.records.append(SCOPE, design)
        fields: dict[str, Any] = {
            **payloads()[c.EngineeringHandoffRequest],
            "tenant_id": design.tenant_id,
            "workspace_id": design.workspace_id,
            "work_item_id": design.work_item_id,
            "scenario_id": design.scenario_id,
            "artifact_id": sfx_artifact_id(SCENARIO, "engineering-handoff"),
            "version": 1,
            "created_at": at(2),
            "blueprint_ref": design.artifact_ref(),
            "blueprint_digest": design.canonical_digest,
            "workspace_path": design.workspace_path,
            "mode": mode,
        }
        if mode == "DETERMINISTIC_SCAFFOLD":
            fields["sef_intent_draft"] = None
        request = c.EngineeringHandoffRequest.sealed(**fields)
        self.backend.records.append(SCOPE, request)
        return request.artifact_ref()

    def submit(
        self, service: EngineeringJobService, ref: c.ArtifactVersionRef, scope: SfxScope = SCOPE
    ) -> c.EngineeringJobRecord:
        return service.submit(
            scope,
            scenario_id=SCENARIO,
            handoff_request_ref=ref,
            submitted_by=SUBMITTER,
            assignee_principal_id="worker-1",
        )

    def run(
        self,
        service: EngineeringJobService,
        job: c.EngineeringJobRecord,
        worker: c.PrincipalRef = WORKER,
        scope: SfxScope = SCOPE,
    ) -> c.EngineeringJobRecord:
        return service.run(
            scope,
            scenario_id=SCENARIO,
            job_id=job.artifact_id.rsplit(":", 1)[1],
            worker=worker,
            workspace_root=self.workspace,
        )


@pytest.fixture
def harness(tmp_path: Path) -> Iterator[_Harness]:
    platform = Platform("sqlite", tmp_path)
    backend = platform.open()
    open_scenario(backend.records)
    yield _Harness(
        backend=backend,
        queue=DocumentStoreTaskQueue(InMemoryDocumentStore()),
        checkpoints=ScenarioCheckpointStore(SQLiteTaskCheckpointStore(db_path=tmp_path / "ckpt.sqlite")),
        port=_Port(),
        workspace=tmp_path,
    )
    platform.close()


def test_the_same_request_twice_gives_one_job_and_one_effect(harness: _Harness) -> None:
    service = harness.service()
    ref = harness.request_ref()
    first = harness.submit(service, ref)
    assert harness.submit(service, ref) == first

    done = harness.run(service, first)

    assert done.job_state == "SUCCEEDED"
    assert done.output is not None
    assert done.task_checkpoint_ref is not None
    assert harness.run(service, first) == done
    assert harness.submit(service, ref) == done
    assert harness.port.calls == 1


def test_crash_between_effect_and_checkpoint_replays_a_scaffold_without_a_second_effect(harness: _Harness) -> None:
    service = harness.service(lease_seconds=1)
    job = harness.submit(service, harness.request_ref())
    harness.port.fail = [_Crash()]
    with pytest.raises(_Crash):
        harness.run(service, job)
    time.sleep(1.2)

    done = harness.run(service, job, OTHER_WORKER)

    assert done.job_state == "SUCCEEDED"
    assert done.attempt == 2
    assert len(harness.port.effects) == 1


def test_crash_between_effect_and_checkpoint_never_repeats_an_agentic_handoff(harness: _Harness) -> None:
    service = harness.service(lease_seconds=1)
    job = harness.submit(service, harness.request_ref("AGENTIC_ENGINEERING"))
    harness.port.fail = [_Crash()]
    with pytest.raises(_Crash):
        harness.run(service, job)
    time.sleep(1.2)

    stopped = harness.run(service, job, OTHER_WORKER)

    assert stopped.job_state == "FAILED"
    assert stopped.failure is not None and stopped.failure.code == EFFECT_UNCERTAIN
    assert stopped.output is None and stopped.sef_job_ref is None
    assert harness.port.calls == 1


def test_crash_between_checkpoint_and_record_records_the_known_result(
    harness: _Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = harness.service(lease_seconds=1)
    job = harness.submit(service, harness.request_ref())
    settle = harness.queue.mark_succeeded

    def die(*args: Any, **kwargs: Any) -> None:
        raise _Crash()

    monkeypatch.setattr(harness.queue, "mark_succeeded", die)
    with pytest.raises(_Crash):
        harness.run(service, job)
    monkeypatch.setattr(harness.queue, "mark_succeeded", settle)
    time.sleep(1.2)

    done = harness.run(service, job, OTHER_WORKER)

    assert done.job_state == "SUCCEEDED"
    assert harness.port.calls == 1


@pytest.mark.parametrize("mode", ["DETERMINISTIC_SCAFFOLD", "AGENTIC_ENGINEERING"])
def test_a_second_worker_does_nothing_while_the_first_holds_the_job(harness: _Harness, mode: Mode) -> None:
    service = harness.service()
    job = harness.submit(service, harness.request_ref(mode))
    seen: list[c.EngineeringJobRecord] = []
    harness.port.during = lambda: seen.append(harness.run(service, job, OTHER_WORKER))

    final = harness.run(service, job)

    assert seen[0].job_state == "RUNNING"
    assert harness.port.calls == 1
    assert final.job_state == ("SUCCEEDED" if mode == "DETERMINISTIC_SCAFFOLD" else "WAITING")


def test_a_long_port_call_keeps_the_lease(harness: _Harness) -> None:
    service = harness.service(lease_seconds=1)
    job = harness.submit(service, harness.request_ref())
    seen: list[c.EngineeringJobRecord] = []

    def outlast_the_lease() -> None:
        time.sleep(2.5)
        seen.append(harness.run(service, job, OTHER_WORKER))

    harness.port.during = outlast_the_lease

    final = harness.run(service, job)

    assert seen[0].job_state == "RUNNING"
    assert harness.port.calls == 1
    assert final.job_state == "SUCCEEDED"


def test_a_succeeded_job_completes_its_assignment(harness: _Harness) -> None:
    service = harness.service()
    job = harness.submit(service, harness.request_ref())
    assignments = service._assignments  # pyright: ignore[reportPrivateUsage]
    key = {"tenant_id": SCOPE.tenant_id, "workspace_id": SCOPE.workspace_id, "assignment_id": job.assignment_id}
    before = assignments.get(**key)

    assert harness.run(service, job).job_state == "SUCCEEDED"

    after = assignments.get(**key)
    assert before is not None and before.state is AssignmentState.ACTIVE
    assert after is not None and after.state is AssignmentState.COMPLETED


def test_an_agentic_job_keeps_the_reference_only(harness: _Harness) -> None:
    service = harness.service()
    job = harness.submit(service, harness.request_ref("AGENTIC_ENGINEERING"))

    waiting = harness.run(service, job)

    assert waiting.job_state == "WAITING"
    assert waiting.sef_job_ref is not None and waiting.sef_job_ref.job_id == "sef-1"
    assert waiting.task_checkpoint_ref is None and waiting.output is None
    assert harness.run(service, job) == waiting
    assert harness.port.calls == 1


def test_an_exhausted_retry_ends_in_the_dead_letter_with_a_typed_reason(harness: _Harness) -> None:
    service = harness.service(max_retries=1)
    job = harness.submit(service, harness.request_ref())
    harness.port.fail = [OSError("disk"), OSError("disk")]

    queued = harness.run(service, job)
    dead = harness.run(service, job)

    assert queued.job_state == "QUEUED"
    assert queued.failure is not None and queued.failure.code == ATTEMPT_FAILED
    assert dead.job_state == "DEAD_LETTERED"
    assert dead.failure is not None and dead.failure.code == "sfx.job.retry_budget_exhausted"
    assert dead.attempt == 2
    assert harness.run(service, job) == dead
    assert harness.port.calls == 2


@pytest.mark.parametrize("refusal", [ApprovalRefused("no approval"), TenantMismatch("other tenant")])
def test_a_permanent_refusal_is_not_retried(harness: _Harness, refusal: EngineeringHandoffError) -> None:
    service = harness.service()
    job = harness.submit(service, harness.request_ref())
    harness.port.fail = [refusal]

    failed = harness.run(service, job)

    assert failed.job_state == "FAILED"
    assert failed.failure is not None and failed.failure.code == refusal.code
    assert harness.run(service, job) == failed
    assert harness.port.calls == 1


@pytest.mark.parametrize("mode", ["DETERMINISTIC_SCAFFOLD", "AGENTIC_ENGINEERING"])
def test_a_result_without_output_or_job_reference_is_not_a_success(harness: _Harness, mode: Mode) -> None:
    service = harness.service()
    job = harness.submit(service, harness.request_ref(mode))
    harness.port.empty_result = True

    stopped = harness.run(service, job)

    assert stopped.job_state == "FAILED"
    assert stopped.failure is not None and stopped.failure.code == EFFECT_UNCERTAIN


@pytest.mark.parametrize("foreign", FOREIGN_SCOPES)
def test_another_tenant_or_workspace_can_neither_read_nor_drive_the_job(harness: _Harness, foreign: SfxScope) -> None:
    service = harness.service()
    ref = harness.request_ref()
    job = harness.submit(service, ref)
    job_id = job.artifact_id.rsplit(":", 1)[1]

    with pytest.raises(SfxNotFound):
        service.job(foreign, SCENARIO, job_id)
    with pytest.raises(SfxNotFound):
        harness.run(service, job, scope=foreign)
    with pytest.raises(SfxNotFound):
        harness.submit(service, ref, scope=foreign)
    assert harness.port.calls == 0


def test_a_queue_without_compare_and_set_is_refused(harness: _Harness) -> None:
    harness.queue = DocumentStoreTaskQueue(object())  # type: ignore[arg-type]
    with pytest.raises(SfxJobConfigurationError):
        harness.service()
