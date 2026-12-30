# © Artur Czarnecki. All rights reserved.

"""One sandbox run of a package at a time, over the platform queue lease and checkpoint stream.

The start of a run is a compare-and-swap on the checkpoint stream of the package, so of two starts
one wins, whatever the door or process. Whether that run still goes on is the leased queue row it
names: a run whose process died loses the lease, is then reported as stopped and blocks nothing.
A finished run is known by its run record only, never from here.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Final, Literal

from intergrax.contracts.lease_claim import StaleClaimError
from intergrax.queueing.contracts.task_queue import TaskHandle, TaskRequest, TaskStatus
from intergrax.queueing.providers.document_store.document_store_task_queue import (
    DOCUMENT_STORE_TASK_QUEUE_PROVIDER,
    DocumentStoreTaskQueue,
    TaskRowClaimContext,
)
from intergrax.runtime.long_running.models import TaskCheckpoint
from intergrax.runtime.task.task_state import TaskState

from ..canonical import canonical_digest, canonical_json_bytes
from ..contracts.base import Digest, Identifier, SfxContractModel, Timestamp
from ..execution.errors import RunInProgress
from ..persistence import ScenarioCheckpointStore, SfxConflict, SfxScope, sfx_task_id
from .lease import LeaseKeeper

SANDBOX_RUN_TASK_NAME: Final = "sfx.sandbox.run"
#: A run whose process died is reported as stopped at most this long after it.
SANDBOX_RUN_LEASE_SECONDS: Final = 180
_WORKER: Final = "scenario-studio-sandbox-runner"


class _StartedRun(SfxContractModel):
    """What the checkpoint of a package says about its latest started run."""

    run_id: Identifier
    package_tree_digest: Digest
    queue_task_id: str
    started_at: Timestamp


@dataclass(frozen=True, slots=True)
class UnfinishedRun:
    """The latest started run of a package that did not end regularly."""

    run_id: str
    started_at: Timestamp
    state: Literal["IN_PROGRESS", "STOPPED"]


@dataclass(frozen=True, slots=True)
class SandboxRunClaims:
    checkpoints: ScenarioCheckpointStore
    queue: DocumentStoreTaskQueue
    clock: Callable[[], datetime] = lambda: datetime.now(UTC)
    lease_seconds: int = SANDBOX_RUN_LEASE_SECONDS

    @contextmanager
    def exclusive(self, scope: SfxScope, *, scenario_id: str, package_tree_digest: str, run_id: str) -> Iterator[None]:
        """Hold the one run of this package for the block; ``RunInProgress`` while another holds it."""
        key = _package_key(scope, scenario_id, package_tree_digest)
        latest = self.checkpoints.latest(scope, key)
        if latest is not None:
            self._require_ended(scope, _started(latest))
        handle, lease = self._claim(scope, scenario_id, run_id)
        started_at = self.clock()
        started = _StartedRun(
            run_id=run_id,
            package_tree_digest=package_tree_digest,
            queue_task_id=handle.task_id,
            started_at=started_at.isoformat(),
        )
        try:
            self.checkpoints.save(
                scope,
                key,
                TaskCheckpoint(
                    task_id=sfx_task_id(scope, key),
                    tenant_id=scope.tenant_id,
                    resume_token=key,
                    task_state=TaskState.RUNNING,
                    task_snapshot=started.model_dump(mode="json"),
                    created_at_utc=started_at.isoformat(),
                ),
                expected_revision=None if latest is None else latest.revision,
            )
        except SfxConflict as error:
            self._settle(handle, lease, "another start of the package was first")
            winner = self.checkpoints.latest(scope, key)
            first = started.started_at if winner is None else _started(winner).started_at
            raise RunInProgress(run_id if winner is None else _started(winner).run_id, first) from error
        except Exception as error:
            self._settle(handle, lease, type(error).__name__)
            raise
        try:
            with lease:
                yield
        except BaseException as error:
            self._settle(handle, lease, type(error).__name__)
            raise
        with suppress(StaleClaimError):
            self.queue.mark_succeeded(handle, presented_claim=lease.claim)

    def unfinished(self, scope: SfxScope, *, scenario_id: str, package_tree_digest: str) -> UnfinishedRun | None:
        """The latest started run of the package while it goes on or when it stopped without a regular end."""
        latest = self.checkpoints.latest(scope, _package_key(scope, scenario_id, package_tree_digest))
        if latest is None:
            return None
        started = _started(latest)
        handle = _handle(scope, started)
        if self.queue.get_status_if_present(handle) is TaskStatus.SUCCEEDED:
            return None
        state: Literal["IN_PROGRESS", "STOPPED"] = "IN_PROGRESS" if self._is_live(handle) else "STOPPED"
        return UnfinishedRun(started.run_id, started.started_at, state)

    def _claim(self, scope: SfxScope, scenario_id: str, run_id: str) -> tuple[TaskHandle, LeaseKeeper]:
        handle = self.queue.enqueue(
            TaskRequest(
                tenant_id=scope.tenant_id,
                run_id=run_id,
                task_name=SANDBOX_RUN_TASK_NAME,
                payload=canonical_json_bytes(
                    {"workspace_id": scope.workspace_id, "scenario_id": scenario_id, "run_id": run_id}
                ),
            )
        )
        claim = self.queue.claim_task_for_wake(
            handle, claim_context=TaskRowClaimContext(owner_id=_WORKER, lease_seconds=self.lease_seconds)
        )
        if claim is None:
            raise RunInProgress(run_id, self.clock().isoformat())
        return handle, LeaseKeeper(self.queue, handle, claim.presented_claim, lease_seconds=self.lease_seconds)

    def _require_ended(self, scope: SfxScope, started: _StartedRun) -> None:
        handle = _handle(scope, started)
        if self._is_live(handle):
            raise RunInProgress(started.run_id, started.started_at)
        # Settles the row of a run that lost its lease, so a late writer of it is fenced off.
        self.queue.recover_interrupted_wake(handle, error_message="the sandbox run stopped before it ended")
        if self._is_live(handle):
            raise RunInProgress(started.run_id, started.started_at)

    def _is_live(self, handle: TaskHandle) -> bool:
        return (
            self.queue.get_status_if_present(handle) is TaskStatus.RUNNING
            and self.queue.seconds_until_wake_claimable(handle) is not None
        )

    def _settle(self, handle: TaskHandle, lease: LeaseKeeper, reason: str) -> None:
        with suppress(StaleClaimError):
            self.queue.mark_failed(handle, error_message=reason, presented_claim=lease.claim)


def _package_key(scope: SfxScope, scenario_id: str, package_tree_digest: str) -> str:
    digest = canonical_digest([scope.tenant_id, scope.workspace_id, scenario_id, package_tree_digest])
    return f"sandbox-run-{digest.removeprefix('sha256:')}"


def _started(checkpoint: TaskCheckpoint) -> _StartedRun:
    return _StartedRun.model_validate(checkpoint.task_snapshot)


def _handle(scope: SfxScope, started: _StartedRun) -> TaskHandle:
    return TaskHandle(
        task_id=started.queue_task_id, provider=DOCUMENT_STORE_TASK_QUEUE_PROVIDER, tenant_id=scope.tenant_id
    )
