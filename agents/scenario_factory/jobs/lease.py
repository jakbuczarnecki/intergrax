# © Artur Czarnecki. All rights reserved.

"""Keeps the job's fenced queue lease alive while one call of the handoff port runs."""

from __future__ import annotations

import threading
from types import TracebackType

from intergrax.contracts.lease_claim import LeaseOwnership, StaleClaimError
from intergrax.queueing.contracts.task_queue import TaskHandle
from intergrax.queueing.providers.document_store.document_store_task_queue import (
    DocumentStoreTaskQueue,
)

from agents.scenario_factory.intake.masking import masked_logger

logger = masked_logger(__name__)

_JOIN_SECONDS = 30.0


class LeaseKeeper:
    """Renews the row lease every third of it, with ``DocumentStoreTaskQueue.renew_row_claim``.

    ``claim`` is the ownership to present for settlement after the block. A lost claim ends the
    renewal and settlement stays fenced; another renewal error is retried at the next interval.
    """

    def __init__(
        self, queue: DocumentStoreTaskQueue, handle: TaskHandle, claim: LeaseOwnership, *, lease_seconds: int
    ) -> None:
        self.claim = claim
        self._queue = queue
        self._handle = handle
        self._lease_seconds = lease_seconds
        self._stopped = threading.Event()
        self._thread = threading.Thread(target=self._renew, name="sfx-job-lease", daemon=True)

    def __enter__(self) -> LeaseKeeper:
        self._thread.start()
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        self._stopped.set()
        self._thread.join(timeout=_JOIN_SECONDS)

    def _renew(self) -> None:
        while not self._stopped.wait(self._lease_seconds / 3):
            try:
                self.claim = self._queue.renew_row_claim(
                    self._handle, presented_claim=self.claim, lease_seconds=self._lease_seconds
                )
            except StaleClaimError:
                logger.warning("the job lease was lost while the port ran: task_id=%s", self._handle.task_id)
                return
            except Exception:  # noqa: BLE001 - the next interval retries; settlement stays fenced
                logger.exception("the job lease was not renewed: task_id=%s", self._handle.task_id)
