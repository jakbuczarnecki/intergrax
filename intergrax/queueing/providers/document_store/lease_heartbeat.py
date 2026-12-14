# © Artur Czarnecki. All rights reserved.

"""Fenced task-row lease heartbeat shared by the co-located worker and the durable Celery wake."""

from __future__ import annotations

import logging
import threading

from intergrax.contracts.lease_claim import LeaseOwnership, StaleClaimError
from intergrax.queueing.contracts.task_queue import TaskHandle
from intergrax.queueing.providers.document_store.document_store_task_queue import DocumentStoreTaskQueue

logger = logging.getLogger(__name__)

_HEARTBEAT_JOIN_SECONDS = 30.0


class _LeaseHeartbeat:
    """Renews the fenced row lease while one handler runs (V2-QW-2).

    One daemon thread per running handler, started by ``start`` and always ended by ``stop`` (called in a
    ``finally`` around the handler, so a raising handler is covered). The first renewal happens one
    interval after the start: a handler that returns sooner causes no extra write. A lost claim
    (``StaleClaimError``) ends the beat for good and is logged once; any other renewal error is logged
    and retried at the next interval. ``stop`` returns the ownership to present for settlement.
    """

    def __init__(
        self,
        queue: DocumentStoreTaskQueue,
        handle: TaskHandle,
        ownership: LeaseOwnership,
        *,
        lease_seconds: int,
        interval_seconds: float,
        join_seconds: float = _HEARTBEAT_JOIN_SECONDS,
    ) -> None:
        self._queue = queue
        self._handle = handle
        self._ownership = ownership
        self._lease_seconds = lease_seconds
        self._interval_seconds = interval_seconds
        self._stopped = threading.Event()
        self._join_seconds = join_seconds
        self._thread = threading.Thread(
            target=self._run,
            name="intergrax-document-store-task-lease-heartbeat",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> LeaseOwnership:
        """End the beat (before settlement) and return the latest ownership.

        Only the heartbeat thread assigns ``_ownership`` (one reference assignment). If a renewal hangs
        past the join timeout, the last known ownership is returned and a warning is logged; a renewal
        that lands later moves the row's lease end, so settlement with the older ownership no longer
        matches the claim and ends in ``StaleClaimError`` (fenced, never an overwrite).
        """
        self._stopped.set()
        self._thread.join(timeout=self._join_seconds)
        if self._thread.is_alive():
            logger.warning(
                "document_store_task_worker_lease_heartbeat_join_timeout task_id=%s: "
                "a renewal is still in flight; settling with the last known ownership (fenced)",
                self._handle.task_id,
            )
        return self._ownership

    def _run(self) -> None:
        while not self._stopped.wait(self._interval_seconds):
            try:
                self._ownership = self._queue.renew_row_claim(
                    self._handle,
                    presented_claim=self._ownership,
                    lease_seconds=self._lease_seconds,
                )
            except StaleClaimError:
                logger.warning(
                    "document_store_task_worker_lease_renewal_lost task_id=%s: "
                    "the claim is gone; settlement stays fenced",
                    self._handle.task_id,
                )
                return
            except Exception:  # noqa: BLE001 - the next interval retries; settlement stays fenced
                logger.exception(
                    "document_store_task_worker_lease_renewal_failed task_id=%s",
                    self._handle.task_id,
                )
