# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

"""Lease heartbeat for an idempotency-ledger claim while one logical task handler runs."""

from __future__ import annotations

import logging
import threading

from intergrax.contracts.idempotency_store import IdempotencyStore, InvocationClaim
from intergrax.contracts.lease_claim import StaleClaimError

logger = logging.getLogger(__name__)

_HEARTBEAT_JOIN_SECONDS = 30.0


class LedgerClaimHeartbeat:
    """Renews the fenced ledger claim of one running handler (``IdempotencyStore.renew_lease_with_claim``).

    One daemon thread per running handler, started by ``start`` and ended by ``stop`` (idempotent, called in
    a ``finally`` around the handler so every exit path is covered, before any settlement). The first
    renewal happens one interval after the start: a handler that returns sooner causes no write. A lost
    claim (``StaleClaimError``) ends the beat for good and is logged once; any other error (a transient
    store failure) is logged and retried at the next interval. The thread only calls the store: it needs no
    context of the handler (contextvars are not inherited by a plain thread) and holds no lock. Each store
    call is self-contained (SQLite opens its own connection per call), so no connection is shared across
    threads. ``stop`` returns the claim to present for settlement.
    """

    def __init__(
        self,
        store: IdempotencyStore,
        claim: InvocationClaim,
        *,
        lease_seconds: int,
        interval_seconds: float,
        join_seconds: float = _HEARTBEAT_JOIN_SECONDS,
    ) -> None:
        self._store = store
        self._claim = claim
        self._lease_seconds = lease_seconds
        self._interval_seconds = interval_seconds
        self._join_seconds = join_seconds
        self._stopped = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name="intergrax-ledger-claim-heartbeat",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> InvocationClaim:
        """End the beat and return the latest claim.

        Only the beat thread assigns ``_claim`` (one reference assignment). If a renewal hangs past the
        join timeout the last known claim is returned and a warning is logged. Settlement stays safe:
        no store matches on the lease end, and a renewal landing after settlement finds the entry
        settled and raises ``StaleClaimError`` without writing.
        """
        self._stopped.set()
        if self._thread.ident is not None:
            self._thread.join(timeout=self._join_seconds)
            if self._thread.is_alive():
                logger.warning(
                    "ledger_claim_heartbeat_join_timeout key=%s: a renewal is still in flight; "
                    "settling with the last known claim (fenced)",
                    self._claim.key,
                )
        return self._claim

    def _run(self) -> None:
        while not self._stopped.wait(self._interval_seconds):
            try:
                self._claim = self._store.renew_lease_with_claim(
                    self._claim.tenant_id,
                    self._claim.key,
                    self._claim,
                    self._lease_seconds,
                )
            except StaleClaimError:
                logger.warning(
                    "ledger_claim_heartbeat_renewal_lost key=%s: the claim is gone; settlement stays fenced",
                    self._claim.key,
                )
                return
            except Exception:  # noqa: BLE001 - the next interval retries; settlement stays fenced
                logger.exception("ledger_claim_heartbeat_renewal_failed key=%s", self._claim.key)
