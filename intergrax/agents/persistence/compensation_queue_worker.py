# © Artur Czarnecki. All rights reserved.

"""Drain pending compensation jobs through canonical execution admission."""

from __future__ import annotations

import logging
from uuid import uuid4

from intergrax.agents.persistence.compensation_enqueue import CompensationActionResult
from intergrax.agents.persistence.compensation_queue_store import CompensationClaim, CompensationQueueStore
from intergrax.agents.persistence.compensation_side_effect_input import (
    compensation_side_effect_input_from_job,
)
from intergrax.contracts.compensation_side_effect_execution import (
    CompensationSideEffectExecutionPort,
)

_DEFAULT_LEASE_SECONDS = 300
_LOG = logging.getLogger(__name__)


async def drain_pending_compensation_jobs(
    store: CompensationQueueStore,
    *,
    tenant_id: str,
    side_effect_execution: CompensationSideEffectExecutionPort,
    limit: int = 100,
    owner_id: str | None = None,
    lease_seconds: int = _DEFAULT_LEASE_SECONDS,
) -> list[CompensationActionResult]:
    """Process compensation jobs for a tenant (worker entrypoint).

    Jobs are claimed one at a time, so each job holds its own lease only while it runs. A failure
    of one job is logged and reported as a ``failed`` result; it never aborts the remaining jobs.
    A job whose execution raised keeps its unresolved claim: the outcome is unknown, so it is
    quarantined as uncertain when its lease expires (never retried automatically).
    """
    worker_owner = owner_id or f"comp-worker-{uuid4().hex}"
    results: list[CompensationActionResult] = []
    for _ in range(max(0, limit)):
        claims = store.claim_pending(
            tenant_id,
            worker_owner,
            lease_seconds,
            limit=1,
        )
        if not claims:
            break
        for claim in claims:
            results.append(await _process_claim(store, claim, side_effect_execution))
    return results


async def _process_claim(
    store: CompensationQueueStore,
    claim: CompensationClaim,
    side_effect_execution: CompensationSideEffectExecutionPort,
) -> CompensationActionResult:
    job = claim.job
    try:
        try:
            work = compensation_side_effect_input_from_job(job)
        except ValueError as exc:
            store.fail_claim(claim, str(exc), retryable=False)
            return CompensationActionResult(
                request=job.request,
                status="failed",
                error=str(exc),
            )
        invoke_result = await side_effect_execution.execute(work)
        if invoke_result.status == "success":
            store.complete_claim(claim)
            return CompensationActionResult(request=job.request, status="compensated")
        error = invoke_result.error or invoke_result.status
        store.fail_claim(claim, error, retryable=False)
        return CompensationActionResult(
            request=job.request,
            status="failed",
            error=error,
        )
    except Exception as exc:
        # The claim stays unresolved on purpose (uncertain outcome rule); the failure is reported.
        _LOG.exception(
            "compensation job failed unexpectedly: tenant=%s key=%s",
            claim.tenant_id,
            claim.idempotency_key,
        )
        return CompensationActionResult(
            request=job.request,
            status="failed",
            error=f"{type(exc).__name__}: {exc}",
        )
