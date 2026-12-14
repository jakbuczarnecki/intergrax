# © Artur Czarnecki. All rights reserved.

import pytest
from intergrax.agents.persistence.compensation_enqueue import build_compensation_idempotency_key
from intergrax.agents.persistence.compensation_queue_store import CompensationJob, InMemoryCompensationQueueStore
from intergrax.agents.persistence.compensation_queue_worker import drain_pending_compensation_jobs
from intergrax.agents.persistence.declarative_tool_executor import DeclarativeToolInvokeResult
from intergrax.contracts.execution_identity import mint_run_id, mint_task_id
from intergrax.contracts.side_effect import CompensationRequest
from tests.unit.agents.persistence.compensation_execution_test_support import (
    RecordingExecutionBoundDeclarativeToolInvoker,
    build_test_admitted_compensation_side_effect_execution,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]


@pytest.mark.asyncio
async def test_drain_pending_compensation_jobs_marks_completed() -> None:
    store = InMemoryCompensationQueueStore()
    key = build_compensation_idempotency_key("acp:worker")
    store.enqueue(
        CompensationJob(
            run_id=str(mint_run_id()),
            task_id=str(mint_task_id()),
            tenant_id="tenant-a",
            agent_id="agent-a",
            step_index=0,
            request=CompensationRequest(
                original_side_effect_id="se-worker",
                compensation_tool_id="email.recall",
                args={},
                idempotency_key=key,
            ),
        ),
    )
    invoked: list[str] = []

    async def _invoke(**kwargs):  # type: ignore[no-untyped-def]
        invoked.append(kwargs["tool_id"])
        return DeclarativeToolInvokeResult(status="success")

    results = await drain_pending_compensation_jobs(
        store,
        tenant_id="tenant-a",
        side_effect_execution=build_test_admitted_compensation_side_effect_execution(
            RecordingExecutionBoundDeclarativeToolInvoker(_invoke),
        ),
    )
    assert invoked == ["email.recall"]
    assert results[0].status == "compensated"
    assert store.list_pending("tenant-a") == []


def _job(tenant: str, tag: str) -> CompensationJob:
    return CompensationJob(
        run_id=str(mint_run_id()),
        task_id=str(mint_task_id()),
        tenant_id=tenant,
        agent_id="agent-a",
        step_index=0,
        request=CompensationRequest(
            original_side_effect_id=f"se-{tag}",
            compensation_tool_id=f"tool.{tag}",
            args={},
            idempotency_key=build_compensation_idempotency_key(f"acp:{tag}"),
        ),
    )


class _SpyStore(InMemoryCompensationQueueStore):
    def __init__(self) -> None:
        super().__init__()
        self.claim_limits: list[int] = []

    def claim_pending(self, tenant_id, owner_id, lease_seconds, *, limit=1):  # type: ignore[no-untyped-def]
        self.claim_limits.append(limit)
        return super().claim_pending(tenant_id, owner_id, lease_seconds, limit=limit)


@pytest.mark.asyncio
async def test_p25_f11_one_failing_job_does_not_abort_the_rest_and_is_not_hidden(
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = _SpyStore()
    first, second, third = _job("tenant-a", "one"), _job("tenant-a", "two"), _job("tenant-a", "three")
    for job in (first, second, third):
        store.enqueue(job)
    invoked: list[str] = []

    async def _invoke(**kwargs):  # type: ignore[no-untyped-def]
        invoked.append(kwargs["tool_id"])
        if kwargs["tool_id"] == "tool.one":
            raise RuntimeError("boom")
        return DeclarativeToolInvokeResult(status="success")

    with caplog.at_level("ERROR"):
        results = await drain_pending_compensation_jobs(
            store,
            tenant_id="tenant-a",
            side_effect_execution=build_test_admitted_compensation_side_effect_execution(
                RecordingExecutionBoundDeclarativeToolInvoker(_invoke),
            ),
        )

    assert sorted(invoked) == ["tool.one", "tool.three", "tool.two"]
    by_tool = {r.request.compensation_tool_id: r for r in results}
    assert by_tool["tool.one"].status == "failed"
    assert "boom" in (by_tool["tool.one"].error or "")
    assert by_tool["tool.two"].status == "compensated"
    assert by_tool["tool.three"].status == "compensated"
    assert any("compensation job failed unexpectedly" in rec.getMessage() for rec in caplog.records)
    # Uncertain-outcome rule unchanged: the raising job is neither completed nor failed terminally.
    stored = store.get_by_idempotency_key("tenant-a", first.request.idempotency_key)
    assert stored is not None and stored.status.value == "running"


@pytest.mark.asyncio
async def test_p25_f11_jobs_are_claimed_one_at_a_time_up_to_the_limit() -> None:
    store = _SpyStore()
    for tag in ("a", "b", "c"):
        store.enqueue(_job("tenant-a", tag))

    async def _invoke(**kwargs):  # type: ignore[no-untyped-def]
        return DeclarativeToolInvokeResult(status="success")

    results = await drain_pending_compensation_jobs(
        store,
        tenant_id="tenant-a",
        limit=2,
        side_effect_execution=build_test_admitted_compensation_side_effect_execution(
            RecordingExecutionBoundDeclarativeToolInvoker(_invoke),
        ),
    )
    assert len(results) == 2
    assert set(store.claim_limits) == {1}
    assert len(store.list_pending("tenant-a")) == 1
