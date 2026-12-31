# © Artur Czarnecki. All rights reserved.

"""The host's root admission feeds the host's capacity signals (IIS-W8-01)."""

from __future__ import annotations

import asyncio

import pytest
from intergrax.applications._shared.harness_host_runtime import build_harness_host_runtime
from intergrax.contracts.execution_capacity_admission import ExecutionCapacityAdmissionRequest
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
)
from intergrax.contracts.scaling_policy import ScalingPolicy
from intergrax.runtime.task.task import Task
from testing_support.application_harness_test_support import CANONICAL_HARNESS_TEST_TENANT

from lab_application.host.settings import LabApplicationSettings
from lab_application.manifest import build_lab_manifest

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.no_ci]


@pytest.mark.asyncio
async def test_a_queued_root_execution_is_visible_in_the_host_signals() -> None:
    settings = LabApplicationSettings.from_env()
    manifest = build_lab_manifest(settings)
    env = manifest.environment
    assert env is not None
    env = env.model_copy(
        update={
            "orchestration_profile": env.orchestration_profile.model_copy(update={"max_inflight_nodes": 1}),
            "scaling_profile": env.scaling_profile.model_copy(update={"policy": ScalingPolicy(enabled=True)}),
        }
    )
    runtime = build_harness_host_runtime(
        manifest,
        env,
        settings=settings,
        tenant_id=CANONICAL_HARNESS_TEST_TENANT,
        max_waiting_root_executions=1,
        max_waiting_per_tenant=1,
        execution_wait_timeout_seconds=60.0,
    )
    try:
        admission = runtime.execution_capacity_admission
        scaling = runtime.capacity_scaling
        assert admission is not None and scaling is not None and scaling.collector is not None

        held = await admission.acquire(
            ExecutionCapacityAdmissionRequest(
                tenant_id=CANONICAL_HARNESS_TEST_TENANT,
                task_id=None,
                run_id=mint_run_id(),
                attempt_id=mint_attempt_id(),
                execution_id=mint_execution_id(),
            )
        )
        running = asyncio.create_task(
            runtime.execution.execute(
                Task(
                    task_id=mint_task_id(),
                    tenant_id=CANONICAL_HARNESS_TEST_TENANT,
                    user_id="user-1",
                    agent_id="echo",
                    message="hello",
                    metadata={},
                )
            )
        )
        async with asyncio.timeout(60):
            while admission.waiting_count == 0 and not running.done():
                await asyncio.sleep(0.01)
        assert not running.done(), running.result()

        signals = {signal.metric_name: signal.value for signal in scaling.collector.collect()}
        assert signals == {"graph_backpressure_rate": 1.0, "queue_depth": 1.0}

        await held.release()
        async with asyncio.timeout(60):
            await running
        assert admission.waiting_count == 0
    finally:
        runtime.close()
