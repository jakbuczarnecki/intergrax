# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastapi import BackgroundTasks
from intergrax.distributed.providers.sqlite_kv_store import SqliteDistributedKVStore
from intergrax.fastapi_core.context import RequestContext
from intergrax.fastapi_core.execution.models import ExecutionRequest
from intergrax.fastapi_core.runs.default_service import DefaultRunService
from intergrax.fastapi_core.runs.models import CreateRunRequest, RunStatus
from intergrax.queueing.providers.celery.celery_task_queue import CeleryTaskQueue
from intergrax.runtime.observability.memory_causal_evidence_persistence import (
    InMemoryCausalEvidencePersistence,
)
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.queued_host_task_execution_adapter import QueuedHostTaskExecutionAdapter
from intergrax.runtime.task.task import Task, TaskContext, TaskState
from intergrax.runtime.task.task_run_bridge import task_to_execution_payload
from intergrax.runtime.task.worker_bootstrap import create_nexus_celery_worker_app
from intergrax.runtime.task.worker_payload import (
    decode_execution_request,
    encode_execution_request,
)
from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore
from testing_support.admitted_root_governance_identity import (
    lab_admitted_root_governance_identity_for_task,
)
from testing_support.builder import DummyRunStore
from testing_support.reference_root_execution_authority_admission import (
    REFERENCE_ROOT_EXECUTION_AUTHORITY_ADMISSION,
)

from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.integration, pytest.mark.gate]


def _echo_celery_stack(kv_db_path: Path, *, wait_for_result: bool = True):
    registry = AgentRegistry()
    registry.register(EchoAgent())
    kv_store = SqliteDistributedKVStore(kv_db_path)
    app = create_nexus_celery_worker_app(
        app_name="test_nexus_worker_j3",
        broker_url="memory://",
        backend_url="cache+memory://",
        agent_registry=registry,
        admit_root_governance_identity=lab_admitted_root_governance_identity_for_task,
        host_tenant_id="t1",
        root_authority_admission=REFERENCE_ROOT_EXECUTION_AUTHORITY_ADMISSION,
        task_always_eager=True,
        kv_store=kv_store,
        causal_evidence_persistence=InMemoryCausalEvidencePersistence(),
        idempotency_store=InMemoryIdempotencyStore(),
        production_mode=False,
    )
    queue = CeleryTaskQueue(app, kv_store=kv_store)
    store = DummyRunStore()
    service = DefaultRunService(store, execution_adapter=None)
    adapter = QueuedHostTaskExecutionAdapter(
        queue,
        service,
        wait_for_result=wait_for_result,
    )
    service._execution_adapter = adapter
    return service, store, app


def test_worker_payload_roundtrip_execution_request() -> None:
    request = ExecutionRequest(
        run_id="run_payload_j3",
        tenant_id="t1",
        user_id="u1",
        input_payload=task_to_execution_payload(
            Task(
                tenant_id="t1",
                user_id="u1",
                message="payload roundtrip",
                context=TaskContext(capability="echo.basic"),
            )
        ),
    )
    restored = decode_execution_request(encode_execution_request(request))
    assert restored.run_id == request.run_id
    assert restored.input_payload["task"]["message"] == "payload roundtrip"


def test_queued_host_task_execution_adapter_runs_echo_via_celery_eager(tmp_path: Path) -> None:
    service, store, _ = _echo_celery_stack(tmp_path / "kv.db")
    task = Task(
        tenant_id="t1",
        user_id="u1",
        message="worker queue echo",
        context=TaskContext(capability="echo.basic"),
    )
    context = RequestContext(
        request_id="req-j3",
        tenant_id="t1",
        user_id="u1",
        auth=None,
        path="/runs",
        method="POST",
    )
    background_tasks = BackgroundTasks()
    run = service.create_run(
        context,
        background_tasks,
        create_request=CreateRunRequest(payload=task_to_execution_payload(task)),
    )

    for bg_task in background_tasks.tasks:
        result = bg_task.func(*bg_task.args, **bg_task.kwargs)
        if asyncio.iscoroutine(result):
            asyncio.run(result)

    final = store.get(run.run_id)
    assert final.status == RunStatus.COMPLETED
    assert final.result_payload is not None
    assert "worker queue echo" in final.result_payload["answer"]
    assert final.result_payload["state"] == TaskState.COMPLETED.value


def test_worker_checkpoint_resume_via_queue_payload(tmp_path) -> None:
    """A queued approval is refused; the same pause is then resumed on the /resume port.

    ADR-UCA-6C section 21: no Worker redispatch for HITL resume.
    """
    from intergrax.applications._shared.task_control import (
        governed_resume_checkpoint_task_with_host_execution,
    )
    from intergrax.contracts.agent_run import RequestIdentity
    from intergrax.contracts.execution_identity import mint_run_id
    from intergrax.contracts.human_approver import local_development_approver_evidence
    from intergrax.runtime.execution.continuation.persistence import (
        ExecutionContinuationDurableBacking,
        backing_execution_continuation_state_store,
    )
    from intergrax.runtime.execution.harness_task_execution_port import (
        build_harness_root_task_execution_port,
    )
    from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
    from intergrax.runtime.nexus.nexus_loop import NexusLoop
    from intergrax.runtime.task.task_contract import (
        TaskExecutionOptions,
        TaskLongRunningOptions,
    )
    from intergrax.runtime.task.unified_task_runner import UnifiedTaskRunner
    from testing_support.admitted_root_governance_identity import (
        lab_admitted_root_governance_identity_for_task,
    )
    from testing_support.agent_platform_admin_harness import allow_mutation_boundary
    from testing_support.nexus_hitl_test_agent import NexusBasicHitlTestAgent

    class _HitlAgent(NexusBasicHitlTestAgent):
        def __init__(self) -> None:
            super().__init__(
                track_step_runs=True,
                human_request_id="hr_worker_j3",
                step_summary="review",
            )

    NexusBasicHitlTestAgent.step_run_count = 0
    registry = AgentRegistry()
    registry.register(_HitlAgent())
    checkpoint_store = SQLiteTaskCheckpointStore(db_path=tmp_path / "worker_ckpt.db")
    continuation_backing = ExecutionContinuationDurableBacking()
    continuation_store = backing_execution_continuation_state_store(continuation_backing)

    setup_loop = NexusLoop(
        registry,
        checkpoint_store=checkpoint_store,
        execution_continuation_state_store=continuation_store,
        production_mode=False,
    )
    runner = UnifiedTaskRunner(
        build_harness_root_task_execution_port(setup_loop),
        admitted_governance_identity_for_task=lab_admitted_root_governance_identity_for_task,
    )
    run_id = mint_run_id()
    paused = asyncio.run(
        runner.run_task(
            Task(
                tenant_id="t1",
                user_id="u1",
                message="worker resume",
                context=TaskContext(capability="hitl.basic"),
                options=TaskExecutionOptions(
                    long_running=TaskLongRunningOptions(enabled=True, notify_channel="log"),
                ),
            ),
            run_id=run_id,
        )
    )
    token = paused.summary.resume_token
    assert token
    assert paused.state == TaskState.WAITING_FOR_HUMAN
    assert NexusBasicHitlTestAgent.step_run_count == 1

    app = create_nexus_celery_worker_app(
        app_name="test_nexus_worker_resume_j3",
        broker_url="memory://",
        backend_url="cache+memory://",
        agent_registry=registry,
        checkpoint_store=checkpoint_store,
        execution_continuation_state_store=continuation_store,
        admit_root_governance_identity=lab_admitted_root_governance_identity_for_task,
        host_tenant_id="t1",
        root_authority_admission=REFERENCE_ROOT_EXECUTION_AUTHORITY_ADMISSION,
        task_always_eager=True,
        kv_store=SqliteDistributedKVStore(tmp_path / "kv_resume.db"),
        causal_evidence_persistence=InMemoryCausalEvidencePersistence(),
        idempotency_store=InMemoryIdempotencyStore(),
        production_mode=False,
    )
    queue = CeleryTaskQueue(app)
    store = DummyRunStore()
    service = DefaultRunService(store, execution_adapter=None)
    adapter = QueuedHostTaskExecutionAdapter(queue, service, wait_for_result=True)
    service._execution_adapter = adapter

    resumed_task = Task(
        task_id=paused.task_id,
        tenant_id="t1",
        user_id="u1",
        message="worker resume",
        context=TaskContext(capability="hitl.basic"),
        options=TaskExecutionOptions(
            long_running=TaskLongRunningOptions(enabled=True, resume_token=token, notify_channel="log"),
        ),
        metadata={"human_approved": True, "resume_token": token},
    )
    context = RequestContext(
        request_id="req-j3-resume",
        tenant_id="t1",
        user_id="u1",
        auth=None,
        path="/runs",
        method="POST",
    )
    background_tasks = BackgroundTasks()
    run = service.create_run(
        context,
        background_tasks,
        create_request=CreateRunRequest(payload=task_to_execution_payload(resumed_task)),
    )
    for bg_task in background_tasks.tasks:
        result = bg_task.func(*bg_task.args, **bg_task.kwargs)
        if asyncio.iscoroutine(result):
            asyncio.run(result)

    refused = store.get(run.run_id)
    assert refused.status == RunStatus.FAILED
    assert NexusBasicHitlTestAgent.step_run_count == 1
    still_paused = checkpoint_store.get_by_token(paused.task_id, "t1", token)
    assert still_paused is not None
    assert still_paused.task_state == TaskState.WAITING_FOR_HUMAN.value

    # Rebuilt runtime: new registry, agent, loop and checkpoint store over the same durable state.
    rebuilt_registry = AgentRegistry()
    rebuilt_registry.register(_HitlAgent())
    rebuilt_checkpoint_store = SQLiteTaskCheckpointStore(db_path=tmp_path / "worker_ckpt.db")
    rebuilt_loop = NexusLoop(
        rebuilt_registry,
        checkpoint_store=rebuilt_checkpoint_store,
        execution_continuation_state_store=backing_execution_continuation_state_store(continuation_backing),
        production_mode=False,
    )
    resumed = asyncio.run(
        governed_resume_checkpoint_task_with_host_execution(
            build_harness_root_task_execution_port(
                rebuilt_loop,
                admit_root_governance_identity=lab_admitted_root_governance_identity_for_task,
            ),
            task_id=paused.task_id,
            tenant_id="t1",
            resume_token=token,
            mutation_id="j3-operator-resume",
            principal=RequestIdentity(tenant_id="t1", user_id="u1"),
            mutation_boundary=allow_mutation_boundary(),
            checkpoint_store=rebuilt_checkpoint_store,
            operator_input={"verdict": "approve", "response_text": "approve"},
            approver=local_development_approver_evidence(tenant_id="t1", actor_id="u1"),
        )
    )
    assert resumed.accepted, resumed.blocked
    assert resumed.task_result is not None
    assert resumed.task_result.state == TaskState.COMPLETED
    assert resumed.task_result.task_id == paused.task_id
    assert resumed.task_result.run_id == run_id
    # One run in total: the approved step is replayed from the checkpoint, not run again.
    assert NexusBasicHitlTestAgent.step_run_count == 1
