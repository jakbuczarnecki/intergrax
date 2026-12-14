"""AFS-W3-22-P23: shared root-rotation predicate and the durable task snapshot."""

from __future__ import annotations

import json

import pytest
from intergrax.contracts.acp_metadata_keys import AcpMetadataKey
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    reset_active_execution_identity,
)
from intergrax.runtime.human.resume_rotation import resume_root_rotated
from intergrax.runtime.long_running.checkpoint_builder import build_task_checkpoint
from intergrax.runtime.task.task import Task
from testing_support.builder import canonical_run_id_for_tests, canonical_task_id_for_tests

pytestmark = pytest.mark.unit

_TASK = str(canonical_task_id_for_tests("p23-rot"))


@pytest.fixture
def active():
    run_id = canonical_run_id_for_tests("p23-rot")
    execution_id = mint_execution_id()
    token = bind_active_execution_identity(run_id=run_id, attempt_id=mint_attempt_id(), execution_id=execution_id)
    try:
        yield run_id, execution_id
    finally:
        reset_active_execution_identity(token)


def test_rotation_accepted_only_for_the_active_execution_of_the_same_run_and_task(active) -> None:
    run_id, execution_id = active
    assert resume_root_rotated(
        resolved_execution=str(execution_id),
        governed_run_id=str(run_id),
        governed_task_id=_TASK,
        task_id=_TASK,
    )


def test_rotation_refused_for_an_active_execution_of_another_run(active) -> None:
    _run_id, execution_id = active
    assert not resume_root_rotated(
        resolved_execution=str(execution_id),
        governed_run_id=str(canonical_run_id_for_tests("p23-other-run")),
        governed_task_id=_TASK,
        task_id=_TASK,
    )


def test_rotation_refused_for_another_task(active) -> None:
    run_id, execution_id = active
    assert not resume_root_rotated(
        resolved_execution=str(execution_id),
        governed_run_id=str(run_id),
        governed_task_id="task_p23_other",
        task_id=_TASK,
    )


def test_rotation_refused_without_an_active_execution() -> None:
    assert not resume_root_rotated(
        resolved_execution=str(mint_execution_id()),
        governed_run_id=str(canonical_run_id_for_tests("p23-none")),
        governed_task_id=_TASK,
        task_id=_TASK,
    )


def test_rotation_refused_for_a_resolution_that_is_neither_paused_nor_active(active) -> None:
    run_id, _execution_id = active
    assert not resume_root_rotated(
        resolved_execution=str(mint_execution_id()),
        governed_run_id=str(run_id),
        governed_task_id=_TASK,
        task_id=_TASK,
    )


class _LiveObject:
    """Stands for the process-local invoker/stores: not JSON serializable."""


def test_snapshot_leaves_process_local_metadata_out_and_stays_serializable() -> None:
    process_local = {
        AcpMetadataKey.DECLARATIVE_TOOL_INVOKER.value: _LiveObject(),
        AcpMetadataKey.CHECKPOINT_STORE.value: _LiveObject(),
        AcpMetadataKey.SKILL_HOST_WIRING.value: _LiveObject(),
        AcpMetadataKey.COMPENSATION_QUEUE_STORE.value: _LiveObject(),
        AcpMetadataKey.IDEMPOTENCY_STORE.value: _LiveObject(),
    }
    task = Task(tenant_id="t", user_id="u", message="m", task_id=_TASK, metadata={"keep": "yes", **process_local})
    checkpoint = build_task_checkpoint(task)
    metadata = checkpoint.task_snapshot["metadata"]
    assert metadata == {"keep": "yes"}
    json.dumps(checkpoint.task_snapshot)
    # The live task is untouched: the host keeps its wiring for the current execution.
    assert set(process_local) <= set(task.metadata)


def test_prior_output_trace_summary_survives_the_checkpoint_roundtrip() -> None:
    """A finished node keeps its trace counters across pause and resume (run summary of the resumed run)."""
    from intergrax.contracts.acp_metadata_keys import AcpStructuredDataKey
    from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
    from intergrax.runtime.execution.checkpoint_execution_graph_bridge import ExecutionNode
    from intergrax.runtime.long_running.checkpoint_builder import (
        _execution_result_from_tree_prior,
        _trace_summary_for_checkpoint,
    )
    from intergrax.runtime.long_running.execution_tree_checkpoint import ExecutionPriorOutput

    run_id = canonical_run_id_for_tests("p23-trace")
    execution = AgentExecutionResult(
        agent_id="a1",
        run_id=run_id,
        status=AgentExecutionStatus.COMPLETED,
        summary="done",
        structured_data={
            AcpStructuredDataKey.TRACE_SUMMARY: {"total_steps": 3, "total_tool_calls": 2, "nested": {"x": 1}}
        },
    )
    summary = _trace_summary_for_checkpoint(execution)
    assert summary == {"total_steps": 3, "total_tool_calls": 2}
    prior = ExecutionPriorOutput(agent_id="a1", summary="done", status="completed", trace_summary=summary)
    restored = _execution_result_from_tree_prior(prior, run_id=run_id, node=ExecutionNode(node_id="n1", agent_id="a1"))
    assert restored.structured_data[AcpStructuredDataKey.TRACE_SUMMARY] == summary


def _rotated_resume_task(*, continuation_task_id):
    """Pause a task on a continuation of ``continuation_task_id``; return what resolution needs."""
    from intergrax.contracts.execution_identity import mint_run_id
    from tests.unit.runtime.human.test_g5c2b1_governed_continuation_grant import (
        ATTEMPT_ID,
        CONTINUATION_1,
        SCOPE_1,
        TASK_ID,
        _apply_governed_pause,
        _continuation_request,
        _task,
    )

    run_id = mint_run_id()
    task = _task()
    assert task.task_id == TASK_ID
    continuation = _continuation_request(
        continuation_request_id=CONTINUATION_1,
        side_effect_scope_id=SCOPE_1,
        task_id=continuation_task_id,
        run_id=run_id,
    )
    pause = _apply_governed_pause(task, continuation)
    return task, pause, run_id, ATTEMPT_ID


def _resolve_in_rotated_execution(task, pause, run_id, attempt_id):
    from intergrax.contracts.human_approver import local_development_approver_evidence
    from intergrax.runtime.human.models import HumanResponseVerdict
    from intergrax.runtime.human.pause import HumanPauseCoordinator

    new_execution = mint_execution_id()
    token = bind_active_execution_identity(run_id=run_id, attempt_id=attempt_id, execution_id=new_execution)
    try:
        return HumanPauseCoordinator.resolve_human_response(
            task,
            HumanResponseVerdict.APPROVE,
            approver=local_development_approver_evidence(tenant_id="t1"),
            pause_id=pause.pause_id,
            human_request_id=pause.human_request_id,
            run_id=run_id,
            attempt_id=attempt_id,
            execution_id=new_execution,
        )
    finally:
        reset_active_execution_identity(token)


def test_pause_call_site_accepts_a_rotated_root_for_the_same_task() -> None:
    from tests.unit.runtime.human.test_g5c2b1_governed_continuation_grant import TASK_ID

    task, pause, run_id, attempt_id = _rotated_resume_task(continuation_task_id=TASK_ID)
    assert _resolve_in_rotated_execution(task, pause, run_id, attempt_id) is not None


def test_pause_call_site_refuses_a_rotated_root_for_a_continuation_of_another_task() -> None:
    from intergrax.runtime.human.pause import HumanApprovalResolutionError
    from tests.unit.runtime.human.test_g5c2b1_governed_continuation_grant import TASK_OTHER

    task, pause, run_id, attempt_id = _rotated_resume_task(continuation_task_id=TASK_OTHER)
    with pytest.raises(HumanApprovalResolutionError, match="governed continuation execution_id mismatch"):
        _resolve_in_rotated_execution(task, pause, run_id, attempt_id)
