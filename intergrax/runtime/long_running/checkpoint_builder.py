# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Build and apply RuntimeCheckpoint snapshots (Phase G.1–G.2, Appendix B.01–B.02)."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import uuid4

from intergrax.contracts.acp_metadata_keys import AcpMetadataKey, AcpStructuredDataKey
from intergrax.contracts.agent_execution_result import (
    AgentExecutionResult,
    AgentExecutionStatus,
)
from intergrax.contracts.execution_identity import (
    AttemptId,
    ExecutionId,
    RunId,
    require_active_execution_id,
    require_active_execution_identity,
    validate_task_id,
)
from intergrax.contracts.execution_phase import ExecutionPhase
from intergrax.runtime.execution.active_execution_resume import (
    peek_active_execution_resume_plan,
)
from intergrax.runtime.execution.checkpoint_execution_graph_bridge import (
    ExecutionGraph,
    ExecutionNode,
    ExecutionNodeStatus,
    NexusPlan,
)
from intergrax.runtime.long_running.execution_tree_checkpoint import (
    ExecutionCheckpointStatus,
    ExecutionPriorOutput,
    ExecutionTreeRecorder,
    ExecutionTreeResumePlan,
    ExecutionTreeSnapshot,
    build_execution_tree_resume_plan,
)
from intergrax.runtime.long_running.models import TaskCheckpoint
from intergrax.runtime.long_running.runtime_checkpoint import (
    PLAN_SNAPSHOT_KEY,
    PendingDecision,
    RuntimeCheckpoint,
)
from intergrax.runtime.task.task import Task
from intergrax.runtime.task.task_contract import HumanApprovalResolution
from intergrax.utils.time_provider import SystemTimeProvider


@dataclass(frozen=True, slots=True)
class _GraphNodeRecoveryState:
    status: ExecutionNodeStatus
    prior_output: AgentExecutionResult | None
    skip_legacy: bool


def resolve_task_runtime_checkpoint(task: Task) -> RuntimeCheckpoint | None:
    return task.runtime.orchestration.runtime_checkpoint


# Task metadata entries that are live host handles (stores, invokers), not durable task state. A host
# attaches them to the task at intake and re-injects them on every execution, so a snapshot omits them.
_PROCESS_LOCAL_METADATA_KEYS = frozenset(
    {
        AcpMetadataKey.DECLARATIVE_TOOL_INVOKER.value,
        AcpMetadataKey.CHECKPOINT_STORE.value,
        AcpMetadataKey.SKILL_HOST_WIRING.value,
        AcpMetadataKey.COMPENSATION_QUEUE_STORE.value,
        AcpMetadataKey.IDEMPOTENCY_STORE.value,
    }
)


def _durable_task_snapshot(task: Task) -> dict[str, object]:
    if _PROCESS_LOCAL_METADATA_KEYS.isdisjoint(task.metadata):
        return task.model_dump(mode="json")
    durable_metadata = {k: v for k, v in task.metadata.items() if k not in _PROCESS_LOCAL_METADATA_KEYS}
    return task.model_copy(update={"metadata": durable_metadata}).model_dump(mode="json")


def build_task_checkpoint(
    task: Task,
    *,
    progress_message: str = "",
    resume_token: str | None = None,
    runtime: RuntimeCheckpoint | None = None,
) -> TaskCheckpoint:
    token = resume_token or task.runtime.orchestration.resume_token or f"rt_{uuid4().hex[:20]}"
    return TaskCheckpoint(
        task_id=task.task_id,
        tenant_id=task.tenant_id,
        resume_token=token,
        task_state=task.state,
        task_snapshot=_durable_task_snapshot(task),
        progress_message=progress_message,
        notify_channel=task.options.long_running.notify_channel,
        created_at_utc=SystemTimeProvider.utc_now().isoformat(),
        runtime=runtime,
    )


def _checkpoint_plan_revision(
    graph_snapshot: dict[str, object],
    previous: RuntimeCheckpoint | None,
) -> int | None:
    """Highest plan revision seen for this graph; a rebuilt graph without one does not lower it."""
    # Read from the dump: graphs of writers without plan revisions have no such key.
    current = graph_snapshot.get("plan_revision")
    known = [current if isinstance(current, int) else None, previous.plan_revision if previous else None]
    return max((revision for revision in known if revision is not None), default=None)


def _invalidated_nodes(
    graph: ExecutionGraph,
    graph_snapshot: dict[str, object],
    previous: RuntimeCheckpoint | None,
    tree: ExecutionTreeSnapshot,
) -> dict[str, str]:
    """Nodes a plan revision invalidated that have not completed again."""
    superseded = graph_snapshot.get("superseded_results")
    revised: set[object] = (
        {item.get("node_id") for item in superseded if isinstance(item, dict)}
        if isinstance(superseded, list)
        else set()
    )
    carried = previous.invalidated_nodes if previous else {}
    invalidated: dict[str, str] = {}
    for node in graph.nodes:
        if node.status in (ExecutionNodeStatus.COMPLETED, ExecutionNodeStatus.SKIPPED):
            continue
        if node.node_id in revised:
            entry = tree.entry_by_graph_node_id(node.node_id)
            stale = entry is not None and entry.status is ExecutionCheckpointStatus.COMPLETED
            invalidated[node.node_id] = str(entry.execution_id) if entry is not None and stale else ""
        elif node.node_id in carried:
            invalidated[node.node_id] = carried[node.node_id]
    return invalidated


def _is_invalidated(node_id: str, runtime: RuntimeCheckpoint) -> bool:
    """True while the newest recorded execution of the node is still the invalidated one."""
    stale = runtime.invalidated_nodes.get(node_id)
    if stale is None:
        return False
    entry = runtime.execution_tree.entry_by_graph_node_id(node_id)
    return entry is None or str(entry.execution_id) == stale


def build_runtime_checkpoint(
    task: Task,
    *,
    run_id: RunId,
    attempt_id: AttemptId,
    plan: NexusPlan | None = None,
    graph: ExecutionGraph | None = None,
    last_execution: AgentExecutionResult | None = None,
    execution_tree: ExecutionTreeSnapshot | None = None,
) -> RuntimeCheckpoint:
    task_id = validate_task_id(task.task_id)
    from_task = resolve_task_runtime_checkpoint(task)

    node_states: dict[str, str] = {}
    prior_outputs: dict[str, dict[str, str]] = {}
    if graph is not None:
        for node in graph.nodes:
            node_states[node.node_id] = node.status.value
            if node.execution_result is not None:
                prior_outputs[node.node_id] = {
                    "agent_id": node.execution_result.agent_id,
                    "summary": node.execution_result.summary,
                    "status": node.execution_result.status.value,
                }

    plan_id = (plan.plan_id if plan else None) or task.runtime.orchestration.plan_id
    graph_id = (graph.graph_id if graph else None) or task.runtime.orchestration.graph_id
    graph_node_id = None
    if last_execution is not None and graph is not None:
        for node in graph.nodes:
            if node.execution_result is last_execution or (
                node.agent_id == last_execution.agent_id and node.status == ExecutionNodeStatus.PENDING
            ):
                graph_node_id = node.node_id
                break
        if graph_node_id is None and graph.nodes:
            graph_node_id = graph.nodes[-1].node_id

    plan_snapshot = plan.model_dump(mode="json") if plan is not None else None
    graph_snapshot = graph.model_dump(mode="json") if graph is not None else None
    pending_decisions = _collect_pending_decisions(task, last_execution)
    resolved_tree = execution_tree
    if resolved_tree is None and from_task is not None:
        resolved_tree = from_task.execution_tree
    if resolved_tree is None:
        root_execution_id = require_active_execution_id()
        resolved_tree = ExecutionTreeRecorder.start_root(
            task_id=task_id,
            run_id=run_id,
            attempt_id=attempt_id,
            root_execution_id=root_execution_id,
        ).snapshot
    resolved_tree.validate_for_task(task_id=task_id, run_id=run_id)
    if resolved_tree.attempt_id != attempt_id:
        raise ValueError(
            "execution tree attempt_id mismatch with active checkpoint attempt: "
            f"{resolved_tree.attempt_id!r} != {attempt_id!r}"
        )

    base_fields: dict[str, object] = {
        "run_id": run_id,
        "attempt_id": attempt_id,
        "execution_tree": resolved_tree,
        "plan_id": plan_id,
        "graph_id": graph_id,
        "graph_node_id": graph_node_id,
        "pending_decisions": pending_decisions,
        "agent_id": last_execution.agent_id if last_execution else task.agent_id,
    }
    if graph is not None and graph_snapshot is not None:
        previous = from_task if from_task is not None and from_task.graph_id == graph.graph_id else None
        base_fields["plan_revision"] = _checkpoint_plan_revision(graph_snapshot, previous)
        base_fields["invalidated_nodes"] = _invalidated_nodes(graph, graph_snapshot, previous, resolved_tree)
        base_fields["node_states"] = node_states
        base_fields["prior_node_outputs"] = prior_outputs
        base_fields["graph_snapshot"] = graph_snapshot
    if plan is not None:
        base_fields["plan_snapshot"] = plan_snapshot
    if last_execution is not None and last_execution.human_request is not None:
        base_fields["paused_phase"] = ExecutionPhase.HUMAN_APPROVAL.value
        base_fields["pending_human_request"] = last_execution.human_request.model_dump()
    if from_task is not None:
        merged = from_task.model_dump(mode="json")
        merged.update(base_fields)
        runtime = RuntimeCheckpoint.model_validate(merged)
    else:
        runtime = RuntimeCheckpoint.model_validate(base_fields)
    runtime.validate_canonical()
    return runtime


def apply_runtime_checkpoint_to_task(task: Task, runtime: RuntimeCheckpoint) -> None:
    runtime.validate_canonical()
    if runtime.plan_id:
        task.runtime.orchestration.plan_id = runtime.plan_id
    if runtime.graph_id:
        task.runtime.orchestration.graph_id = runtime.graph_id
    if runtime.plan_snapshot:
        task.metadata[PLAN_SNAPSHOT_KEY] = runtime.plan_snapshot
    task.runtime.orchestration.runtime_checkpoint = runtime
    task.sync_metadata()


def _trace_summary_for_checkpoint(execution: AgentExecutionResult) -> dict[str, int | str | None] | None:
    """Scalar trace counters of a finished node, kept so a resumed run reports its pre-pause agents."""
    raw = execution.structured_data.get(AcpStructuredDataKey.TRACE_SUMMARY)
    if not isinstance(raw, dict):
        return None
    scalars = {
        k: v for k, v in raw.items() if isinstance(k, str) and isinstance(v, (int, str)) and not isinstance(v, bool)
    }
    return scalars or None


def _execution_result_from_tree_prior(
    prior: ExecutionPriorOutput,
    *,
    run_id: RunId,
    node: ExecutionNode,
) -> AgentExecutionResult:
    return AgentExecutionResult(
        agent_id=prior.agent_id,
        run_id=run_id,
        status=_status_from_summary(prior.status),
        summary=prior.summary,
        structured_data=(
            {AcpStructuredDataKey.TRACE_SUMMARY: dict(prior.trace_summary)} if prior.trace_summary else {}
        ),
    )


def _execution_result_from_legacy_prior(
    prior: dict[str, str],
    *,
    run_id: RunId,
    node: ExecutionNode,
) -> AgentExecutionResult:
    return AgentExecutionResult(
        agent_id=str(prior.get("agent_id") or node.agent_id or ""),
        run_id=run_id,
        status=_status_from_summary(prior.get("status")),
        summary=str(prior.get("summary") or ""),
    )


def _tree_status_to_node_status(
    tree_status: ExecutionCheckpointStatus,
) -> ExecutionNodeStatus:
    if tree_status is ExecutionCheckpointStatus.COMPLETED:
        return ExecutionNodeStatus.COMPLETED
    if tree_status is ExecutionCheckpointStatus.FAILED:
        return ExecutionNodeStatus.FAILED
    return ExecutionNodeStatus.PENDING


def resolve_graph_node_recovery_state(
    node: ExecutionNode,
    runtime: RuntimeCheckpoint,
    *,
    run_id: RunId,
) -> _GraphNodeRecoveryState:
    if _is_invalidated(node.node_id, runtime):
        return _GraphNodeRecoveryState(status=ExecutionNodeStatus.PENDING, prior_output=None, skip_legacy=True)
    tree_entry = runtime.execution_tree.entry_by_graph_node_id(node.node_id)
    if tree_entry is not None:
        if tree_entry.status is ExecutionCheckpointStatus.COMPLETED:
            if tree_entry.prior_output is None:
                raise ValueError(
                    f"execution tree COMPLETED entry missing canonical prior_output for graph node {node.node_id!r}"
                )
            if tree_entry.prior_output.status == AgentExecutionStatus.NEEDS_INPUT.value:
                return _GraphNodeRecoveryState(
                    status=ExecutionNodeStatus.PENDING,
                    prior_output=None,
                    skip_legacy=True,
                )
            return _GraphNodeRecoveryState(
                status=ExecutionNodeStatus.COMPLETED,
                prior_output=_execution_result_from_tree_prior(
                    tree_entry.prior_output,
                    run_id=run_id,
                    node=node,
                ),
                skip_legacy=True,
            )
        if tree_entry.status is ExecutionCheckpointStatus.INTERRUPTED:
            return _GraphNodeRecoveryState(
                status=ExecutionNodeStatus.PENDING,
                prior_output=None,
                skip_legacy=True,
            )
        restored_output = (
            _execution_result_from_tree_prior(
                tree_entry.prior_output,
                run_id=run_id,
                node=node,
            )
            if tree_entry.prior_output is not None
            else None
        )
        return _GraphNodeRecoveryState(
            status=_tree_status_to_node_status(tree_entry.status),
            prior_output=restored_output,
            skip_legacy=True,
        )

    status = node.status
    status_raw = runtime.node_states.get(node.node_id)
    if status_raw:
        try:
            status = ExecutionNodeStatus(status_raw)
        except ValueError:
            pass

    prior_output = None
    prior = runtime.prior_node_outputs.get(node.node_id)
    if prior:
        prior_output = _execution_result_from_legacy_prior(
            prior,
            run_id=run_id,
            node=node,
        )
    return _GraphNodeRecoveryState(
        status=status,
        prior_output=prior_output,
        skip_legacy=False,
    )


def apply_runtime_checkpoint_to_graph(
    graph: ExecutionGraph,
    runtime: RuntimeCheckpoint,
    prior_outputs: dict[str, AgentExecutionResult],
    *,
    run_id: RunId,
) -> None:
    runtime.validate_canonical()
    runtime.execution_tree.validate_for_task(
        task_id=validate_task_id(graph.task_id),
        run_id=run_id,
    )
    if runtime.graph_snapshot and not runtime.node_states:
        restored = ExecutionGraph.model_validate(runtime.graph_snapshot)
        for node in graph.nodes:
            if runtime.execution_tree.entry_by_graph_node_id(node.node_id) is not None:
                continue
            source = restored.node_by_id(node.node_id)
            node.status = source.status
            if source.execution_result is not None:
                node.execution_result = source.execution_result
                prior_outputs[node.node_id] = source.execution_result

    for node in graph.nodes:
        if _is_invalidated(node.node_id, runtime):
            node.execution_result = None
            prior_outputs.pop(node.node_id, None)
        recovery = resolve_graph_node_recovery_state(node, runtime, run_id=run_id)
        node.status = recovery.status
        if recovery.prior_output is not None:
            prior_outputs[node.node_id] = recovery.prior_output
            if recovery.status in (
                ExecutionNodeStatus.COMPLETED,
                ExecutionNodeStatus.SKIPPED,
            ):
                node.execution_result = recovery.prior_output
            elif recovery.skip_legacy:
                node.execution_result = None
        elif recovery.skip_legacy:
            node.execution_result = None


def should_skip_graph_node(
    node: ExecutionNode,
    *,
    checkpoint: RuntimeCheckpoint | None,
    prior_outputs: dict[str, AgentExecutionResult],
) -> bool:
    resume_binding = peek_active_execution_resume_plan()
    if resume_binding is not None:
        plan = resume_binding.plan
        if node.node_id in plan.resume_graph_node_ids:
            return False
        if node.node_id in plan.skip_graph_node_ids:
            return node.node_id in prior_outputs
    if checkpoint is None:
        return False
    tree_entry = checkpoint.execution_tree.entry_by_graph_node_id(node.node_id)
    if tree_entry is not None:
        if tree_entry.status is not ExecutionCheckpointStatus.COMPLETED:
            return False
        if tree_entry.prior_output is None:
            return False
        if tree_entry.prior_output.status == AgentExecutionStatus.NEEDS_INPUT.value:
            return False
        return node.node_id in prior_outputs
    if node.status not in (
        ExecutionNodeStatus.COMPLETED,
        ExecutionNodeStatus.SKIPPED,
    ):
        return False
    return node.node_id in prior_outputs


def _status_from_summary(raw: str | None) -> AgentExecutionStatus:
    if raw == AgentExecutionStatus.NEEDS_INPUT.value:
        return AgentExecutionStatus.NEEDS_INPUT
    if raw == AgentExecutionStatus.FAILED.value:
        return AgentExecutionStatus.FAILED
    return AgentExecutionStatus.COMPLETED


def _collect_pending_decisions(
    task: Task,
    last_execution: AgentExecutionResult | None,
) -> list[PendingDecision]:
    pending: list[PendingDecision] = []
    if last_execution is not None and last_execution.human_request is not None:
        pending.append(
            PendingDecision(
                type="human_request",
                agent_id=last_execution.agent_id,
                payload=last_execution.human_request.model_dump(mode="json"),
            )
        )
    human_request = task.runtime.governance.human_request
    if human_request is not None:
        pending.append(
            PendingDecision(
                type="human_request",
                agent_id=task.agent_id or "",
                payload=human_request.model_dump(mode="json"),
            )
        )
    return pending


def should_skip_uaep_step(
    *,
    step_index: int,
    step_id: str,
    checkpoint: RuntimeCheckpoint | None,
    approval: HumanApprovalResolution | None,
) -> bool:
    if checkpoint is None or approval is None:
        return False
    if checkpoint.uaep_step_index != step_index:
        return False
    if checkpoint.uaep_step_id and checkpoint.uaep_step_id != step_id:
        return False
    if checkpoint.uaep_step_cursor is not None and not checkpoint.uaep_step_completed:
        return False
    return checkpoint.last_step_output is not None


def should_resume_uaep_step(
    *,
    step_index: int,
    step_id: str,
    checkpoint: RuntimeCheckpoint | None,
    approval: HumanApprovalResolution | None,
) -> bool:
    if checkpoint is None or approval is None:
        return False
    if checkpoint.uaep_step_index != step_index:
        return False
    if checkpoint.uaep_step_id and checkpoint.uaep_step_id != step_id:
        return False
    if checkpoint.uaep_step_completed:
        return False
    return checkpoint.uaep_step_cursor is not None


def build_task_checkpoint_resume_plan(
    task: Task,
    checkpoint: TaskCheckpoint,
    *,
    active_attempt_id: AttemptId,
    active_root_execution_id: ExecutionId,
) -> ExecutionTreeResumePlan:
    runtime = checkpoint.runtime
    if runtime is None:
        raise ValueError(f"checkpoint {checkpoint.checkpoint_id!r} missing canonical execution identity")
    return build_execution_tree_resume_plan(
        runtime.execution_tree,
        task_id=validate_task_id(task.task_id),
        run_id=runtime.run_id,
        new_attempt_id=active_attempt_id,
        new_root_execution_id=active_root_execution_id,
    )


def _prepare_task_for_checkpoint_resume(
    task: Task,
    checkpoint: TaskCheckpoint,
    *,
    active_attempt_id: AttemptId,
    active_root_execution_id: ExecutionId,
    resume_plan: ExecutionTreeResumePlan | None = None,
) -> tuple[RuntimeCheckpoint, ExecutionTreeResumePlan]:
    runtime = checkpoint.runtime
    if runtime is None:
        raise ValueError(f"checkpoint {checkpoint.checkpoint_id!r} missing canonical execution identity")
    plan = resume_plan or build_task_checkpoint_resume_plan(
        task,
        checkpoint,
        active_attempt_id=active_attempt_id,
        active_root_execution_id=active_root_execution_id,
    )
    resumed_runtime = runtime.model_copy(
        update={
            "attempt_id": active_attempt_id,
            "execution_tree": plan.active_snapshot,
        }
    )
    resumed_runtime.validate_canonical()
    apply_runtime_checkpoint_to_task(task, resumed_runtime)
    return resumed_runtime, plan


def prepare_task_for_checkpoint_resume(
    task: Task,
    checkpoint: TaskCheckpoint,
    *,
    active_attempt_id: AttemptId,
    active_root_execution_id: ExecutionId,
    resume_plan: ExecutionTreeResumePlan | None = None,
) -> RuntimeCheckpoint:
    resumed_runtime, _ = _prepare_task_for_checkpoint_resume(
        task,
        checkpoint,
        active_attempt_id=active_attempt_id,
        active_root_execution_id=active_root_execution_id,
        resume_plan=resume_plan,
    )
    return resumed_runtime


def snapshot_active_execution_tree(
    recorder: ExecutionTreeRecorder,
) -> ExecutionTreeSnapshot:
    return recorder.snapshot


def reconcile_runtime_checkpoint_governance_pause_entries(task: Task) -> None:
    """Reclassify legacy COMPLETED+needs_input tree slots as INTERRUPTED for replay."""
    existing = resolve_task_runtime_checkpoint(task)
    if existing is None:
        return
    updated_entries: list = []
    changed = False
    for entry in existing.execution_tree.entries:
        if (
            entry.status is ExecutionCheckpointStatus.COMPLETED
            and entry.prior_output is not None
            and entry.prior_output.status == AgentExecutionStatus.NEEDS_INPUT.value
        ):
            updated_entries.append(
                entry.model_copy(update={"status": ExecutionCheckpointStatus.INTERRUPTED}),
            )
            changed = True
        else:
            updated_entries.append(entry)
    if not changed:
        return
    tree = existing.execution_tree.model_copy(update={"entries": updated_entries})
    task.runtime.orchestration.runtime_checkpoint = existing.model_copy(
        update={"execution_tree": tree},
    )


def materialize_task_runtime_checkpoint_for_active_execution(
    task: Task,
) -> RuntimeCheckpoint:
    """Build or validate canonical RuntimeCheckpoint on task under active EE identity."""
    task_id = validate_task_id(task.task_id)
    run_id, attempt_id = require_active_execution_identity()
    existing = resolve_task_runtime_checkpoint(task)
    if existing is not None:
        existing.validate_canonical()
        if existing.run_id != run_id or existing.attempt_id != attempt_id:
            raise ValueError(
                "task runtime checkpoint identity mismatch with active execution: "
                f"run {existing.run_id!r}/{existing.attempt_id!r} "
                f"!= active {run_id!r}/{attempt_id!r}"
            )
        existing.execution_tree.validate_for_task(task_id=task_id, run_id=run_id)
        return existing
    runtime = build_runtime_checkpoint(
        task,
        run_id=run_id,
        attempt_id=attempt_id,
    )
    apply_runtime_checkpoint_to_task(task, runtime)
    return runtime


def mark_task_runtime_execution_tree_interrupted_for_pause(task: Task) -> None:
    """Refresh active execution tree to INTERRUPTED before durable governance pause."""
    runtime = resolve_task_runtime_checkpoint(task)
    if runtime is None:
        raise ValueError(
            "governed durable pause requires canonical task runtime checkpoint",
        )
    run_id, attempt_id = require_active_execution_identity()
    if runtime.run_id != run_id or runtime.attempt_id != attempt_id:
        raise ValueError(
            "task runtime checkpoint identity mismatch at pause boundary: "
            f"run {runtime.run_id!r}/{runtime.attempt_id!r} "
            f"!= active {run_id!r}/{attempt_id!r}"
        )
    recorder = ExecutionTreeRecorder.from_snapshot(runtime.execution_tree)
    recorder.mark_running_interrupted()
    refreshed = build_runtime_checkpoint(
        task,
        run_id=run_id,
        attempt_id=attempt_id,
        execution_tree=recorder.snapshot,
    )
    apply_runtime_checkpoint_to_task(task, refreshed)


def sync_execution_tree_to_task(
    task: Task,
    recorder: ExecutionTreeRecorder,
) -> None:
    run_id, attempt_id = require_active_execution_identity()
    existing = resolve_task_runtime_checkpoint(task)
    if existing is None:
        runtime = build_runtime_checkpoint(
            task,
            run_id=run_id,
            attempt_id=attempt_id,
            execution_tree=recorder.snapshot,
        )
        apply_runtime_checkpoint_to_task(task, runtime)
        return
    task.runtime.orchestration.runtime_checkpoint = existing.model_copy(update={"execution_tree": recorder.snapshot})


def record_graph_node_completion(
    recorder: ExecutionTreeRecorder,
    *,
    execution_id: ExecutionId,
    node: ExecutionNode,
    execution: AgentExecutionResult,
) -> None:
    prior_output = ExecutionPriorOutput(
        agent_id=execution.agent_id,
        summary=execution.summary,
        status=execution.status.value,
        graph_node_id=node.node_id,
        trace_summary=_trace_summary_for_checkpoint(execution),
    )
    # A node that failed validation keeps a COMPLETED agent execution; the node outcome decides, or a
    # resume would skip the failed node as completed.
    if execution.status is AgentExecutionStatus.FAILED or node.status is ExecutionNodeStatus.FAILED:
        recorder.record_failed(execution_id, prior_output=prior_output)
    elif execution.status is AgentExecutionStatus.NEEDS_INPUT:
        recorder.record_interrupted(execution_id, prior_output=prior_output)
    else:
        recorder.record_completed(execution_id, prior_output=prior_output)
