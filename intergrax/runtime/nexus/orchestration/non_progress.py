# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Non-progress detection over recorded facts of one run (IIS-W3-06).

Progress is new evidence, a newly satisfied criterion or a long operation still running. No
wall-clock time is read. Nothing here plans, charges budget or changes task state: the caller
takes an alternative through ``consume_replan`` or stops with the verdict.

The history lives in ``plan_metadata`` of the accepted plan (:class:`PlanRevisionContext`), so
it follows the plan through revisions and checkpoint restore.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, MutableMapping, Sequence
from dataclasses import replace
from typing import Any

from pydantic import TypeAdapter

from intergrax.contracts.agent_run_trace import GatewayCallStatus, ToolCallRecord
from intergrax.contracts.canonical_payload_hash import stable_payload_hash
from intergrax.contracts.external_operation_cancellation import (
    ExternalOperationPhysicalState,
    ExternalOperationState,
)
from intergrax.contracts.progress_verdict import (
    NonProgressKind,
    PlanningOverhead,
    ProgressAction,
    ProgressObservation,
    ProgressVerdict,
    ToolAttemptFact,
)
from intergrax.runtime.nexus.artifacts.citation import comparable_evidence
from intergrax.runtime.nexus.execution.execution_graph import ExecutionGraph, ExecutionNodeStatus
from intergrax.runtime.nexus.orchestration.goal_completion import CriterionStatus, GoalCompletionProjection
from intergrax.runtime.nexus.planning.plan_loop_models import PlanLoopPolicy
from intergrax.runtime.nexus.planning.plan_revision import (
    PLAN_REVISION_CONTEXT_METADATA_KEY,
    PlanRevisionContext,
)
from intergrax.runtime.nexus.planning.task_planner import NexusPlan, PlanStep
from intergrax.runtime.tools.tool_operation_recovery import is_stalled_running_external_operation

PROGRESS_HISTORY_PLAN_METADATA_KEY = "progress_history.v1"
PROGRESS_VERDICT_METADATA_KEY = "progress_verdict.v1"


def plan_signature(plan: NexusPlan) -> str:
    """Digest of the work a plan asks for; step ids, plan id and estimates do not count."""

    steps = {step.step_id: step for step in plan.steps}
    known: dict[str, str] = {}

    def _step(step: PlanStep, path: frozenset[str]) -> str:
        cached = known.get(step.step_id)
        if cached is not None:
            return cached
        inner = path | {step.step_id}
        depends = sorted(
            _step(steps[item], inner) if item in steps and item not in inner else item for item in step.depends_on
        )
        known[step.step_id] = stable_payload_hash(
            {
                "agent_id": step.agent_id,
                "capability": step.capability,
                "description": " ".join(step.description.split()).casefold(),
                "depends_on": depends,
                "delegation": None if step.delegation is None else step.delegation.model_dump(mode="json"),
                "inputs": sorted(step.inputs),
                "outputs": sorted(step.outputs),
            }
        )
        return known[step.step_id]

    return stable_payload_hash({"steps": sorted(_step(step, frozenset()) for step in plan.steps)})


def node_evidence(graph: ExecutionGraph) -> tuple[str, ...]:
    """
    One digest per completed node: who did which kind of work and what it recorded.

    Summaries and free-text output are left out: a reworded answer is not new evidence.
    """

    digests = {
        stable_payload_hash(
            {
                "agent_id": node.agent_id,
                "capability": node.capability,
                "evidence": [comparable_evidence(entry) for entry in node.execution_result.evidence],
                "artifacts": node.execution_result.artifacts,
            }
        )
        for node in graph.nodes
        if node.status is ExecutionNodeStatus.COMPLETED and node.execution_result is not None
    }
    return tuple(sorted(digests))


def tool_attempts_from_records(records: Iterable[ToolCallRecord]) -> tuple[ToolAttemptFact, ...]:
    """
    Facts from trace records, which hold no result digest.

    A succeeded call is left out: whether it returned something new is unknown.
    """

    return tuple(
        ToolAttemptFact(operation=record.tool_id, arguments_digest=record.args_digest)
        for record in records
        if record.args_digest and record.status is not GatewayCallStatus.SUCCEEDED
    )


def running_operation_ids(
    states: Iterable[ExternalOperationState],
    *,
    parent_execution_deadline_exceeded: bool,
) -> tuple[str, ...]:
    """Long operations that are running and not stalled by the existing rule."""

    return tuple(
        state.operation_id
        for state in states
        if state.physical_state is ExternalOperationPhysicalState.RUNNING
        and not is_stalled_running_external_operation(
            state,
            parent_execution_deadline_exceeded=parent_execution_deadline_exceeded,
        )
    )


def _progress_flags(history: Sequence[ProgressObservation]) -> list[bool]:
    """Whether each observation added something over all earlier ones."""

    seen_evidence: set[str] = set()
    satisfied: set[str] = set()
    flags: list[bool] = []
    for item in history:
        evidence = set(item.evidence)
        # A raw output digest differs with any timestamp or id, so only a judged result counts as
        # progress; a raw one still ends the repeat streak of its own call.
        evidence.update(
            found
            for attempt in item.tool_attempts
            if attempt.verdict is not None and (found := attempt.accepted_evidence)
        )
        criteria = set(item.satisfied_criteria or ())
        flags.append(bool(evidence - seen_evidence or criteria - satisfied or item.running_operations))
        seen_evidence |= evidence
        satisfied |= criteria
    return flags


def _repeated_tool_call(history: Sequence[ProgressObservation], tolerated: int) -> str | None:
    """A call of the latest observation repeated without new evidence beyond ``tolerated``."""

    streaks: dict[tuple[str, str], int] = {}
    evidence: dict[tuple[str, str], set[str]] = {}
    for item in history:
        for attempt in item.tool_attempts:
            key = (attempt.operation, attempt.arguments_digest)
            found = attempt.accepted_evidence
            fresh = found is not None and found not in evidence.setdefault(key, set())
            streaks[key] = 0 if key not in streaks or fresh else streaks[key] + 1
            if found is not None:
                evidence.setdefault(key, set()).add(found)
    latest = history[-1]
    if latest.running_operations:
        return None
    for attempt in latest.tool_attempts:
        if streaks[(attempt.operation, attempt.arguments_digest)] > tolerated:
            return f"tool:{attempt.operation}:{attempt.arguments_digest}"
    return None


def planning_overhead(history: Sequence[ProgressObservation]) -> PlanningOverhead:
    admitted = [item for item in history if item.admitted]
    attempts = [item.planning_attempts for item in admitted]
    latencies = [item.planning_latency_ms for item in admitted]
    return PlanningOverhead(
        planning_attempts=None if not attempts or None in attempts else sum(filter(None, attempts)),
        revisions=max(0, len({(item.plan_id, item.plan_revision) for item in history}) - 1),
        planning_latency_ms=None if not latencies or None in latencies else sum(filter(None, latencies)),
    )


def assess_progress(history: Sequence[ProgressObservation], policy: PlanLoopPolicy) -> ProgressVerdict:
    """Verdict on the latest observation of ``history``."""

    overhead = planning_overhead(history)
    if not history:
        return ProgressVerdict(action=ProgressAction.CONTINUE, planning=overhead)

    flags = _progress_flags(history)
    # Count only since the last progress or the last alternative: each gets its own chance.
    start = max(
        (index for index, item in enumerate(history) if flags[index] or item.alternative_for is not None),
        default=0,
    )
    window = history[start:]
    plans = [item for item in window if item.admitted or item is window[0]]
    latest_plan = plans[-1]
    repeats = sum(item.plan_signature == latest_plan.plan_signature for item in plans[:-1])
    revisions = len({(item.plan_id, item.plan_revision) for item in window}) - 1

    kind: NonProgressKind | None = None
    element = _repeated_tool_call(history, policy.max_identical_tool_retries)
    if element is not None:
        kind = NonProgressKind.IDENTICAL_TOOL_RETRY
    elif flags[-1] and len(history) > 1:
        kind = None
    elif repeats > policy.max_same_plan_repeats:
        kind = NonProgressKind.REPEATED_PLAN
        element = f"plan:{latest_plan.plan_signature}"
    elif revisions >= policy.max_revisions_without_progress:
        kind = NonProgressKind.REVISIONS_WITHOUT_PROGRESS
        element = f"revisions:{latest_plan.plan_id}:{latest_plan.plan_revision}"
    if kind is None:
        return ProgressVerdict(action=ProgressAction.CONTINUE, planning=overhead)

    taken = [item.alternative_for for item in history if item.alternative_for is not None]
    exhausted = element in taken or len(taken) >= policy.max_replans
    unmet = history[-1].unmet_criteria
    return ProgressVerdict(
        action=ProgressAction.STOP if exhausted else ProgressAction.ALTERNATIVE,
        planning=overhead,
        kind=kind,
        repeated_element=element,
        unmet_criteria=unmet,
        reason=(
            f"non_progress:{kind.value}; repeated={element}; unmet_criteria={','.join(unmet) if unmet else 'unknown'}"
        ),
    )


_HISTORY = TypeAdapter(tuple[ProgressObservation, ...])


def history_from_plan(plan: NexusPlan) -> tuple[ProgressObservation, ...]:
    raw = plan.plan_metadata.get(PROGRESS_HISTORY_PLAN_METADATA_KEY)
    if not raw:
        return ()
    return _HISTORY.validate_json(raw)


def with_history(plan: NexusPlan, history: Sequence[ProgressObservation]) -> NexusPlan:
    encoded = json.dumps([item.to_wire() for item in history])
    return plan.model_copy(
        update={"plan_metadata": {**plan.plan_metadata, PROGRESS_HISTORY_PLAN_METADATA_KEY: encoded}}
    )


def _stored_context(task_metadata: MutableMapping[str, Any]) -> PlanRevisionContext | None:
    return PlanRevisionContext.from_metadata(task_metadata.get(PLAN_REVISION_CONTEXT_METADATA_KEY))


def _write_history(
    task_metadata: MutableMapping[str, Any],
    context: PlanRevisionContext,
    history: Sequence[ProgressObservation],
) -> None:
    task_metadata[PLAN_REVISION_CONTEXT_METADATA_KEY] = replace(
        context, plan=with_history(context.plan, history)
    ).to_metadata()


def observe_graph_progress(
    task_metadata: MutableMapping[str, Any],
    graph: ExecutionGraph,
    *,
    goal_completion: GoalCompletionProjection | None = None,
    tool_attempts: Sequence[ToolAttemptFact] = (),
    running_operations: Sequence[str] = (),
    policy: PlanLoopPolicy | None = None,
) -> ProgressVerdict | None:
    """
    Record the facts of a settled batch and assess them; the graph executor's entry point.

    ``None`` means the run carries no accepted plan context, so nothing is assessed.
    """

    context = _stored_context(task_metadata)
    if context is None:
        return None
    history = history_from_plan(context.plan)
    previous = history[-1] if history else None
    satisfied: tuple[str, ...] | None = None
    if goal_completion is not None:
        satisfied = tuple(
            str(item.criterion_id) for item in goal_completion.criteria if item.status is CriterionStatus.SATISFIED
        )
        unmet = tuple(str(item) for item in goal_completion.remaining_criteria)
    else:
        unmet = () if previous is None else previous.unmet_criteria
    revised = previous is None or (previous.plan_id, previous.plan_revision) != (
        context.plan.plan_id,
        context.plan.revision,
    )
    observation = ProgressObservation(
        plan_id=context.plan.plan_id,
        plan_revision=context.plan.revision,
        plan_signature=plan_signature(context.plan),
        admitted=revised,
        satisfied_criteria=satisfied,
        unmet_criteria=unmet,
        evidence=node_evidence(graph),
        tool_attempts=tuple(tool_attempts),
        running_operations=tuple(running_operations),
        planning_attempts=1 if revised else None,
    )
    history = (*history, observation)
    _write_history(task_metadata, context, history)
    verdict = assess_progress(history, policy or PlanLoopPolicy())
    task_metadata[PROGRESS_VERDICT_METADATA_KEY] = verdict.to_metadata()
    return verdict


def record_alternative(task_metadata: MutableMapping[str, Any], verdict: ProgressVerdict) -> None:
    """Mark the latest observation: the alternative for this verdict was charged and started."""

    context = _stored_context(task_metadata)
    if context is None:
        return
    history = history_from_plan(context.plan)
    if history:
        latest = replace(history[-1], alternative_for=verdict.repeated_element)
        _write_history(task_metadata, context, (*history[:-1], latest))
