# © Artur Czarnecki. All rights reserved.
# Intergrax framework — proprietary and confidential.

"""Host-executed bounded revision at GRAPH_FINAL (ADR-DECISION-002).

The gate alone decides. While it answers a challenge with an ALLOWED revision,
the graph host re-runs the single node that produced the final output and
submits the new output as the next Decision Version. This is not a retry:
run and attempt are unchanged.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import StrEnum

from intergrax.contracts.acp_metadata_keys import AcpMetadataKey
from intergrax.contracts.agent_execution_result import (
    AgentExecutionResult,
    AgentExecutionStatus,
)
from intergrax.contracts.decision_flow_gate import (
    DecisionFlowGate,
    DecisionFlowIdentitySeed,
    DecisionFlowResult,
    DecisionFlowRevisionInput,
    DecisionFlowScope,
)
from intergrax.contracts.decision_identity import DecisionVersion
from intergrax.contracts.decision_lifecycle import (
    DecisionLifecycleStage,
    DecisionLifecycleState,
)
from intergrax.contracts.decision_record import (
    CandidateDecision,
    DecisionLineageRef,
    DecisionVersionLineage,
    candidate_decision,
    candidate_decision_ref,
    decision_lineage_ref,
    validate_decision_artifact_kind,
    validate_decision_branch_id,
)
from intergrax.contracts.decision_revision import (
    DecisionRevisionAuthorization,
    DecisionRevisionDisposition,
    DecisionRevisionState,
    decision_revision_authorization,
    decision_revision_brief,
    decision_revision_checkpoint_state,
    decision_revision_policy,
    validate_resume_revision_policy,
)
from intergrax.contracts.decision_verification import VerificationDisposition
from intergrax.contracts.execution_phase import ExecutionPhase
from intergrax.runtime.cancellation.coordinator import CancellationCoordinator
from intergrax.runtime.decision_flow_host import (
    build_agent_execution_flow_request,
    evaluate_agent_execution_flow,
)
from intergrax.runtime.events.runtime_event import RuntimeEventType
from intergrax.runtime.execution.decision_durable_wire_codec import (
    decode_identity_wire,
    encode_identity_wire,
)
from intergrax.runtime.long_running.checkpoint_builder import resolve_task_runtime_checkpoint
from intergrax.runtime.nexus.execution.evaluator_loop_metadata import evaluator_loop_spec_from_node
from intergrax.runtime.nexus.execution.execution_graph import (
    ExecutionGraph,
    ExecutionNode,
    ExecutionNodeStatus,
)
from intergrax.runtime.nexus.execution.graph_executor import GraphExecutor, RetryCallback
from intergrax.runtime.nexus.orchestration.task_events import NexusRuntimeEventPublisher
from intergrax.runtime.nexus.retry.retry_engine import RetryRecord
from intergrax.runtime.observability.qualification_runtime_trace import RuntimeDiagnosticTracePort
from intergrax.runtime.task.task import Task

DECISION_VERIFICATION_EVENT_PAYLOAD_KEY = "decision_verification.v1"
_CHECKPOINT_SCHEMA = "graph_decision_revision.v1"


@dataclass(frozen=True, slots=True)
class PendingGraphRevision:
    """One authorized GRAPH_FINAL revision that has not been verified to the end.

    ``revised_output`` is None until the producer node finished the revision.
    """

    graph_node_id: str
    max_revisions: int
    revision_number: int
    challenged: CandidateDecision[AgentExecutionResult]
    challenged_transition_index: int
    brief: dict[str, object]
    revised_output: AgentExecutionResult | None = None

    def revision_input(self) -> DecisionFlowRevisionInput[AgentExecutionResult]:
        proposal_ref = candidate_decision_ref(self.challenged)
        return DecisionFlowRevisionInput(
            challenged=self.challenged,
            challenged_lifecycle=DecisionLifecycleState(
                identity=self.challenged.identity,
                stage=DecisionLifecycleStage.REVISION,
                transition_index=self.challenged_transition_index,
            ),
            revision_state=DecisionRevisionState(
                proposal_ref=proposal_ref,
                revision_count=self.revision_number - 1,
            ),
            authorization=DecisionRevisionAuthorization(
                proposal_ref=proposal_ref,
                policy=decision_revision_policy(max_revisions=self.max_revisions),
                revision_number=self.revision_number,
            ),
        )

    def to_checkpoint(self) -> dict[str, object]:
        """JSON-safe form; raises ValueError or TypeError when it cannot be persisted."""
        lineage = self.challenged.lineage
        payload: dict[str, object] = {
            "schema": _CHECKPOINT_SCHEMA,
            "graph_node_id": self.graph_node_id,
            "max_revisions": self.max_revisions,
            "revision_number": self.revision_number,
            "identity": encode_identity_wire(self.challenged.identity),
            "lineage_current": _lineage_ref_wire(lineage.current),
            "lineage_parents": [_lineage_ref_wire(ref) for ref in lineage.parents],
            "artifact_kind": str(self.challenged.artifact.kind),
            "challenged_output": self.challenged.artifact.content.model_dump(mode="json"),
            "challenged_transition_index": self.challenged_transition_index,
            "brief": self.brief,
            "revised_output": (None if self.revised_output is None else self.revised_output.model_dump(mode="json")),
        }
        json.dumps(payload)
        return payload

    @staticmethod
    def from_checkpoint(payload: dict[str, object]) -> PendingGraphRevision:
        if payload.get("schema") != _CHECKPOINT_SCHEMA:
            raise ValueError("unsupported decision revision checkpoint schema")
        revised = payload["revised_output"]
        return PendingGraphRevision(
            graph_node_id=str(payload["graph_node_id"]),
            max_revisions=payload["max_revisions"],
            revision_number=payload["revision_number"],
            challenged=candidate_decision(
                identity=decode_identity_wire(payload["identity"]),
                artifact_kind=validate_decision_artifact_kind(payload["artifact_kind"]),
                payload=AgentExecutionResult.model_validate(payload["challenged_output"]),
                lineage=DecisionVersionLineage(
                    current=_lineage_ref_from_wire(payload["lineage_current"]),
                    parents=tuple(_lineage_ref_from_wire(item) for item in payload["lineage_parents"]),
                ),
            ),
            challenged_transition_index=payload["challenged_transition_index"],
            brief=dict(payload["brief"]),
            revised_output=None if revised is None else AgentExecutionResult.model_validate(revised),
        )


def _lineage_ref_wire(ref: DecisionLineageRef) -> dict[str, object]:
    return {"version": ref.version.value, "branch_id": str(ref.branch_id)}


def _lineage_ref_from_wire(wire: dict[str, object]) -> DecisionLineageRef:
    return decision_lineage_ref(
        DecisionVersion(wire["version"]),
        validate_decision_branch_id(wire["branch_id"]),
    )


def load_pending_graph_revision(
    task: Task,
    *,
    graph: ExecutionGraph,
    gate: DecisionFlowGate[AgentExecutionResult] | None,
) -> PendingGraphRevision | None:
    """Restore a checkpointed revision; a changed or missing policy fails closed."""
    checkpoint = resolve_task_runtime_checkpoint(task)
    if checkpoint is None or checkpoint.decision_revision is None:
        return None
    pending = PendingGraphRevision.from_checkpoint(checkpoint.decision_revision)
    # A resumed task is re-planned under a new graph id; node ids are the resume keys.
    producer_agent_id = pending.challenged.artifact.content.agent_id
    if pending.challenged.identity.tenant_id != task.tenant_id or not any(
        node.node_id == pending.graph_node_id and node.agent_id in (None, producer_agent_id) for node in graph.nodes
    ):
        raise ValueError("checkpointed decision revision does not match the resumed graph")
    if gate is None or not gate.supports_scope(DecisionFlowScope.GRAPH_FINAL):
        raise ValueError("checkpointed decision revision requires a GRAPH_FINAL Decision gate")
    revision_input = pending.revision_input()
    validate_resume_revision_policy(
        checkpoint_revision=decision_revision_checkpoint_state(
            proposal_ref=revision_input.revision_state.proposal_ref,
            revision_count=revision_input.revision_state.revision_count,
            max_revisions=pending.max_revisions,
        ),
        runtime_policy=gate.capabilities.revision_policy,
    )
    return pending


class GraphDecisionExit(StrEnum):
    """How the host leaves the GRAPH_FINAL decision phase."""

    DECIDED = "decided"
    CANCELLED = "cancelled"
    NEEDS_INPUT = "needs_input"
    NODE_FAILED = "node_failed"


@dataclass(frozen=True, slots=True)
class GraphDecisionOutcome:
    exit: GraphDecisionExit
    flow_result: DecisionFlowResult[AgentExecutionResult] | None = None
    failed_node_id: str | None = None


@dataclass(frozen=True, slots=True)
class GraphDecisionRevisionHost:
    """Runs the GRAPH_FINAL gate and every revision it authorizes.

    ``executions`` and ``retry_records`` passed to ``run`` are updated in place so
    that only the output of the last Decision Version is exposed as final.
    """

    gate: DecisionFlowGate[AgentExecutionResult]
    graph_executor: GraphExecutor
    events: NexusRuntimeEventPublisher
    identity_seed: DecisionFlowIdentitySeed
    plan_criteria: list[str] | None = None
    on_retry: RetryCallback | None = None
    on_node_start: Callable[[ExecutionNode], None] | None = None
    on_node_complete: Callable[[ExecutionNode], None] | None = None
    runtime_diagnostic_trace_port: RuntimeDiagnosticTracePort | None = None

    async def run(
        self,
        task: Task,
        graph: ExecutionGraph,
        *,
        executions: list[AgentExecutionResult],
        retry_records: list[RetryRecord],
        pending: PendingGraphRevision | None = None,
    ) -> GraphDecisionOutcome:
        revision_input = None
        if pending is not None:
            if pending.revised_output is not None:
                self._adopt_revised_output(graph, pending, executions)
            revision_input = pending.revision_input()
        result = await self._evaluate(task, executions[-1], revision_input)
        while (
            result.revision_decision is not None
            and result.revision_decision.disposition is DecisionRevisionDisposition.ALLOWED
        ):
            if CancellationCoordinator.is_requested(task.metadata):
                return GraphDecisionOutcome(GraphDecisionExit.CANCELLED, result)
            producer = _revision_producer(task, graph, executions)
            if producer is None:
                break
            pending = _authorize_pending_revision(producer, result)
            if not _persist(task, pending, restart_producer=True):
                break
            execution, retries, failed, cancelled, extras = await self.graph_executor.execute_revision_node(
                graph,
                task,
                producer,
                brief=pending.brief,
                plan_criteria=self.plan_criteria,
                on_retry=self.on_retry,
                on_node_start=self.on_node_start,
                on_node_complete=self.on_node_complete,
                runtime_diagnostic_trace_port=self.runtime_diagnostic_trace_port,
            )
            retry_records.extend(retries)
            executions[-1] = execution
            executions.extend(extra for _, extra in extras)
            if cancelled or CancellationCoordinator.is_requested(task.metadata):
                return GraphDecisionOutcome(GraphDecisionExit.CANCELLED, result)
            if execution.status is AgentExecutionStatus.NEEDS_INPUT:
                _persist(task, pending)
                return GraphDecisionOutcome(GraphDecisionExit.NEEDS_INPUT, result)
            if failed:
                _clear(task)
                return GraphDecisionOutcome(
                    GraphDecisionExit.NODE_FAILED,
                    result,
                    failed_node_id=producer.node_id,
                )
            pending = replace(pending, revised_output=executions[-1])
            _persist(task, pending)
            result = await self._evaluate(task, executions[-1], pending.revision_input())
        if result.human_review_pending is None:
            _clear(task)
        return GraphDecisionOutcome(GraphDecisionExit.DECIDED, result)

    async def _evaluate(
        self,
        task: Task,
        execution: AgentExecutionResult,
        revision_input: DecisionFlowRevisionInput[AgentExecutionResult] | None,
    ) -> DecisionFlowResult[AgentExecutionResult]:
        request = build_agent_execution_flow_request(
            execution=execution,
            identity_seed=self.identity_seed,
            flow_scope=DecisionFlowScope.GRAPH_FINAL,
        )
        if revision_input is not None:
            # The revision stays in the scope of the Decision it revises, even when
            # a resumed task was re-planned.
            request = replace(
                request,
                identity_seed=replace(
                    self.identity_seed,
                    scope=revision_input.challenged.identity.scope,
                ),
                revision=revision_input,
            )
        result = await evaluate_agent_execution_flow(self.gate, request)
        if self.gate.capabilities.revision_policy.max_revisions > 0:
            await self._publish_verification(task, result)
        return result

    async def _publish_verification(
        self,
        task: Task,
        result: DecisionFlowResult[AgentExecutionResult],
    ) -> None:
        candidate = result.candidate
        verification = result.verification_result
        passed = verification.disposition is VerificationDisposition.PASSED
        challenges = [record.challenge for record in verification.stage_records if record.challenge is not None]
        parents = candidate.lineage.parents
        revision_number = candidate.identity.version.value - 1
        await self.events.publish_from_task_state(
            task,
            message="decision verification completed",
            event_type=(RuntimeEventType.VALIDATION_PASSED if passed else RuntimeEventType.VALIDATION_FAILED),
            phase=ExecutionPhase.VALIDATION,
            payload={
                "valid": passed,
                "error_count": len(challenges),
                "warning_count": 0,
                "stage": "decision_graph_final",
                "rule_ids_failed": [str(item.requirement_code) for item in challenges],
                DECISION_VERIFICATION_EVENT_PAYLOAD_KEY: {
                    "decision_id": str(candidate.identity.decision_id),
                    "version": candidate.identity.version.value,
                    "parent_version": parents[0].version.value if parents else None,
                    "revision_number": revision_number,
                    "disposition": verification.disposition.value,
                    "challenges": [
                        {
                            "stage": str(item.stage),
                            "requirement_code": str(item.requirement_code),
                            "finding_code": str(item.finding.code),
                            "message": item.finding.message,
                        }
                        for item in challenges
                    ],
                },
            },
        )

    @staticmethod
    def _adopt_revised_output(
        graph: ExecutionGraph,
        pending: PendingGraphRevision,
        executions: list[AgentExecutionResult],
    ) -> None:
        """Restore the full revised output; the execution tree only keeps a summary."""
        for node in graph.nodes:
            if node.node_id == pending.graph_node_id:
                node.execution_result = pending.revised_output
        executions[-1] = pending.revised_output


def _revision_producer(
    task: Task,
    graph: ExecutionGraph,
    executions: list[AgentExecutionResult],
) -> ExecutionNode | None:
    """The single re-runnable node that produced the final output, else None."""
    depended_on = {dependency for node in graph.nodes for dependency in node.depends_on}
    sinks = [node for node in graph.nodes if node.node_id not in depended_on]
    if len(sinks) != 1:
        return None
    producer = sinks[0]
    if producer.status not in (ExecutionNodeStatus.COMPLETED, ExecutionNodeStatus.SKIPPED):
        return None
    if producer.execution_result != executions[-1]:
        return None
    # Evaluator loops and ACP session resume would not really re-run the producer.
    if evaluator_loop_spec_from_node(producer) is not None:
        return None
    if task.metadata.get(AcpMetadataKey.SESSION_ENABLED):
        return None
    return producer


def _authorize_pending_revision(
    producer: ExecutionNode,
    result: DecisionFlowResult[AgentExecutionResult],
) -> PendingGraphRevision:
    authorization = decision_revision_authorization(revision_decision=result.revision_decision)
    candidate = result.candidate
    brief = decision_revision_brief(
        decision_id=str(candidate.identity.decision_id),
        challenged_version=candidate.identity.version.value,
        branch_id=str(candidate.lineage.current.branch_id),
        authorization=authorization,
        verification_result=result.verification_result,
    )
    return PendingGraphRevision(
        graph_node_id=producer.node_id,
        max_revisions=authorization.policy.max_revisions,
        revision_number=authorization.revision_number,
        challenged=candidate,
        challenged_transition_index=result.lifecycle_state.transition_index,
        brief=brief.to_metadata(),
    )


def _persist(task: Task, pending: PendingGraphRevision, *, restart_producer: bool = False) -> bool:
    """Carry the revision budget on the checkpoint used by the next durable pause."""
    carrier = task.runtime.orchestration.runtime_checkpoint
    if carrier is None:
        return False
    try:
        update: dict[str, object] = {"decision_revision": pending.to_checkpoint()}
    except (TypeError, ValueError):
        return False
    if restart_producer:
        # Step cursors of the challenged execution must not replay into the revision.
        update.update(
            uaep_step_index=0,
            uaep_step_id=None,
            uaep_step_completed=False,
            uaep_step_cursor=None,
            last_step_output=None,
        )
    task.runtime.orchestration.runtime_checkpoint = carrier.model_copy(update=update)
    return True


def _clear(task: Task) -> None:
    carrier = task.runtime.orchestration.runtime_checkpoint
    if carrier is not None and carrier.decision_revision is not None:
        task.runtime.orchestration.runtime_checkpoint = carrier.model_copy(
            update={"decision_revision": None},
        )


__all__ = [
    "DECISION_VERIFICATION_EVENT_PAYLOAD_KEY",
    "GraphDecisionExit",
    "GraphDecisionOutcome",
    "GraphDecisionRevisionHost",
    "PendingGraphRevision",
    "load_pending_graph_revision",
]
