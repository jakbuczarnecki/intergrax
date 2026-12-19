# © Artur Czarnecki. All rights reserved.

"""NT-WF-B01..B06 — Nexus decision exposure typed payload seam (FRZ-TYP-01, FRZ-TYP-03)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.decision_authoritative_exposure import (
    DecisionEvaluationScope,
    ExposureAccepted,
    ExposureResolution,
    ExposureUnevaluated,
    ExposureUnevaluatedReason,
)
from intergrax.contracts.decision_identity import (
    DecisionExecutionLineage,
    DecisionIdentity,
    DecisionScope,
    initial_decision_version,
    mint_decision_id,
)
from intergrax.contracts.decision_record import (
    AuthoritativeAcceptedDecision,
    DecisionVersionLineage,
    candidate_decision,
    candidate_decision_ref,
    decision_lineage_ref,
    validate_decision_artifact_kind,
)
from intergrax.contracts.decision_resolution import (
    AuthoritativeResolutionRecord,
    DecisionResolution,
)
from intergrax.contracts.decision_verification import (
    VerificationDisposition,
    VerificationStageOutcome,
    validate_verification_stage_kind,
    verification_result,
    verification_stage_record,
)
from intergrax.contracts.execution_identity import (
    AttemptId,
    RunId,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
)
from intergrax.runtime.decision_exposure_mapping import (
    DecisionFlowExposureMappingError,
    decision_flow_result_to_authoritative_exposure,
)
from intergrax.runtime.decision_flow import (
    DecisionFlowHostAction,
    DecisionFlowIdentitySeed,
    DecisionFlowResult,
    DecisionFlowScope,
)
from intergrax.runtime.execution.attempt_lifecycle import (
    AttemptLifecycleService,
    InMemoryAttemptLifecycleStore,
)
from intergrax.runtime.execution.decision_exposure_collector import (
    DecisionExposureCandidateCollector,
)
from intergrax.runtime.execution.decision_exposure_selection_composition import (
    compose_decision_exposure_selection,
)
from intergrax.runtime.execution.decision_lifecycle_host import CanonicalDecisionLifecycleHost
from intergrax.runtime.nexus.orchestration.nexus_decision_exposure import (
    NexusDecisionExposureRunSession,
    append_graph_decision_flow_exposure_candidate,
    resolve_authoritative_decision_exposure_for_task,
)
from intergrax.runtime.task.task import TaskResult
from intergrax.runtime.task.task_state import TaskState

pytestmark = pytest.mark.unit

_REPO = Path(__file__).resolve().parents[4]
_TYPED_PATHS = (
    "intergrax/runtime/decision_exposure_mapping.py",
    "intergrax/runtime/nexus/orchestration/nexus_decision_exposure.py",
    "intergrax/runtime/nexus/nexus_loop.py",
    "intergrax/runtime/nexus/orchestration/task_finisher.py",
    "intergrax/runtime/nexus/orchestration/graph_runner.py",
    "intergrax/runtime/task/task.py",
)
_OBJECT_TYPED = re.compile(
    r"(DecisionFlowResult|AuthoritativeDecisionExposure|ExposureAccepted)\[object\]"
    r"|\b\w*exposure\w*\s*:\s*object\b"
    r"|\bsession\s*:\s*(object|Any)\b"
)


def test_nt_wf_b01_no_object_typed_exposure_annotation_remains() -> None:
    hits: list[str] = []
    for rel in _TYPED_PATHS:
        text = (_REPO / rel).read_text(encoding="utf-8")
        if _OBJECT_TYPED.search(text):
            hits.append(rel)
    assert hits == [], hits


@pytest.mark.parametrize(
    "seeded",
    [
        "    decision_exposure_session: object | None = None",
        "        self._decision_exposure_session: object = None",
        "def f(exposure: object) -> None: ...",
        "x: AuthoritativeDecisionExposure[object]",
        "    session: object | None = None",
        "def f(session: Any) -> None: ...",
    ],
)
def test_nt_wf_b01_seeded_object_slot_violation_is_detected(seeded: str) -> None:
    assert _OBJECT_TYPED.search(seeded) is not None


@pytest.mark.parametrize(
    "clean",
    [
        "    decision_exposure_session: NexusDecisionExposureRunSession | None = None",
        "def f(exposure: AuthoritativeDecisionExposure[AgentExecutionResult]) -> None: ...",
    ],
)
def test_nt_wf_b01_typed_slot_is_not_flagged(clean: str) -> None:
    assert _OBJECT_TYPED.search(clean) is None


def _agent_payload(*, agent_id: str = "a1", summary: str = "ok") -> AgentExecutionResult:
    return AgentExecutionResult(
        agent_id=agent_id,
        run_id="run-1",
        status=AgentExecutionStatus.COMPLETED,
        summary=summary,
    )


def _flow_result_agent(
    host_action: DecisionFlowHostAction,
    *,
    accepted: AuthoritativeAcceptedDecision[AgentExecutionResult] | None = None,
    resolution: AuthoritativeResolutionRecord | None = None,
    attempt_id: AttemptId | None = None,
    run_id: RunId | None = None,
    tenant_id: str = "tenant-1",
    payload: AgentExecutionResult | None = None,
) -> DecisionFlowResult[AgentExecutionResult]:
    artifact_kind = validate_decision_artifact_kind("agent.execution.result")
    resolved_attempt = attempt_id if attempt_id is not None else mint_attempt_id()
    resolved_run = run_id if run_id is not None else mint_run_id()
    identity = DecisionIdentity(
        decision_id=mint_decision_id(),
        version=initial_decision_version(),
        scope=DecisionScope(namespace="wf", subject="subject-1"),
        tenant_id=tenant_id,
        execution=DecisionExecutionLineage(
            task_id=mint_task_id(),
            run_id=resolved_run,
            attempt_id=resolved_attempt,
        ),
    )
    candidate = candidate_decision(
        identity=identity,
        artifact_kind=artifact_kind,
        payload=payload if payload is not None else _agent_payload(),
    )
    proposal_ref = candidate_decision_ref(candidate)
    verification = verification_result(
        proposal_ref=proposal_ref,
        disposition=VerificationDisposition.PASSED,
        stage_records=(
            verification_stage_record(
                proposal_ref=proposal_ref,
                stage=validate_verification_stage_kind("structural"),
                outcome=VerificationStageOutcome.PASSED,
            ),
        ),
    )
    lifecycle_host = CanonicalDecisionLifecycleHost()
    lifecycle_state = lifecycle_host.start(candidate.identity)
    return DecisionFlowResult(
        host_action=host_action,
        flow_scope=DecisionFlowScope.GRAPH_FINAL,
        candidate=candidate,
        verification_result=verification,
        lifecycle_state=lifecycle_state,
        accepted_decision=accepted,
        resolution_record=resolution,
        human_review_pending=None,
    )


def _nexus_session() -> NexusDecisionExposureRunSession:
    return NexusDecisionExposureRunSession(
        collector=DecisionExposureCandidateCollector(),
        selection=compose_decision_exposure_selection(),
        graph_final_gate_enabled=True,
    )


def _identity_seed_for_flow(
    flow: DecisionFlowResult[AgentExecutionResult],
) -> DecisionFlowIdentitySeed:
    identity = flow.candidate.identity
    return DecisionFlowIdentitySeed(
        scope=identity.scope,
        tenant_id=identity.tenant_id,
        execution=identity.execution,
        decision_id=identity.decision_id,
    )


def test_nt_wf_b02_generic_mapper_preserves_accepted_payload() -> None:
    flow = _flow_result_agent(DecisionFlowHostAction.CONTINUE)
    accepted = AuthoritativeAcceptedDecision(
        identity=flow.candidate.identity,
        artifact=flow.candidate.artifact,
        lineage=DecisionVersionLineage(current=decision_lineage_ref(flow.candidate.identity.version)),
    )
    flow = DecisionFlowResult(
        host_action=flow.host_action,
        flow_scope=flow.flow_scope,
        candidate=flow.candidate,
        verification_result=flow.verification_result,
        lifecycle_state=flow.lifecycle_state,
        accepted_decision=accepted,
        resolution_record=None,
        human_review_pending=None,
    )
    exposure = decision_flow_result_to_authoritative_exposure(flow)
    assert isinstance(exposure, ExposureAccepted)
    assert exposure.accepted is accepted
    payload = exposure.accepted.artifact.content
    assert type(payload) is AgentExecutionResult
    assert payload.summary == "ok"


def test_nt_wf_b03_resolution_semantics_preserved() -> None:
    flow = _flow_result_agent(DecisionFlowHostAction.CONTINUE)
    resolution = AuthoritativeResolutionRecord(
        identity=flow.candidate.identity,
        resolution=DecisionResolution.REJECTED,
    )
    terminal = DecisionFlowResult(
        host_action=DecisionFlowHostAction.BLOCK,
        flow_scope=flow.flow_scope,
        candidate=flow.candidate,
        verification_result=flow.verification_result,
        lifecycle_state=flow.lifecycle_state,
        accepted_decision=None,
        resolution_record=resolution,
        human_review_pending=None,
    )
    exposure = decision_flow_result_to_authoritative_exposure(terminal)
    assert type(exposure) is ExposureResolution
    assert exposure.scope is DecisionEvaluationScope.GRAPH_FINAL
    assert exposure.resolution is resolution
    assert exposure.resolution.identity is flow.candidate.identity

    incomplete = _flow_result_agent(DecisionFlowHostAction.CONTINUE, accepted=None, resolution=None)
    with pytest.raises(DecisionFlowExposureMappingError):
        decision_flow_result_to_authoritative_exposure(incomplete)

    session = _nexus_session()
    attempt = mint_attempt_id()
    run_id = mint_run_id()
    lifecycle = AttemptLifecycleService(InMemoryAttemptLifecycleStore())
    lifecycle.record_initial_attempt(tenant_id="tenant-1", run_id=run_id, attempt_id=attempt)
    session.graph_final_evaluation_occurred = True
    resolved = resolve_authoritative_decision_exposure_for_task(
        task_state=TaskState.COMPLETED,
        tenant_id="tenant-1",
        run_id=run_id,
        attempt_lifecycle=lifecycle,
        session=session,
    )
    assert type(resolved) is ExposureUnevaluated
    assert resolved.reason is ExposureUnevaluatedReason.SCOPE_NOT_EVALUATED
    assert resolved.scope is DecisionEvaluationScope.GRAPH_FINAL


def test_nt_wf_b04_pending_human_non_terminal() -> None:
    flow = _flow_result_agent(DecisionFlowHostAction.PENDING_HUMAN)
    assert decision_flow_result_to_authoritative_exposure(flow) is None


def test_nt_wf_b05_collector_path_preserves_typed_flow() -> None:
    attempt = mint_attempt_id()
    run_id = mint_run_id()
    payload = _agent_payload(agent_id="agent-wf", summary="qualified")
    flow = _flow_result_agent(
        DecisionFlowHostAction.CONTINUE,
        attempt_id=attempt,
        run_id=run_id,
        payload=payload,
    )
    accepted = AuthoritativeAcceptedDecision(
        identity=flow.candidate.identity,
        artifact=flow.candidate.artifact,
        lineage=DecisionVersionLineage(current=decision_lineage_ref(flow.candidate.identity.version)),
    )
    flow = DecisionFlowResult(
        host_action=flow.host_action,
        flow_scope=flow.flow_scope,
        candidate=flow.candidate,
        verification_result=flow.verification_result,
        lifecycle_state=flow.lifecycle_state,
        accepted_decision=accepted,
        resolution_record=None,
        human_review_pending=None,
    )
    session = _nexus_session()
    append_graph_decision_flow_exposure_candidate(
        session,
        flow_result=flow,
        identity_seed=_identity_seed_for_flow(flow),
    )
    assert session.graph_final_evaluation_occurred is True
    lifecycle = AttemptLifecycleService(InMemoryAttemptLifecycleStore())
    lifecycle.record_initial_attempt(
        tenant_id=flow.candidate.identity.tenant_id,
        run_id=run_id,
        attempt_id=attempt,
    )
    resolved = resolve_authoritative_decision_exposure_for_task(
        task_state=TaskState.COMPLETED,
        tenant_id=flow.candidate.identity.tenant_id,
        run_id=run_id,
        attempt_lifecycle=lifecycle,
        session=session,
    )
    assert type(resolved) is ExposureAccepted
    selected_payload = resolved.accepted.artifact.content
    assert type(selected_payload) is AgentExecutionResult
    assert selected_payload.agent_id == "agent-wf"
    assert resolved.scope is DecisionEvaluationScope.GRAPH_FINAL
    assert resolved.accepted.identity.decision_id == flow.candidate.identity.decision_id
    assert resolved.accepted.identity.tenant_id == "tenant-1"
    assert resolved.accepted.identity.execution.attempt_id == attempt
    assert resolved.accepted.identity.execution.run_id == run_id

    mismatched_lifecycle = AttemptLifecycleService(InMemoryAttemptLifecycleStore())
    other_attempt = mint_attempt_id()
    mismatched_lifecycle.record_initial_attempt(
        tenant_id=flow.candidate.identity.tenant_id,
        run_id=run_id,
        attempt_id=other_attempt,
    )
    skipped = resolve_authoritative_decision_exposure_for_task(
        task_state=TaskState.COMPLETED,
        tenant_id=flow.candidate.identity.tenant_id,
        run_id=run_id,
        attempt_lifecycle=mismatched_lifecycle,
        session=session,
    )
    assert type(skipped) is ExposureUnevaluated
    assert skipped.reason is ExposureUnevaluatedReason.SCOPE_NOT_EVALUATED


def test_nt_wf_b06_task_result_exposure_annotation_typed() -> None:
    attempt = mint_attempt_id()
    run_id = mint_run_id()
    flow = _flow_result_agent(DecisionFlowHostAction.CONTINUE, attempt_id=attempt, run_id=run_id)
    accepted = AuthoritativeAcceptedDecision(
        identity=flow.candidate.identity,
        artifact=flow.candidate.artifact,
        lineage=DecisionVersionLineage(current=decision_lineage_ref(flow.candidate.identity.version)),
    )
    flow = DecisionFlowResult(
        host_action=flow.host_action,
        flow_scope=flow.flow_scope,
        candidate=flow.candidate,
        verification_result=flow.verification_result,
        lifecycle_state=flow.lifecycle_state,
        accepted_decision=accepted,
        resolution_record=None,
        human_review_pending=None,
    )
    session = _nexus_session()
    append_graph_decision_flow_exposure_candidate(
        session,
        flow_result=flow,
        identity_seed=DecisionFlowIdentitySeed(
            scope=flow.candidate.identity.scope,
            tenant_id=flow.candidate.identity.tenant_id,
            execution=DecisionExecutionLineage(
                task_id=flow.candidate.identity.execution.task_id,
                run_id=run_id,
                attempt_id=attempt,
                execution_id=mint_execution_id(),
            ),
            decision_id=flow.candidate.identity.decision_id,
        ),
    )
    lifecycle = AttemptLifecycleService(InMemoryAttemptLifecycleStore())
    lifecycle.record_initial_attempt(
        tenant_id=flow.candidate.identity.tenant_id,
        run_id=run_id,
        attempt_id=attempt,
    )
    exposure = resolve_authoritative_decision_exposure_for_task(
        task_state=TaskState.COMPLETED,
        tenant_id=flow.candidate.identity.tenant_id,
        run_id=run_id,
        attempt_lifecycle=lifecycle,
        session=session,
    )
    task_id = str(flow.candidate.identity.execution.task_id)
    result = TaskResult(
        task_id=task_id,
        run_id=str(run_id),
        state=TaskState.COMPLETED,
        authoritative_decision_exposure=exposure,
        execution_result=flow.candidate.artifact.content,
    )
    assert result.authoritative_decision_exposure is exposure
    payload_field = TaskResult.model_fields["authoritative_decision_exposure"].annotation
    assert "AgentExecutionResult" in str(payload_field)
    roundtrip = TaskResult.model_validate(result.model_dump())
    assert roundtrip.authoritative_decision_exposure is not None
    assert roundtrip.execution_result is not None
    assert roundtrip.execution_result.agent_id == flow.candidate.artifact.content.agent_id
