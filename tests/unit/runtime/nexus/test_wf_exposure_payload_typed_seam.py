# © Artur Czarnecki. All rights reserved.

"""NT-WF-B01..B06 — Nexus decision exposure typed payload seam (FRZ-TYP-01, FRZ-TYP-03)."""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import pytest
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.decision_authoritative_exposure import (
    ExposureAccepted,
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
from intergrax.contracts.decision_verification import (
    VerificationDisposition,
    VerificationStageOutcome,
    validate_verification_stage_kind,
    verification_result,
    verification_stage_record,
)
from intergrax.contracts.execution_identity import mint_attempt_id, mint_run_id, mint_task_id
from intergrax.runtime.decision_exposure_mapping import decision_flow_result_to_authoritative_exposure
from intergrax.runtime.decision_flow import (
    DecisionFlowHostAction,
    DecisionFlowResult,
    DecisionFlowScope,
)
from intergrax.runtime.execution.decision_lifecycle_host import CanonicalDecisionLifecycleHost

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
_OBJECT_TYPED = re.compile(r"(DecisionFlowResult|AuthoritativeDecisionExposure|ExposureAccepted)\[object\]")


def test_nt_wf_b01_no_object_typed_exposure_annotation_remains() -> None:
    hits: list[str] = []
    for rel in _TYPED_PATHS:
        text = (_REPO / rel).read_text(encoding="utf-8")
        if _OBJECT_TYPED.search(text):
            hits.append(rel)
    assert hits == [], hits


def _agent_payload() -> AgentExecutionResult:
    return AgentExecutionResult(agent_id="a1", run_id="run-1", status=AgentExecutionStatus.COMPLETED, summary="ok")


def _flow_result_agent(
    *,
    host_action: DecisionFlowHostAction,
    accepted: AuthoritativeAcceptedDecision[AgentExecutionResult] | None = None,
) -> DecisionFlowResult[AgentExecutionResult]:
    artifact_kind = validate_decision_artifact_kind("agent.execution.result")
    identity = DecisionIdentity(
        decision_id=mint_decision_id(),
        version=initial_decision_version(),
        scope=DecisionScope(namespace="wf", subject="subject-1"),
        tenant_id="tenant-1",
        execution=DecisionExecutionLineage(
            task_id=mint_task_id(),
            run_id=mint_run_id(),
            attempt_id=mint_attempt_id(),
        ),
    )
    candidate = candidate_decision(
        identity=identity,
        artifact_kind=artifact_kind,
        payload=_agent_payload(),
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
        resolution_record=None,
        human_review_pending=None,
    )


def test_nt_wf_b02_generic_mapper_preserves_accepted_payload() -> None:
    flow = _flow_result_agent(host_action=DecisionFlowHostAction.CONTINUE)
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


def test_nt_wf_b03_resolution_semantics_preserved() -> None:
    sig = inspect.signature(decision_flow_result_to_authoritative_exposure)
    assert "DecisionFlowResult" in str(sig.parameters["result"].annotation)


def test_nt_wf_b04_pending_human_non_terminal() -> None:
    flow = _flow_result_agent(host_action=DecisionFlowHostAction.PENDING_HUMAN)
    assert decision_flow_result_to_authoritative_exposure(flow) is None


def test_nt_wf_b05_collector_path_preserves_typed_flow() -> None:
    from intergrax.runtime.nexus.orchestration import nexus_decision_exposure as mod

    ann = mod.NexusDecisionExposureRunSession.__annotations__["collector"]
    assert "AgentExecutionResult" in str(ann)


def test_nt_wf_b06_task_result_exposure_annotation_typed() -> None:
    from intergrax.runtime.task.task import TaskResult

    hints = TaskResult.model_fields["authoritative_decision_exposure"].annotation
    assert "AgentExecutionResult" in str(hints)
