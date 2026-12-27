# © Artur Czarnecki. All rights reserved.

"""Bridge RuntimeRequest ↔ AgentRunRequest (ACP-DX-4)."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from intergrax.agents.authoring.acp_session_host import (
    ACP_HOST_CONTEXT_KEY,
    ACPSessionHostContext,
)
from intergrax.contracts.acp_metadata_keys import AcpMetadataKey
from intergrax.contracts.acp_state import ACP_STATE_KEY
from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.contracts.agent_run import (
    AgentExecutionOptions,
    AgentRunError,
    AgentRunRequest,
    AgentRunResult,
    RequestIdentity,
)
from intergrax.contracts.agent_run_enums import (
    AgentRunErrorCode,
    AgentRunStatus,
    TerminalReason,
)
from intergrax.contracts.request_identity_spine import (
    assert_untrusted_metadata_identity_compatible,
)
from intergrax.llm.messages import final_user_message_content, model_input_messages_from_metadata
from intergrax.runtime.execution.agent_runtime_io import (
    RuntimeAnswer,
    RuntimeRequest,
    canonical_runtime_request_tenant_id,
)


def runtime_request_to_agent_run(
    request: RuntimeRequest,
    *,
    contract: AgentContract,
) -> AgentRunRequest:
    """Map Nexus ``RuntimeRequest`` into typed ``AgentRunRequest``."""
    identity = request.canonical_identity or RequestIdentity(
        tenant_id=canonical_runtime_request_tenant_id(request),
        user_id=str(request.user_id) if request.user_id else None,
    )
    assert_untrusted_metadata_identity_compatible(identity, request.metadata)

    metadata = dict(request.metadata)
    metadata["task_id"] = request.task_id
    metadata["run_id"] = request.run_id
    if not isinstance(metadata.get(ACP_HOST_CONTEXT_KEY), ACPSessionHostContext):
        metadata.pop(ACP_HOST_CONTEXT_KEY, None)

    input_payload: str | dict[str, Any]
    model_messages = model_input_messages_from_metadata(request.metadata)
    if model_messages:
        input_payload = final_user_message_content(model_messages)
    elif request.message:
        input_payload = request.message
    else:
        input_payload = {"metadata": dict(metadata)}

    execution_options: AgentExecutionOptions | None = None
    raw_options = request.metadata.get("acp.execution_options.v1")
    if isinstance(raw_options, dict):
        execution_options = AgentExecutionOptions.model_validate(raw_options)

    agent_run = AgentRunRequest(
        input=input_payload,
        identity=identity,
        session_id=str(request.session_id or "") or None,
        correlation_id=str(request.metadata.get("correlation_id") or request.run_id) or None,
        agent_id=contract.id,
        metadata=metadata,
        state=(
            dict(request.metadata[ACP_STATE_KEY]) if isinstance(request.metadata.get(ACP_STATE_KEY), dict) else None
        ),
        execution_options=execution_options,
    )
    agent_run.carry_canonical_identity(request.canonical_identity)
    return agent_run


def agent_run_result_from_runtime_answer(
    answer: RuntimeAnswer,
    *,
    run_id: str,
) -> AgentRunResult:
    """Minimal canonical result for Agent.validate() during UAEP bridge execution."""
    text = (answer.answer or "").strip()
    if text:
        return AgentRunResult(
            status=AgentRunStatus.SUCCEEDED,
            output=answer.answer,
            run_id=run_id,
            trace_id=run_id,
            terminal_reason=TerminalReason.GOAL_MET,
        )
    return AgentRunResult(
        status=AgentRunStatus.FAILED,
        output="",
        run_id=run_id,
        trace_id=run_id,
        terminal_reason=TerminalReason.ERROR,
        errors=[
            AgentRunError(
                code=AgentRunErrorCode.VALIDATION_FAILED,
                message="empty answer",
            )
        ],
    )


def agent_run_result_to_runtime_answer(result: AgentRunResult) -> RuntimeAnswer:
    """Map ``AgentRunResult`` to legacy ``RuntimeAnswer`` for Nexus parity."""
    if isinstance(result.output, str):
        answer = result.output
    else:
        answer = str(result.output.get("summary", result.output))
    run_id = result.run_id or f"run_{uuid4().hex}"
    return RuntimeAnswer(
        run_id=run_id,
        answer=answer,
        route=None,
    )


def acp_session_enabled(request: RuntimeRequest) -> bool:
    """Whether Nexus should route through the typed ACP session loop."""
    flag = request.metadata.get(AcpMetadataKey.SESSION_ENABLED)
    return flag is True or flag == "true" or flag == "1"
