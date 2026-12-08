# © Artur Czarnecki. All rights reserved.

"""The direct agent path attaches ``application_run_summary.v1`` from real run data."""

from __future__ import annotations

import pytest
from intergrax.contracts.acp_metadata_keys import AcpStructuredDataKey
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.application_run_summary import ApplicationRunSummary
from intergrax.contracts.execution_identity import mint_run_id
from intergrax.contracts.task_metadata_keys import TaskResultMetadataKey
from intergrax.runtime.execution.host_task import task_result_from_agent_execution
from intergrax.runtime.governance.post_run_governance_binding import withhold_task_result_output
from intergrax.runtime.task.task import Task

pytestmark = pytest.mark.unit


def _summary(status: AgentExecutionStatus, structured_data: dict) -> tuple[ApplicationRunSummary, str, str]:
    task = Task(tenant_id="tenant-a", user_id="user-a", message="index", agent_id="local_file_indexer")
    run_id = mint_run_id()
    execution = AgentExecutionResult(
        agent_id="local_file_indexer",
        run_id=run_id,
        status=status,
        structured_data=structured_data,
    )
    result = task_result_from_agent_execution(task, run_id=run_id, execution_result=execution)
    payload = result.metadata[TaskResultMetadataKey.APPLICATION_RUN_SUMMARY]
    return ApplicationRunSummary.model_validate(payload), task.task_id, run_id


def test_withheld_result_keeps_a_failed_summary_without_output() -> None:
    task = Task(tenant_id="tenant-a", user_id="user-a", message="index", agent_id="local_file_indexer")
    run_id = mint_run_id()
    execution = AgentExecutionResult(
        agent_id="local_file_indexer",
        run_id=run_id,
        status=AgentExecutionStatus.COMPLETED,
        summary="SECRET-ANSWER",
        structured_data={
            AcpStructuredDataKey.TRACE_SUMMARY: {
                "total_steps": 3,
                "total_llm_tokens": 11,
                "total_tool_calls": 2,
                "terminal_reason": "SECRET-REASON",
            }
        },
    )
    result = task_result_from_agent_execution(task, run_id=run_id, execution_result=execution)
    result.metadata[TaskResultMetadataKey.APPLICATION_RUN_SUMMARY]["metadata"] = {"bundle": "SECRET-ARTIFACT"}

    withheld = withhold_task_result_output(result, "post-run governance blocked")

    summary = ApplicationRunSummary.model_validate(withheld.metadata[TaskResultMetadataKey.APPLICATION_RUN_SUMMARY])
    assert summary.terminal_status.value == "failed"
    assert (summary.total_steps, summary.total_llm_tokens, summary.total_agents) == (3, 11, 1)
    [invocation] = summary.agent_invocations
    assert invocation.status.value == "failed"
    assert (invocation.run_id, invocation.total_tool_calls) == (run_id, 2)
    assert "SECRET" not in withheld.model_dump_json()


def test_summary_reports_the_executed_invocation() -> None:
    summary, task_id, run_id = _summary(
        AgentExecutionStatus.COMPLETED,
        {AcpStructuredDataKey.TRACE_SUMMARY: {"total_steps": 3, "total_llm_tokens": 11, "total_tool_calls": 2}},
    )

    assert summary.task_id == task_id
    assert summary.graph_id == ""
    assert summary.terminal_status.value == "succeeded"
    assert summary.total_agents == 1
    assert summary.total_steps == 3
    assert summary.total_llm_tokens == 11
    [invocation] = summary.agent_invocations
    assert invocation.agent_id == "local_file_indexer"
    assert invocation.run_id == run_id
    assert invocation.total_tool_calls == 2


@pytest.mark.parametrize(
    ("status", "terminal"),
    [
        (AgentExecutionStatus.FAILED, "failed"),
        (AgentExecutionStatus.PARTIAL, "failed"),
        (AgentExecutionStatus.NEEDS_INPUT, "paused"),
    ],
)
def test_summary_terminal_status_never_overstates_the_task_state(
    status: AgentExecutionStatus,
    terminal: str,
) -> None:
    summary, _, _ = _summary(status, {})

    assert summary.terminal_status.value == terminal
    assert summary.total_steps == 0
