# © Artur Czarnecki. All rights reserved.

"""IIS-W2-02 / W4-02: a real delegate in a run of the shipped host, read from its records."""

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.runtime.task.task import TaskState
from testing_support.application_environment_test_support import stub_environment_llm_adapter
from tests.unit.applications.iis_hosted_run_support import ECHO, PROBE, delegated_task, host

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _stub_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    stub_environment_llm_adapter(monkeypatch)


@pytest.mark.asyncio
async def test_the_delegate_runs_as_a_child_of_the_one_admitted_root(tmp_path: Path) -> None:
    hosted = host(tmp_path, delegates=True)
    try:
        result = await hosted.runtime.execution.execute(delegated_task())
        records = hosted.admissions(result)
    finally:
        hosted.runtime.close()

    assert result.state is TaskState.COMPLETED
    [root] = [item for item in records if item.parent_execution_id is None]
    children = {item.execution_id for item in records if item.parent_execution_id == root.execution_id}
    delegator, delegate = hosted.visits.of(ECHO), hosted.visits.of(PROBE)
    assert {delegator.execution_id, delegate.execution_id} == children
    assert delegator.execution_id != delegate.execution_id
    assert len(records) == 3
    assert {item.scope.run_id for item in records} == {result.run_id}
    assert {item.segment_root_execution_id for item in records} == {root.execution_id}
    assert delegator.attempt_id == delegate.attempt_id
    assert delegate.parent_execution_id == root.execution_id


@pytest.mark.asyncio
async def test_the_delegate_holds_only_what_its_delegation_grants(tmp_path: Path) -> None:
    hosted = host(tmp_path, delegates=True)
    try:
        result = await hosted.runtime.execution.execute(delegated_task())
    finally:
        hosted.runtime.close()

    delegator, delegate = hosted.visits.of(ECHO), hosted.visits.of(PROBE)
    assert delegate.metadata["parent_node_id"] == "node_echo"
    assert delegate.metadata["delegation_memory_namespace"] == f"{result.task_id}/delegation/node_{PROBE}"
    assert delegate.metadata["effective_permission_scopes"] == []
    assert "parent_node_id" not in delegator.metadata
    assert "delegation_memory_namespace" not in delegator.metadata
