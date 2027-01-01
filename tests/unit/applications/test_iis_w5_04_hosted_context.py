# © Artur Czarnecki. All rights reserved.

"""IIS-W5-04: what each agent of a hosted run really received."""

from __future__ import annotations

from pathlib import Path

import pytest
from testing_support.application_environment_test_support import stub_environment_llm_adapter
from tests.unit.applications.iis_hosted_run_support import ECHO, PROBE, Visit, delegated_task, host

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _stub_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    stub_environment_llm_adapter(monkeypatch)


def _included(visit: Visit) -> set[tuple[str, str]]:
    bundle = visit.metadata["agent_context_bundle"]
    assert isinstance(bundle, dict)
    return {
        (item["source_type"], item["source_id"])
        for item in bundle["metadata"]["context_manifest"]
        if item["disposition"] == "included"
    }


@pytest.mark.asyncio
async def test_each_agent_receives_its_own_part_and_only_its_dependencies(tmp_path: Path) -> None:
    hosted = host(tmp_path, delegates=True)
    try:
        await hosted.runtime.execution.execute(delegated_task())
    finally:
        hosted.runtime.close()

    first, second = hosted.visits.of(ECHO), hosted.visits.of(PROBE)
    assert _included(first) == {("task_part", f"node_{ECHO}")}
    assert _included(second) == {("task_part", f"node_{PROBE}"), ("dependency_output", f"node_{ECHO}")}
    assert f"{ECHO}: " in second.message
    assert f"node {PROBE}" not in first.message
    for visit in (first, second):
        bundle = visit.metadata["agent_context_bundle"]
        assert isinstance(bundle, dict) and bundle["message"] == visit.message


@pytest.mark.asyncio
async def test_each_agent_of_a_declared_graph_receives_the_request_as_its_part(tmp_path: Path) -> None:
    hosted = host(tmp_path, delegates=True)
    task = delegated_task()
    try:
        await hosted.runtime.execution.execute(task)
    finally:
        hosted.runtime.close()

    for agent_id in (ECHO, PROBE):
        visit = hosted.visits.of(agent_id)
        assert task.message and f"Your task: {task.message}" in visit.message
        assert "graph node" not in visit.message
