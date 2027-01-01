# © Artur Czarnecki. All rights reserved.

"""IIS-W4-03 / IIS-W6-07: a result cites and shares the tool artifacts its own execution wrote."""

from __future__ import annotations

import sqlite3
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.artifact_ref import (
    ArtifactClass,
    ArtifactLineage,
    ArtifactProvenance,
    ArtifactScope,
    DurableArtifactRef,
    compute_artifact_digest,
)
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.contracts.execution_identity import (
    RunId,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
    peek_active_execution_identity,
    require_active_execution_id,
)
from intergrax.runtime.execution.active_execution_budget import (
    bind_root_execution_budget,
    reset_active_execution_budget,
)
from intergrax.runtime.execution.boundary import ExecutionBoundary, ExecutionIdentityBinding
from intergrax.runtime.execution.budget.ledger import create_execution_budget_ledger
from intergrax.runtime.nexus.agents.agent_engine import AgentEngine
from intergrax.runtime.nexus.artifacts.citation import (
    CITATION_UNAVAILABLE_WARNING,
    cite_produced_artifacts,
    cited_reference,
)
from intergrax.runtime.nexus.artifacts.in_memory_artifact_store import InMemoryArtifactStore
from intergrax.runtime.nexus.artifacts.models import Artifact
from intergrax.runtime.nexus.artifacts.spill import ToolOutputSpiller
from intergrax.runtime.nexus.artifacts.sqlite_artifact_store import SQLiteArtifactStore
from intergrax.runtime.nexus.artifacts.store_base import ArtifactStore
from intergrax.runtime.nexus.execution.execution_graph import ExecutionGraph, ExecutionNode
from intergrax.runtime.nexus.execution.graph_executor import GraphExecutor
from intergrax.runtime.nexus.orchestration.graph_runner import agent_result_position_key
from intergrax.runtime.nexus.orchestration.non_progress import node_evidence
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext

from echo.echo_agent import EchoAgent

pytestmark = pytest.mark.unit


def _task() -> Task:
    return Task(tenant_id="t1", user_id="u1", message="cite", context=TaskContext(capability="echo.basic"))


def _foreign(store: InMemoryArtifactStore, artifact_id: str, *, run_id: str, task_id: str, attempt_id: str) -> None:
    store.put(
        Artifact(
            tenant_id="t1",
            artifact_id=artifact_id,
            run_id=run_id,
            step_id=None,
            kind="tool_output",
            mime_type="text/plain",
            created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
            data=artifact_id.encode(),
            size_bytes=len(artifact_id),
            artifact_class=ArtifactClass.TOOL_OUTPUT,
            producer=ArtifactProvenance(created_by_agent_id="echo", created_by_tool_id="report.build"),
            lineage=ArtifactLineage(
                run_id=run_id,
                task_id=task_id,
                attempt_id=attempt_id,
                execution_id=str(mint_execution_id()),
            ),
        )
    )


def _write_during_execution(monkeypatch: pytest.MonkeyPatch, store: ArtifactStore | None, content: str) -> None:
    original = AgentEngine._execute_agent_impl

    async def _spilling(agent, request, uaep_executor, **kwargs):
        identity = peek_active_execution_identity()
        assert identity is not None
        if store is not None:
            ToolOutputSpiller(store, threshold_bytes=1).spill_if_large(
                tenant_id="t1",
                run_id=str(identity[0]),
                tool_id="report.build",
                agent_id="echo",
                content=content,
                task_id=str(request.task_id),
            )
            # Same run and attempt, written by another execution: never this result's evidence.
            run, attempt = str(identity[0]), str(identity[1])
            _foreign(store, "sibling", run_id=run, task_id=str(request.task_id), attempt_id=attempt)
        return await original(agent, request, uaep_executor, **kwargs)

    monkeypatch.setattr(AgentEngine, "_execute_agent_impl", staticmethod(_spilling))


async def _in_execution[T](run_id: RunId, work: Callable[[], Awaitable[T]]) -> T:
    class _Delegate:
        async def execute(self, _request: object) -> T:
            token = bind_root_execution_budget(
                execution_id=require_active_execution_id(),
                ledger=create_execution_budget_ledger(None),
            )
            try:
                return await work()
            finally:
                reset_active_execution_budget(token)

    return await ExecutionBoundary(
        _Delegate(),
        identity=ExecutionIdentityBinding(
            run_id=run_id, attempt_id=mint_attempt_id(), execution_id=mint_execution_id()
        ),
        authority=ParentExecutionAuthority.unknown(),
    ).execute(None)


async def _run(monkeypatch: pytest.MonkeyPatch, store: ArtifactStore | None, content: str = "x" * 64):
    _write_during_execution(monkeypatch, store, content)
    registry = AgentRegistry()
    registry.register(EchoAgent())
    executor = GraphExecutor(registry, artifact_store=store)
    graph = ExecutionGraph(
        graph_id="g1", task_id="task1", nodes=[ExecutionNode(node_id="n1", agent_id="echo", capability="echo.basic")]
    )
    task = _task()
    await _in_execution(mint_run_id(), lambda: executor.execute(graph, task))
    result = graph.nodes[0].execution_result
    assert result is not None
    return task, graph, result


@pytest.mark.asyncio
async def test_result_cites_and_shares_only_what_its_execution_wrote(monkeypatch: pytest.MonkeyPatch) -> None:
    store = InMemoryArtifactStore()

    task, graph, result = await _run(monkeypatch, store)

    assert result.status is AgentExecutionStatus.COMPLETED
    tokens = [token for entry in result.evidence if (token := cited_reference(entry)) is not None]
    assert len(tokens) == 1
    assert tokens[0].artifact_id.startswith("spill_")
    shared = GraphExecutor(AgentRegistry())._context_manager.get_shared_context(task)  # noqa: SLF001
    assert shared is not None
    entry = shared.artifacts[f"n1:{tokens[0].artifact_id}"]
    assert entry.producer_agent_id == "echo"
    assert entry.content_digest == tokens[0].content_digest
    assert "shared_artifact_refusals" not in graph.nodes[0].metadata


@pytest.mark.asyncio
async def test_without_a_store_nothing_is_cited(monkeypatch: pytest.MonkeyPatch) -> None:
    _task_, _graph, result = await _run(monkeypatch, None)

    assert not [entry for entry in result.evidence if cited_reference(entry) is not None]


@pytest.mark.asyncio
async def test_citation_changes_neither_position_nor_repeated_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    _, first_graph, first = await _run(monkeypatch, InMemoryArtifactStore())
    _, second_graph, second = await _run(monkeypatch, InMemoryArtifactStore())

    assert first.evidence != second.evidence
    assert node_evidence(first_graph) == node_evidence(second_graph)
    uncited = first.model_copy(update={"evidence": []})
    assert agent_result_position_key(uncited) == agent_result_position_key(first)


def test_foreign_task_run_and_attempt_are_not_cited() -> None:
    store = InMemoryArtifactStore()
    _foreign(store, "other-task", run_id="r1", task_id="k2", attempt_id="a1")
    _foreign(store, "other-attempt", run_id="r1", task_id="k1", attempt_id="a2")
    executions = frozenset(
        artifact.lineage.execution_id
        for artifact in store.list_for_run("t1", "r1")
        if artifact.lineage is not None and artifact.lineage.execution_id is not None
    )
    result = AgentExecutionResult(agent_id="echo", run_id="r1", status=AgentExecutionStatus.COMPLETED)

    cite_produced_artifacts(
        result, store, tenant_id="t1", task_id="k1", run_id="r1", attempt_id="a1", execution_ids=executions
    )

    assert result.evidence == []


def test_own_citation_is_kept_once_and_unreadable_store_is_reported() -> None:
    store = InMemoryArtifactStore()
    _foreign(store, "own", run_id="r1", task_id="k1", attempt_id="a1")
    lineage = store.get("t1", "own").lineage
    assert lineage is not None and lineage.execution_id is not None
    result = AgentExecutionResult(agent_id="echo", run_id="r1", status=AgentExecutionStatus.COMPLETED)

    def _cite(target: InMemoryArtifactStore) -> None:
        cite_produced_artifacts(
            result,
            target,
            tenant_id="t1",
            task_id="k1",
            run_id="r1",
            attempt_id="a1",
            execution_ids=frozenset({lineage.execution_id or ""}),
        )

    _cite(store)
    _cite(store)
    assert len(result.evidence) == 1

    class _Broken(InMemoryArtifactStore):
        def list_for_run(self, tenant_id: str, run_id: str):
            raise OSError("down")

    _cite(_Broken())
    assert result.warnings == [CITATION_UNAVAILABLE_WARNING]


def test_foreign_task_reference_and_another_producers_label_are_refused_and_recorded() -> None:
    executor = GraphExecutor(AgentRegistry())
    task = _task()
    node = ExecutionNode(node_id="n1", agent_id="echo")

    def _execution(agent_id: str, task_id: str) -> AgentExecutionResult:
        ref = DurableArtifactRef(
            artifact_id="a1",
            artifact_class=ArtifactClass.TOOL_OUTPUT,
            type="report",
            uri="artifact://t1/a1",
            content_digest=compute_artifact_digest(b"a1"),
            size_bytes=2,
            version=1,
            scope=ArtifactScope(tenant_id="t1"),
            producer=ArtifactProvenance(created_by_agent_id=agent_id),
            lineage=ArtifactLineage(run_id=mint_run_id(), task_id=task_id),
        )
        return AgentExecutionResult(
            agent_id=agent_id,
            run_id="r1",
            status=AgentExecutionStatus.COMPLETED,
            artifacts=[ref.model_dump(mode="json")],
        )

    executor._share_node_artifacts(task, node, _execution("echo", str(mint_task_id())))  # noqa: SLF001
    assert executor._context_manager.get_shared_context(task) is None  # noqa: SLF001
    assert len(node.metadata["shared_artifact_refusals"]) == 1

    executor._share_node_artifacts(task, node, _execution("echo", task.task_id))  # noqa: SLF001
    executor._share_node_artifacts(task, node, _execution("intruder", task.task_id))  # noqa: SLF001

    shared = executor._context_manager.get_shared_context(task)  # noqa: SLF001
    assert shared is not None
    assert shared.artifacts["n1:a1"].producer_agent_id == "echo"
    assert len(node.metadata["shared_artifact_refusals"]) == 1


class _LockedStore(SQLiteArtifactStore):
    """A real store whose ``failing`` read hits a locked database."""

    def __init__(self, path: Path, failing: str) -> None:
        super().__init__(path)
        self._failing = failing

    def _locked(self, read: str) -> None:
        if read == self._failing:
            raise sqlite3.OperationalError("database is locked")

    def list_for_run(self, tenant_id: str, run_id: str):
        self._locked("list_for_run")
        return super().list_for_run(tenant_id, run_id)

    def get_version(self, tenant_id: str, artifact_id: str, version: int):
        self._locked("get_version")
        return super().get_version(tenant_id, artifact_id, version)


@pytest.mark.asyncio
@pytest.mark.parametrize("failing", ["list_for_run", "get_version"])
async def test_locked_database_keeps_the_finished_answer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failing: str
) -> None:
    _task_, graph, result = await _run(monkeypatch, _LockedStore(tmp_path / "a.sqlite", failing))

    assert result.status is AgentExecutionStatus.COMPLETED
    assert result.summary
    if failing == "list_for_run":
        assert CITATION_UNAVAILABLE_WARNING in result.warnings
    else:
        assert len(graph.nodes[0].metadata["shared_artifact_refusals"]) == 1


@pytest.mark.asyncio
async def test_direct_agent_path_cites_what_it_wrote(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    store = SQLiteArtifactStore(tmp_path / "a.sqlite")
    _write_during_execution(monkeypatch, store, "x" * 64)
    registry = AgentRegistry()
    registry.register(EchoAgent())
    engine = AgentEngine(registry, artifact_store=store)
    run_id = mint_run_id()
    request = _task().model_copy(update={"agent_id": "echo"}).to_runtime_request(run_id=str(run_id))

    result = await _in_execution(run_id, lambda: engine.run_with_result(request))

    tokens = [token for entry in result.evidence if (token := cited_reference(entry)) is not None]
    assert [token.artifact_id.startswith("spill_") for token in tokens] == [True]
