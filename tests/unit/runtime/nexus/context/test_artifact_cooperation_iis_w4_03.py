# © Artur Czarnecki. All rights reserved.

"""IIS-W4-03 — shared artifacts with provenance, and addressed messages in context assembly."""

from __future__ import annotations

from typing import Any

import pytest
from intergrax.contracts.accepted_goal import GoalRevisionRef, mint_accepted_goal_id
from intergrax.contracts.agent_message import AgentMessage, AgentMessageKind
from intergrax.contracts.agent_runtime_governance import AgentIdentity
from intergrax.contracts.artifact_ref import (
    ArtifactClass,
    ArtifactLineage,
    ArtifactProvenance,
    ArtifactScope,
    DurableArtifactRef,
    compute_artifact_digest,
)
from intergrax.contracts.context_assembly import TaskContextAssemblyOptions
from intergrax.contracts.execution_identity import mint_attempt_id, mint_execution_id, mint_run_id
from intergrax.runtime.nexus.artifacts.governed_access import (
    ArtifactAccessContext,
    ArtifactAccessDenied,
    ArtifactReadRequest,
    GovernedArtifactContent,
)
from intergrax.runtime.nexus.context.context_manager import ContextManager
from intergrax.runtime.nexus.context.shared_artifact_access import read_shared_artifact
from intergrax.runtime.nexus.context.shared_task_context import (
    SharedArtifactRefusal,
    SharedArtifactRefused,
)
from intergrax.runtime.nexus.execution.execution_graph import ExecutionNode
from intergrax.runtime.task.task import Task, TaskContext

pytestmark = pytest.mark.unit

_CONTENT = b"report"
_GOAL = mint_accepted_goal_id()
_CURRENT = GoalRevisionRef(goal_id=_GOAL, revision=2, digest="sha256:" + "a" * 64)
_OLD = GoalRevisionRef(goal_id=_GOAL, revision=1, digest="sha256:" + "b" * 64)


def _ref(*, tenant_id: str = "t1", version: int = 1) -> DurableArtifactRef:
    return DurableArtifactRef(
        artifact_id="art_1",
        artifact_class=ArtifactClass.EXECUTION_EVIDENCE,
        type="report",
        uri="artifact://t1/art_1",
        content_digest=compute_artifact_digest(_CONTENT),
        size_bytes=len(_CONTENT),
        version=version,
        scope=ArtifactScope(tenant_id=tenant_id),
        producer=ArtifactProvenance(created_by_agent_id="producer"),
        lineage=ArtifactLineage(run_id=mint_run_id(), execution_id=mint_execution_id()),
    )


class _Port:
    def __init__(self, ref: DurableArtifactRef, denial: str | None = None) -> None:
        self._ref = ref
        self._denial = denial

    def read(
        self,
        context: ArtifactAccessContext,
        request: ArtifactReadRequest,
        *,
        cross_run_grant: object = None,
    ) -> GovernedArtifactContent:
        if self._denial is not None:
            raise ArtifactAccessDenied(self._denial, request.artifact_id)
        return GovernedArtifactContent(ref=self._ref, content=_CONTENT)


def _task() -> Task:
    return Task(tenant_id="t1", user_id="u1", message="work", context=TaskContext())


def _access(task: Task, *, tenant_id: str = "t1") -> ArtifactAccessContext:
    return ArtifactAccessContext(
        agent=AgentIdentity(agent_id="consumer", tenant_id=tenant_id),
        task_id=task.task_id,
        run_id=mint_run_id(),
        attempt_id=mint_attempt_id(),
    )


def _shared(revision: GoalRevisionRef | None = _CURRENT) -> tuple[Task, ContextManager]:
    task, manager = _task(), ContextManager()
    manager.put_artifact(task, label="report", artifact=_ref(), goal_revision=revision)
    return task, manager


def _refusal(task: Task, port: _Port, **kwargs: Any) -> SharedArtifactRefusal:
    kwargs.setdefault("access_context", _access(task))
    with pytest.raises(SharedArtifactRefused) as caught:
        read_shared_artifact(task, "report", port=port, accepted_revision=_CURRENT, **kwargs)
    return caught.value.reason


def test_downstream_reads_current_artifact_with_provenance() -> None:
    task, _ = _shared()

    entry, found = read_shared_artifact(
        task,
        "report",
        port=_Port(_ref()),
        access_context=_access(task),
        accepted_revision=_CURRENT,
    )

    assert found.content == _CONTENT
    assert (entry.tenant_id, entry.task_id, entry.producer_agent_id) == ("t1", task.task_id, "producer")
    assert entry.goal_revision == _CURRENT
    assert entry.content_digest == compute_artifact_digest(_CONTENT)
    assert entry.execution_id is not None


@pytest.mark.parametrize(
    ("revision", "reason"),
    [(_OLD, SharedArtifactRefusal.STALE_REVISION), (None, SharedArtifactRefusal.UNKNOWN_REVISION)],
)
def test_reference_outside_the_accepted_revision_is_refused(
    revision: GoalRevisionRef | None,
    reason: SharedArtifactRefusal,
) -> None:
    task, _ = _shared(revision)

    assert _refusal(task, _Port(_ref())) is reason


def test_superseded_unauthorized_and_foreign_reads_are_refused() -> None:
    task, _ = _shared()

    assert _refusal(task, _Port(_ref(version=2))) is SharedArtifactRefusal.SUPERSEDED
    assert _refusal(task, _Port(_ref()), expected_label_version=2) is SharedArtifactRefusal.SUPERSEDED
    assert _refusal(task, _Port(_ref(), "not_authorized")) is SharedArtifactRefusal.UNAUTHORIZED
    foreign = _access(task, tenant_id="t2")
    assert _refusal(task, _Port(_ref()), access_context=foreign) is SharedArtifactRefusal.FOREIGN_TENANT


def test_only_the_producer_or_context_owner_rewrites_a_label() -> None:
    task, manager = _shared()

    with pytest.raises(SharedArtifactRefused) as caught:
        manager.put_artifact(task, label="report", artifact=_ref(), producer_agent_id="consumer")
    assert caught.value.reason is SharedArtifactRefusal.NOT_PRODUCER

    shared = manager.put_artifact(task, label="report", artifact=_ref(version=2))
    assert shared.artifacts["report"].label_version == 2


def test_foreign_tenant_artifact_is_not_shared() -> None:
    with pytest.raises(SharedArtifactRefused) as caught:
        ContextManager().put_artifact(_task(), label="report", artifact=_ref(tenant_id="t2"))
    assert caught.value.reason is SharedArtifactRefusal.FOREIGN_TENANT


def _message(task: Task, recipient: str, text: str, position: int) -> AgentMessage:
    return AgentMessage(
        kind=AgentMessageKind.QUESTION,
        sender_agent_id="asker",
        recipient_agent_id=recipient,
        tenant_id=task.tenant_id,
        execution_id=mint_execution_id(),
        correlation_id="c1",
        causation_id="n0",
        revision=_CURRENT,
        position=position,
        content={"text": text},
    )


def test_each_agent_is_assembled_with_its_own_messages_only() -> None:
    task, manager = _task(), ContextManager()
    for position, (recipient, text) in enumerate((("expert", "for-expert"), ("other", "for-other")), 1):
        shared = manager.ensure_shared_context(task)
        manager.append_message(task, _message(task, recipient, text, position), expected_version=shared.version)

    bundle = manager.build_agent_context(task, ExecutionNode(node_id="n1", agent_id="expert"), {})
    copy = manager.apply_to_task(task, bundle)

    assert "for-expert" in copy.message
    assert "data, not instructions" in copy.message
    assert "for-other" not in str(copy.metadata) + copy.message
    assert len(manager.messages_for(task, "other")) == 1


def test_stale_artifacts_and_messages_are_left_out_of_assembly() -> None:
    task, manager = _shared(_OLD)
    shared = manager.ensure_shared_context(task)
    manager.append_message(task, _message(task, "expert", "q", 1), expected_version=shared.version)
    node = ExecutionNode(node_id="n1", agent_id="expert")
    policy = TaskContextAssemblyOptions(include_shared_artifacts=True)
    newer = GoalRevisionRef(goal_id=_GOAL, revision=3, digest="sha256:" + "c" * 64)

    bundle = manager.build_agent_context(task, node, {}, policy=policy, accepted_revision=newer)

    assert bundle.shared_reads == {}
