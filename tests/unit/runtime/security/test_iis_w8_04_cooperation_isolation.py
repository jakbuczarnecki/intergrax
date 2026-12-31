# © Artur Czarnecki. All rights reserved.

"""IIS-W8-04 — cross-tenant negative matrix for the cooperation paths, one case per path.

Process-local only; nothing here proves distributed isolation (open decision DEC-07).
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from intergrax.contracts.accepted_goal import (
    AcceptedGoal,
    AcceptedGoalId,
    GoalCriterionId,
    GoalRevisionRef,
    GoalSuccessCriterion,
    mint_accepted_goal_id,
)
from intergrax.contracts.actor_identity import ActorKind
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.agent_handoff import AgentHandoff
from intergrax.contracts.agent_message import AgentMessage, AgentMessageKind, AgentMessageRefusal
from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.agent_runtime_governance import AgentIdentity
from intergrax.contracts.decision_verification import VerificationStageKind
from intergrax.contracts.execution_capacity_admission import (
    ExecutionCapacityAdmissionRequest,
    ExecutionCapacityOverloadMode,
    ExecutionCapacityPolicy,
)
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
)
from intergrax.contracts.execution_retry import ObstacleClass
from intergrax.contracts.shared_context import SharedContextView
from intergrax.memory.contracts.memory_control import (
    MemoryControlAccessDenied,
    MemoryControlPlaneScope,
    MemoryControlScopeRef,
)
from intergrax.memory.contracts.trusted_experience import (
    ExperienceAuthorizationDenied,
    ExperienceOutcomeKind,
    ExperiencePublicationRequest,
    ExperienceRetrievalQuery,
    ExperienceScope,
)
from intergrax.memory.memory_scope_authority import assert_memory_scope_authorized
from intergrax.memory.trusted_experience_service import InMemoryTrustedExperienceService
from intergrax.runtime.events.persistence_contract import (
    EvidenceTenantRoutingMismatchError,
    resolve_event_tenant_id,
)
from intergrax.runtime.execution.agent_runtime_io import canonical_runtime_request_tenant_id
from intergrax.runtime.execution.authority.goal_binding import GoalAdmissionRefusal, accepted_goal_refusal
from intergrax.runtime.execution.local_execution_capacity_admission import (
    ExecutionCapacityQueueFullError,
    LocalExecutionCapacityAdmission,
)
from intergrax.runtime.execution.reliability.default_failure_classifier import resolve_obstacle
from intergrax.runtime.nexus.agents.shared_context_bridge import persist_view, view_from_task_metadata
from intergrax.runtime.nexus.artifacts.governed_access import ArtifactAccessContext
from intergrax.runtime.nexus.context.context_distribution import (
    ContextDistributionRefusal,
    ContextDistributionRefused,
)
from intergrax.runtime.nexus.context.context_manager import ContextManager
from intergrax.runtime.nexus.context.shared_artifact_access import read_shared_artifact
from intergrax.runtime.nexus.context.shared_task_context import (
    SharedArtifactEntry,
    SharedArtifactRefusal,
    SharedArtifactRefused,
    SharedTaskContext,
    save_shared_task_context,
)
from intergrax.runtime.nexus.execution.execution_graph import ExecutionGraph, ExecutionNode
from intergrax.runtime.nexus.handoff import AgentMessageRefusedError, HandoffCoordinator
from intergrax.runtime.nexus.session.in_memory_session_storage import InMemorySessionStorage
from intergrax.runtime.nexus.session.session_lifecycle import SessionLifecycleCoordinator
from intergrax.runtime.nexus.uaep.uaep_executor import UAEPExecutor
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext
from intergrax.runtime.task_memory.memory_view import MemoryViewAccessDenied, PolicyScopedMemoryView
from intergrax.runtime.task_memory.stores.memory_task_memory_store import InMemoryTaskMemoryStore

pytestmark = pytest.mark.unit

_GOAL_ID: AcceptedGoalId = mint_accepted_goal_id()
_REVISION = GoalRevisionRef(goal_id=_GOAL_ID, revision=1, digest="sha256:" + "a" * 64)
_NOW = datetime(2026, 12, 26, tzinfo=UTC)


def _task(tenant_id: str = "t1") -> Task:
    return Task(tenant_id=tenant_id, user_id=f"user-{tenant_id}", message="work", context=TaskContext())


def _node(node_id: str = "n2", depends_on: list[str] | None = None) -> ExecutionNode:
    return ExecutionNode(node_id=node_id, agent_id="reader", depends_on=depends_on or [])


def _result(summary: str) -> AgentExecutionResult:
    return AgentExecutionResult(agent_id="writer", run_id="r", status=AgentExecutionStatus.COMPLETED, summary=summary)


def _goal(tenant_id: str) -> AcceptedGoal:
    criterion = GoalSuccessCriterion(
        criterion_id=GoalCriterionId("c1"),
        statement="statement",
        mandatory=True,
        verification_stage_kind=VerificationStageKind("deterministic.domain_oracle"),
        verification_ref="oracle:x@1",
        evidence_expectation="digest",
    )
    return AcceptedGoal(
        goal_id=_GOAL_ID,
        tenant_id=tenant_id,
        revision=1,
        parent=None,
        objective="objective of the other tenant",
        success_criteria=(criterion,),
        constraints=(),
        scope_refs=("scope:x",),
        input_refs=("input:x",),
        budget_ref="budget:x",
        policy_refs=("policy:x",),
        accepted_by_kind=ActorKind.USER,
        accepted_by_actor_id="user-1",
        accepted_at=_NOW,
    )


def _context_refusal(build: object) -> ContextDistributionRefused:
    with pytest.raises(ContextDistributionRefused) as caught:
        build()  # type: ignore[operator]
    assert caught.value.reason is ContextDistributionRefusal.FOREIGN_TENANT
    return caught.value


def test_goal_of_another_tenant_is_refused_at_admission_and_in_context() -> None:
    goal = _goal("t2")

    assert accepted_goal_refusal(goal.revision_ref, tenant_id="t1", goal=goal) is GoalAdmissionRefusal.TENANT_MISMATCH
    refused = _context_refusal(lambda: ContextManager().build_agent_context(_task(), _node(), {}, accepted_goal=goal))
    assert goal.objective not in str(refused)
    assert "t2" not in str(refused)


def test_child_request_metadata_cannot_replace_the_run_tenant() -> None:
    request = SimpleNamespace(tenant_id="t1", metadata={"tenant_id": "t2"})

    with pytest.raises(ValueError, match="cannot override"):
        canonical_runtime_request_tenant_id(request)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="required"):
        canonical_runtime_request_tenant_id(SimpleNamespace(tenant_id=" ", metadata={}))  # type: ignore[arg-type]


def test_shared_context_of_another_task_is_refused_before_it_is_read() -> None:
    manager = ContextManager()
    foreign = _task("t2")
    manager.record_node_output(foreign, _node("n1"), _result("secret of t2"))
    task = _task()
    task.metadata.update(foreign.metadata)

    for attempt in (
        lambda: manager.build_agent_context(task, _node(depends_on=["n1"]), {}),
        lambda: manager.get_shared_context(task),
        lambda: manager.record_node_output(task, _node("n3"), _result("own")),
        lambda: manager.messages_for(task, "reader"),
    ):
        refused = _context_refusal(attempt)
        assert "secret" not in str(refused)
        assert str(foreign.task_id) not in str(refused)


def test_task_tenant_must_be_present_and_equal_the_run_identity() -> None:
    manager = ContextManager()
    missing = _task().model_copy(update={"tenant_id": ""})
    other = _task().model_copy(update={"canonical_identity": RequestIdentity(tenant_id="t2", user_id="u")})

    _context_refusal(lambda: manager.build_agent_context(missing, _node(), {}))
    _context_refusal(lambda: manager.build_agent_context(other, _node(), {}))


def _message(tenant_id: str, execution_id: str) -> AgentMessage:
    return AgentMessage(
        kind=AgentMessageKind.QUESTION,
        sender_agent_id="asker",
        recipient_agent_id="reader",
        tenant_id=tenant_id,
        execution_id=execution_id,
        correlation_id="c1",
        causation_id="n1",
        revision=_REVISION,
        position=1,
        content={"text": "secret of t2"},
    )


def test_foreign_tenant_message_is_refused_on_route_and_on_read() -> None:
    manager = ContextManager()
    task = _task()
    execution_id = mint_execution_id()
    message = _message("t2", execution_id)

    with pytest.raises(AgentMessageRefusedError) as caught:
        HandoffCoordinator(AgentRegistry()).route_message(
            message,
            task=task,
            graph=ExecutionGraph(graph_id="g", task_id=task.task_id, nodes=[]),
            context=manager,
            from_agent_id="asker",
            execution_id=execution_id,
            accepted_revision=_REVISION,
        )
    assert caught.value.reason is AgentMessageRefusal.FOREIGN_TENANT
    assert "secret" not in str(caught.value)

    save_shared_task_context(task, SharedTaskContext(task_id=task.task_id, messages=[message]))
    _context_refusal(lambda: manager.messages_for(task, "reader"))


class _UnreachablePort:
    def read(self, *_args: object, **_kwargs: object) -> object:
        raise AssertionError("the store must not be reached")


def _with_foreign_artifact(task: Task) -> None:
    entry = SharedArtifactEntry(artifact_id="art-of-t2", kind="report", tenant_id="t2", task_id=task.task_id)
    save_shared_task_context(task, SharedTaskContext(task_id=task.task_id, artifacts={"report": entry}))


def test_artifact_of_another_tenant_is_not_read_handed_off_or_replaced() -> None:
    task = _task()
    _with_foreign_artifact(task)
    access = ArtifactAccessContext(
        agent=AgentIdentity(agent_id="reader", tenant_id="t2"),
        task_id=task.task_id,
        run_id=mint_run_id(),
        attempt_id=mint_attempt_id(),
    )
    with pytest.raises(SharedArtifactRefused) as read:
        read_shared_artifact(task, "report", port=_UnreachablePort(), access_context=access)  # type: ignore[arg-type]
    assert read.value.reason is SharedArtifactRefusal.FOREIGN_TENANT

    handoff = AgentHandoff(from_agent_id="reader", to_agent_id="other", reason="r", artifacts=["report"])
    result = HandoffCoordinator(AgentRegistry()).validate(handoff, from_agent_id="reader", task=task)
    assert not result.valid
    assert result.artifact_refusal is SharedArtifactRefusal.FOREIGN_TENANT
    assert not any("art-of-t2" in error for error in result.errors)

    with pytest.raises(SharedArtifactRefused) as write:
        ContextManager().put_artifact(
            task,
            label="report",
            artifact=SimpleNamespace(artifact_id="mine", kind="report", size_bytes=1),  # type: ignore[arg-type]
        )
    assert write.value.reason is SharedArtifactRefusal.FOREIGN_TENANT


def test_memory_tool_view_and_scope_keep_tenant_and_principal_apart() -> None:
    identity = RequestIdentity(tenant_id="t1", user_id="u1")
    exec_ctx = SimpleNamespace(
        canonical_request_identity=identity,
        task_id=mint_task_id(),
        metadata={"memory_scope_tenant_id": "t2"},
    )
    with pytest.raises(MemoryViewAccessDenied):
        PolicyScopedMemoryView(exec_ctx, InMemoryTaskMemoryStore())  # type: ignore[arg-type]

    for scope in (
        MemoryControlScopeRef(kind=MemoryControlPlaneScope.TASK, tenant_id="t2"),
        MemoryControlScopeRef(kind=MemoryControlPlaneScope.USER, tenant_id="t1", user_id="u2"),
        MemoryControlScopeRef(kind=MemoryControlPlaneScope.SESSION, tenant_id="t1", user_id="u2", session_id="s"),
        MemoryControlScopeRef(kind=MemoryControlPlaneScope.TASK, tenant_id="t1", user_id="u2"),
    ):
        with pytest.raises(MemoryControlAccessDenied):
            assert_memory_scope_authorized(identity, scope)


def test_evidence_routed_to_another_tenant_is_not_persisted() -> None:
    with pytest.raises(EvidenceTenantRoutingMismatchError):
        resolve_event_tenant_id(SimpleNamespace(tenant_id="t1"), "t2")  # type: ignore[arg-type]


def test_experience_is_published_and_retrieved_inside_its_tenant_scope_only() -> None:
    # Present checks only: retrieval takes no identity yet (open until IIS-W7-03).
    own = ExperienceScope("t1", "ws")
    foreign = ExperienceScope("t2", "ws")
    service = InMemoryTrustedExperienceService(authorized_publishers={own: frozenset({"pub"})})
    request = ExperiencePublicationRequest(
        scope=own,
        publisher_id="pub",
        experience_id="e1",
        task_class="tc",
        domain="d",
        baseline_version="v1",
        candidate_version="v2",
        change_summary="x",
        applicable_conditions=(),
        outcome=ExperienceOutcomeKind.VERIFIED_IMPROVEMENT,
        evaluation_refs=("ev",),
        failure_modes=(),
        provenance_ref="prov",
        observed_at=datetime.now(UTC),
        confidence=0.9,
        limitations=(),
        retention=timedelta(days=1),
    )
    with pytest.raises(ExperienceAuthorizationDenied):
        service.publish(replace(request, scope=foreign))
    service.publish(request)

    query = ExperienceRetrievalQuery(
        scope=foreign,
        task_class="tc",
        domain="d",
        reference_time=datetime.now(UTC),
        max_age=timedelta(days=1),
    )
    assert service.retrieve(query) == ()
    assert not service.delete(foreign, "e1", at=datetime.now(UTC))


async def _settle() -> None:
    for _ in range(50):
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_two_tenants_under_load_stay_apart_and_the_noisy_one_is_bounded() -> None:
    admission = LocalExecutionCapacityAdmission(
        ExecutionCapacityPolicy(
            max_concurrent_root_executions=1,
            overload_mode=ExecutionCapacityOverloadMode.WAIT_WITH_TIMEOUT,
            wait_timeout_seconds=600.0,
        ),
        max_waiting=8,
        max_waiting_per_tenant=3,
    )
    manager = ContextManager()
    order: list[str] = []
    messages: dict[str, list[str]] = {"noisy": [], "quiet": []}

    def request(tenant_id: str) -> ExecutionCapacityAdmissionRequest:
        return ExecutionCapacityAdmissionRequest(
            tenant_id=tenant_id,
            task_id=mint_task_id(),
            run_id=mint_run_id(),
            attempt_id=mint_attempt_id(),
            execution_id=mint_execution_id(),
        )

    async def run(tenant_id: str) -> None:
        permit = await admission.acquire(request(tenant_id))
        task = _task(tenant_id)
        manager.record_node_output(task, _node("n1"), _result(f"marker-{tenant_id}"))
        await asyncio.sleep(0)
        bundle = manager.build_agent_context(task, _node(depends_on=["n1"]), {"n1": _result(f"marker-{tenant_id}")})
        messages[tenant_id].append(bundle.message)
        order.append(tenant_id)
        await permit.release()

    held = await admission.acquire(request("noisy"))
    jobs = [asyncio.create_task(run("noisy")) for _ in range(5)]
    await _settle()
    jobs.append(asyncio.create_task(run("quiet")))
    await _settle()
    await held.release()
    outcomes = await asyncio.gather(*jobs, return_exceptions=True)

    refused = [item for item in outcomes if item is not None]
    assert [type(item) for item in refused] == [ExecutionCapacityQueueFullError] * 2
    assert order == ["noisy", "quiet", "noisy", "noisy"]
    assert all("marker-quiet" not in text for text in messages["noisy"])
    assert all("marker-noisy" not in text for text in messages["quiet"])


def test_bridge_refuses_a_context_bound_to_another_task_and_keeps_it() -> None:
    metadata: dict[str, object] = {}
    persist_view(metadata, SharedContextView(task_id="task-own", structured_outputs={"k": {"v": 1}}))
    stored = dict(metadata)

    for attempt in (
        lambda: view_from_task_metadata(metadata, task_id="task-other"),
        lambda: persist_view(metadata, SharedContextView(task_id="task-other")),
    ):
        with pytest.raises(SharedArtifactRefused) as refused:
            attempt()
        assert refused.value.reason is SharedArtifactRefusal.FOREIGN_TASK
        assert "task-own" not in str(refused.value)
    assert metadata == stored


def test_uaep_refuses_a_foreign_task_context_before_attaching_it() -> None:
    metadata: dict[str, object] = {}
    persist_view(metadata, SharedContextView(task_id="task-own"))
    exec_ctx = SimpleNamespace(task_id="task-other", metadata={})

    with pytest.raises(SharedArtifactRefused):
        UAEPExecutor._attach_shared_context(exec_ctx, SimpleNamespace(metadata=metadata))
    assert exec_ctx.metadata == {}


@pytest.mark.asyncio
async def test_session_of_another_user_is_not_resumed() -> None:
    lifecycle = SessionLifecycleCoordinator(InMemorySessionStorage())
    await lifecycle.get_or_create_session(tenant_id="tenant-a", user_id="user-a", session_id="s-1")

    with pytest.raises(MemoryControlAccessDenied) as refused:
        await lifecycle.get_or_create_session(tenant_id="tenant-a", user_id="user-b", session_id="s-1")
    assert "user-a" not in str(refused.value)


def test_typed_tenant_refusals_route_to_the_isolation_obstacle() -> None:
    for reason in (
        SharedArtifactRefusal.FOREIGN_TENANT,
        ContextDistributionRefusal.FOREIGN_TENANT,
        AgentMessageRefusal.FOREIGN_TENANT,
    ):
        assert resolve_obstacle(reason).obstacle_class is ObstacleClass.TENANT_ISOLATION_ATTEMPT
