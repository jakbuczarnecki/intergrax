# © Artur Czarnecki. All rights reserved.

"""AFS-W2-08-P50: EE-final findings D1(a), D2 and D6 are closed at their causes."""

from __future__ import annotations

import pytest
from intergrax.contracts.admitted_root_governance_identity import AdmittedRootGovernanceIdentity
from intergrax.contracts.execution_identity import mint_attempt_id, mint_run_id
from intergrax.runtime.execution.certified_internal_harness_governance_identity import (
    admit_certified_internal_harness_root_governance_identity,
    bind_certified_internal_harness_workspace,
)
from intergrax.runtime.execution.protected_work_admission import StaticCancellationView
from intergrax.runtime.execution.runtime import ExecutionRuntime
from intergrax.runtime.task.task import Task

pytestmark = pytest.mark.unit


def _task(**metadata: object) -> Task:
    return Task(tenant_id="t1", user_id="u1", message="m", metadata=dict(metadata))


# D1(a): no fabricated workspace.
def test_certified_admission_refuses_a_task_without_workspace() -> None:
    with pytest.raises(ValueError, match="workspace_id"):
        admit_certified_internal_harness_root_governance_identity(_task())


def test_certified_admission_uses_the_explicit_task_workspace() -> None:
    admitted = admit_certified_internal_harness_root_governance_identity(_task(workspace_id=" w9 "))
    assert admitted.workspace_id == "w9"


def test_bound_workspace_applies_and_never_overrides_a_carried_one() -> None:
    admit = bind_certified_internal_harness_workspace("w-bound")
    task = _task()
    assert admit(task).workspace_id == "w-bound"
    assert "workspace_id" not in task.metadata
    assert admit(_task(workspace_id="w-bound")).workspace_id == "w-bound"
    with pytest.raises(ValueError, match="does not match"):
        admit(_task(workspace_id="other"))


def test_bound_workspace_must_not_be_blank() -> None:
    with pytest.raises(ValueError):
        bind_certified_internal_harness_workspace("  ")


# D2: a deadline resolver without a real cancellation view is refused at construction.
def test_runtime_refuses_deadline_resolver_without_cancellation_view() -> None:
    class _Delegate:
        async def execute(self, request: object) -> object:  # pragma: no cover
            return request

    class _Resolver:
        monotonic_clock = None

    with pytest.raises(ValueError, match="cancellation view"):
        ExecutionRuntime(_Delegate(), deadline_authority_resolver=_Resolver())  # type: ignore[arg-type]
    ExecutionRuntime(
        _Delegate(),  # type: ignore[arg-type]
        deadline_authority_resolver=_Resolver(),  # type: ignore[arg-type]
        root_cancellation_view=StaticCancellationView(cancelled=False),
    )


def test_composition_builders_require_a_root_cancellation_view() -> None:
    import inspect

    from intergrax.applications._shared import uca6c_marketplace_qualified_execution_composition as m
    from intergrax.integrations.qualification.scoped_adaptive_integration_execution_intake import (
        build_scoped_adaptive_integration_canonical_execution_intake,
    )
    from intergrax.runtime.execution import qualified_capability_execution_composition as q

    for fn in (
        q.build_qualified_capability_execution_dispatch_service,
        q.build_execution_bound_capability_execution_dispatch_service,
        build_scoped_adaptive_integration_canonical_execution_intake,
        m.build_production_marketplace_qualified_capability_execution_dispatch,
        m.build_production_marketplace_configured_execution_bound_dispatch,
    ):
        param = inspect.signature(fn).parameters["root_cancellation_view"]
        assert param.default is inspect.Parameter.empty


class _ProviderCallingDelegate:
    def __init__(self) -> None:
        self.reached = False

    async def execute(self, request: object) -> str:
        from intergrax.runtime.execution.deadline_provider_guard import (
            assert_protected_provider_call_allowed,
        )

        assert_protected_provider_call_allowed()
        self.reached = True
        return "ok"


def _root_context() -> object:
    from intergrax.contracts.delegation_authority import ParentExecutionAuthority
    from intergrax.contracts.execution_identity import mint_execution_id
    from intergrax.runtime.execution.runtime import RootExecutionContext

    return RootExecutionContext(
        run_id=mint_run_id(),
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
        authority=ParentExecutionAuthority.unrestricted_root(),
    )


@pytest.mark.asyncio
async def test_bound_cancellation_view_denies_provider_calls_in_a_root() -> None:
    from intergrax.runtime.execution.deadline_provider_guard import ExecutionProtectedWorkDeniedError

    delegate = _ProviderCallingDelegate()
    runtime = ExecutionRuntime(
        delegate,  # type: ignore[arg-type]
        root_cancellation_view=StaticCancellationView(cancelled=True, reason="cancelled"),
    )
    with pytest.raises(ExecutionProtectedWorkDeniedError):
        await runtime.execute(object(), _root_context())  # type: ignore[arg-type]
    assert delegate.reached is False


def test_experiment_session_without_workspace_is_refused_at_admission(tmp_path) -> None:
    from intergrax.experiments.workflow import ExperimentSession

    assert ExperimentSession(experiments_db=tmp_path / "e.db", tenant_id="t1").workspace_id is None
    task = Task(tenant_id="t1", user_id="u1", message="m")
    with pytest.raises(ValueError, match="workspace_id"):
        admit_certified_internal_harness_root_governance_identity(task)


_ROOT_ADMISSION_REFUSAL = "root governance identity admission failed"


def _echo_registry():  # type: ignore[no-untyped-def]
    from intergrax.runtime.registry.agent_registry import AgentRegistry
    from testing_support.uaep_gate_stubs import UaepPipelineStubAgent

    registry = AgentRegistry()
    registry.register(
        UaepPipelineStubAgent(agent_id="echo", capability="echo.basic", prefix="echo", description="echo")
    )
    return registry


def _intake(client, **params):  # type: ignore[no-untyped-def]
    return client.post(
        "/debug/interactions/intake",
        params={"tenant": "t1", "execute": "true", **params},
        json={"command": "/intergrax", "text": "echo.basic hi", "user_id": "U1", "team_id": "T1"},
    )


def test_debug_app_without_workspace_refuses_execution_and_with_one_completes() -> None:
    from fastapi.testclient import TestClient
    from intergrax.debug.app import create_debug_app
    from intergrax.runtime.task.task import TaskState

    with TestClient(create_debug_app(registry=_echo_registry()), raise_server_exceptions=False) as client:
        refused = _intake(client)
        assert refused.status_code == 200
        assert refused.json()["state"] == TaskState.FAILED.value
        assert refused.json()["answer"].startswith(_ROOT_ADMISSION_REFUSAL)
        assert "requires an explicit workspace_id" in refused.json()["answer"]
    with TestClient(create_debug_app(registry=_echo_registry(), workspace_id="w1")) as client:
        ok = _intake(client)
        assert ok.status_code == 200 and ok.json()["state"] == TaskState.COMPLETED.value


def test_organization_worker_app_without_workspace_refuses_execution(tmp_path) -> None:
    from fastapi.testclient import TestClient
    from intergrax.lab.organization_worker import ORG_WORKER_CAPABILITY, create_organization_worker_lab_app
    from intergrax.runtime.task.task import TaskState

    app = create_organization_worker_lab_app(checkpoints_db_path=tmp_path / "ck.db")
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(
            "/debug/interactions/intake",
            params={"tenant": "t1", "execute": "true"},
            json={
                "command": "/intergrax",
                "text": f"{ORG_WORKER_CAPABILITY} Acme",
                "user_id": "U1",
                "team_id": "T1",
            },
        )
    assert response.status_code == 200
    assert response.json()["state"] == TaskState.FAILED.value
    assert response.json()["answer"].startswith(_ROOT_ADMISSION_REFUSAL)
    assert "requires an explicit workspace_id" in response.json()["answer"]


@pytest.mark.asyncio
async def test_experiment_session_run_refuses_without_workspace_and_carries_it_with_one(tmp_path, monkeypatch) -> None:
    from intergrax.experiments import workflow
    from intergrax.experiments.models import RegisterExperimentRequest
    from intergrax.runtime.task.task import TaskState
    from testing_support.agent_registry_bootstrap import build_harness_registry

    admitted: list[AdmittedRootGovernanceIdentity] = []
    real = workflow.admit_certified_internal_harness_root_governance_identity

    def _record(task: Task):  # type: ignore[no-untyped-def]
        identity = real(task)
        admitted.append(identity)
        return identity

    monkeypatch.setattr(workflow, "admit_certified_internal_harness_root_governance_identity", _record)

    async def _run(workspace_id: str | None, name: str):  # type: ignore[no-untyped-def]
        session = workflow.ExperimentSession(
            experiments_db=tmp_path / f"{name}-e.db",
            trace_db=tmp_path / f"{name}-t.db",
            tenant_id="t1",
            workspace_id=workspace_id,
        )
        record = session.register(
            RegisterExperimentRequest(
                hypothesis="h",
                capability="echo.basic",
                agent_id="echo",
                expected_output="x",
                validation_criteria="non-empty",
            )
        )
        loop = session.build_nexus_loop(build_harness_registry())
        return await session.run(loop=loop, record=record, message="hello")

    with pytest.raises(ValueError, match="requires an explicit workspace_id"):
        await _run(None, "a")
    assert admitted == []
    outcome = await _run("w-exp", "b")
    assert outcome.task_result.state == TaskState.COMPLETED
    assert [i.workspace_id for i in admitted] == ["w-exp"]


def _cancelled() -> StaticCancellationView:
    return StaticCancellationView(cancelled=True, reason="cancelled")


@pytest.mark.parametrize(
    "builder_name",
    ["qualified", "execution_bound", "scoped_adaptive"],
)
def test_view_given_to_each_builder_reaches_the_runtime(builder_name, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from unittest.mock import MagicMock

    import intergrax.integrations.qualification.scoped_adaptive_integration_execution_intake as sa
    from intergrax.runtime.execution import qualified_capability_execution_composition as q
    from intergrax.runtime.execution.runtime import ExecutionRuntime as Real

    seen: list[object] = []

    class _Spy(Real):  # type: ignore[type-arg,misc]
        def __init__(self, *a, **kw):  # type: ignore[no-untyped-def]
            seen.append(kw.get("root_cancellation_view"))
            super().__init__(*a, **kw)

    view = _cancelled()
    if builder_name == "scoped_adaptive":
        monkeypatch.setattr(sa, "ExecutionRuntime", _Spy)
        sa.build_scoped_adaptive_integration_canonical_execution_intake(
            credential_broker=MagicMock(),
            credential_grant_provider=MagicMock(),
            sandbox_security_source=MagicMock(),
            root_cancellation_view=view,
        )
    else:
        monkeypatch.setattr(q, "ExecutionRuntime", _Spy)
        builder = (
            q.build_qualified_capability_execution_dispatch_service
            if builder_name == "qualified"
            else q.build_execution_bound_capability_execution_dispatch_service
        )
        builder(
            handler_registry=MagicMock(),
            runtime_policy_admission=MagicMock(),
            root_cancellation_view=view,
        )
    assert seen == [view]
