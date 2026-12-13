# © Artur Czarnecki. All rights reserved.

"""AFS-W2-08-P50: EE-final findings D1(a), D2 and D6 are closed at their causes."""

from __future__ import annotations

import pytest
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
