# © Artur Czarnecki. All rights reserved.

"""GR-10-R12-R2 — worker production_mode propagation and continuation durability."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from typing import TypedDict
from unittest.mock import MagicMock

import pytest
from intergrax.contracts.execution_continuation import (
    ExecutionContinuationError,
    ExecutionContinuationErrorCode,
)
from intergrax.integrations.providers.relational_store.sqlite.paths import ENV_TASK_CHECKPOINTS_DB
from intergrax.runtime.execution.continuation.persistence import (
    ExecutionContinuationDurableBacking,
    InMemoryExecutionContinuationStateStore,
    execution_continuation_state_store_from_durable_export,
    export_durable_continuation_state,
)
from intergrax.runtime.nexus.context.context_manager import ContextManager
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.nexus_worker_execution import NexusWorkerRuntime
from intergrax.runtime.task.worker_bootstrap import (
    build_nexus_task_execution_registry,
    create_nexus_celery_worker_app,
)
from testing_support.admitted_root_governance_identity import (
    lab_admitted_root_governance_identity_for_task,
)
from testing_support.reference_root_execution_authority_admission import (
    REFERENCE_ROOT_EXECUTION_AUTHORITY_ADMISSION,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO = Path(__file__).resolve().parents[4]
_WORKER_EXECUTION = _REPO / "intergrax/runtime/task/nexus_worker_execution.py"
_WORKER_BOOTSTRAP = _REPO / "intergrax/runtime/task/worker_bootstrap.py"
_WORKER_COMPOSITION = _REPO / "intergrax/runtime/execution/worker_host_task_execution_composition.py"
_ORCHESTRATION_MATERIALIZATION = _REPO / "intergrax/runtime/execution/environment_orchestration_materialization.py"
_QUEUE_WIRING = _REPO / "intergrax/applications/_shared/queue_worker_wiring.py"


def _durable_store():
    return execution_continuation_state_store_from_durable_export(
        export_durable_continuation_state(ExecutionContinuationDurableBacking()),
    )


def _empty_registry() -> AgentRegistry:
    return AgentRegistry()


class _ProductionComposition(TypedDict):
    context_manager: ContextManager
    disable_human_decision_persistence: bool
    disable_task_memory_persistence: bool
    disable_runtime_event_persistence: bool


@pytest.fixture
def production_composition(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _ProductionComposition:
    """Satisfy every other STRICT gate so the continuation store alone decides the outcome."""
    monkeypatch.setenv(ENV_TASK_CHECKPOINTS_DB, str(tmp_path / "tasks.db"))
    return _ProductionComposition(
        context_manager=ContextManager(context_engine=MagicMock(), llm_adapter=MagicMock()),
        disable_human_decision_persistence=True,
        disable_task_memory_persistence=True,
        disable_runtime_event_persistence=True,
    )


def test_gr10_r12_r2_from_registry_requires_explicit_production_mode() -> None:
    signature = inspect.signature(NexusWorkerRuntime.from_registry)
    assert signature.parameters["production_mode"].default is inspect.Parameter.empty


def test_gr10_r12_r2_worker_bootstrap_forwards_production_mode_to_nexus_loop() -> None:
    chain = (
        (_WORKER_EXECUTION, "build_worker_host_task_execution_from_registry", "production_mode"),
        (_WORKER_COMPOSITION, "HostOrchestrationLoopInitSpec", "production_mode"),
        (_ORCHESTRATION_MATERIALIZATION, "NexusLoop", "spec.production_mode"),
    )
    for path, callee, forwarded in chain:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == callee
        ]
        assert calls, f"{path.name}: no {callee} call"
        for call in calls:
            values = {kw.arg: ast.unparse(kw.value) for kw in call.keywords if kw.arg}
            assert values.get("production_mode") == forwarded, f"{path.name}: {callee}"


def test_gr10_r12_r2_worker_bootstrap_no_implicit_continuation_wire() -> None:
    bootstrap = _WORKER_BOOTSTRAP.read_text(encoding="utf-8")
    assert "wire_execution_continuation_state_store" not in bootstrap


def test_gr10_r12_r2_production_worker_no_store_blocks(
    production_composition: _ProductionComposition,
) -> None:
    with pytest.raises(ExecutionContinuationError) as exc:
        NexusWorkerRuntime.from_registry(
            _empty_registry(),
            production_mode=True,
            **production_composition,
            admit_root_governance_identity=lab_admitted_root_governance_identity_for_task,
            host_tenant_id="t1",
            root_authority_admission=REFERENCE_ROOT_EXECUTION_AUTHORITY_ADMISSION,
            execution_continuation_state_store=None,
        )
    assert exc.value.code is ExecutionContinuationErrorCode.NON_DURABLE_CONTINUATION_STORE


def test_gr10_r12_r2_production_worker_in_memory_blocks(
    production_composition: _ProductionComposition,
) -> None:
    store = InMemoryExecutionContinuationStateStore()
    with pytest.raises(ExecutionContinuationError) as exc:
        NexusWorkerRuntime.from_registry(
            _empty_registry(),
            production_mode=True,
            **production_composition,
            admit_root_governance_identity=lab_admitted_root_governance_identity_for_task,
            host_tenant_id="t1",
            root_authority_admission=REFERENCE_ROOT_EXECUTION_AUTHORITY_ADMISSION,
            execution_continuation_state_store=store,
        )
    assert exc.value.code is ExecutionContinuationErrorCode.NON_DURABLE_CONTINUATION_STORE


class _CustomNonDurableStore(InMemoryExecutionContinuationStateStore):
    """Plugin-shaped store with is_durable=False."""


def test_gr10_r12_r2_production_worker_custom_non_durable_blocks(
    production_composition: _ProductionComposition,
) -> None:
    with pytest.raises(ExecutionContinuationError) as exc:
        NexusWorkerRuntime.from_registry(
            _empty_registry(),
            production_mode=True,
            **production_composition,
            admit_root_governance_identity=lab_admitted_root_governance_identity_for_task,
            host_tenant_id="t1",
            root_authority_admission=REFERENCE_ROOT_EXECUTION_AUTHORITY_ADMISSION,
            execution_continuation_state_store=_CustomNonDurableStore(),
        )
    assert exc.value.code is ExecutionContinuationErrorCode.NON_DURABLE_CONTINUATION_STORE


def test_gr10_r12_r2_production_worker_durable_passes(
    production_composition: _ProductionComposition,
) -> None:
    store = _durable_store()
    runtime = NexusWorkerRuntime.from_registry(
        _empty_registry(),
        production_mode=True,
        **production_composition,
        admit_root_governance_identity=lab_admitted_root_governance_identity_for_task,
        host_tenant_id="t1",
        root_authority_admission=REFERENCE_ROOT_EXECUTION_AUTHORITY_ADMISSION,
        execution_continuation_state_store=store,
    )
    assert runtime.host_execution is not None


def test_gr10_r12_r2_lab_worker_implicit_in_memory_passes() -> None:
    runtime = NexusWorkerRuntime.from_registry(
        _empty_registry(),
        production_mode=False,
        admit_root_governance_identity=lab_admitted_root_governance_identity_for_task,
        host_tenant_id="t1",
        root_authority_admission=REFERENCE_ROOT_EXECUTION_AUTHORITY_ADMISSION,
        execution_continuation_state_store=None,
    )
    assert runtime.host_execution is not None


def test_gr10_r12_r2_build_registry_production_without_store_blocks(
    production_composition: _ProductionComposition,
) -> None:
    with pytest.raises(ExecutionContinuationError) as exc:
        build_nexus_task_execution_registry(
            _empty_registry(),
            production_mode=True,
            **production_composition,
            admit_root_governance_identity=lab_admitted_root_governance_identity_for_task,
            host_tenant_id="t1",
            root_authority_admission=REFERENCE_ROOT_EXECUTION_AUTHORITY_ADMISSION,
        )
    assert exc.value.code is ExecutionContinuationErrorCode.NON_DURABLE_CONTINUATION_STORE


def test_gr10_r12_r2_queue_wiring_passes_production_mode_kwarg() -> None:
    source = _QUEUE_WIRING.read_text(encoding="utf-8")
    assert "production_mode: bool" in source
    assert "production_mode=production_mode" in source


def test_gr10_r12_r2_celery_root_requires_production_mode() -> None:
    signature = inspect.signature(create_nexus_celery_worker_app)
    assert signature.parameters["production_mode"].default is inspect.Parameter.empty
