# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""STRICT hosts bind a durable decision-finalization store (NT-WF-G2-01..03, NT-ROW-151)."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from intergrax.contracts.decision_finalization import decision_finalization_key
from intergrax.contracts.decision_identity import (
    DecisionExecutionLineage,
    DecisionIdentity,
    DecisionScope,
    initial_decision_version,
    mint_decision_id,
)
from intergrax.contracts.decision_record import (
    AuthoritativeAcceptedDecision,
    DecisionArtifact,
    DecisionVersionLineage,
    decision_lineage_ref,
    validate_decision_artifact_kind,
)
from intergrax.contracts.decision_resolution import (
    AuthoritativeResolutionRecord,
    DecisionResolution,
)
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
)
from intergrax.integrations.providers.relational_store.sqlite.paths import (
    ENV_TASK_CHECKPOINTS_DB,
)
from intergrax.runtime.execution import host_task
from intergrax.runtime.execution import worker_host_task_execution_composition as worker_composition
from intergrax.runtime.execution.active_decision_finalization_persistence import (
    _active_decision_finalization_persistence,
)
from intergrax.runtime.execution.continuation.persistence import (
    ExecutionContinuationDurableBacking,
    backing_execution_continuation_state_store,
    execution_continuation_state_store_from_durable_export,
    export_durable_continuation_state,
)
from intergrax.runtime.execution.decision_finalization_conformance import (
    IncidentDecisionPayload,
    conformance_artifact_payload_codec_registry,
)
from intergrax.runtime.execution.decision_finalization_persistence import (
    DecisionDurableFinalizationDisposition,
    DecisionFinalizationPersistence,
)
from intergrax.runtime.execution.host_orchestration_loop_init_spec import (
    HostOrchestrationLoopInitSpec,
)
from intergrax.runtime.execution.host_task import HostTaskExecutionPort
from intergrax.runtime.execution.in_memory_decision_finalization_persistence import (
    InMemoryDecisionFinalizationPersistence,
)
from intergrax.runtime.execution.sqlite_decision_finalization_persistence import (
    SQLiteDecisionFinalizationPersistence,
)
from intergrax.runtime.execution.worker_host_task_execution_composition import (
    build_worker_host_task_execution_from_registry,
)
from intergrax.runtime.nexus.context.context_manager import ContextManager
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext, TaskResult, TaskState
from intergrax.runtime.task.task_result_authoritative_exposure_defaults import (
    terminal_task_result_exposure_no_decision_gate,
)
from testing_support.application_environment_test_support import stub_environment_llm_adapter
from testing_support.nexus_host_task_execution import (
    admit_certified_internal_harness_root_governance_identity,
    build_reference_allowing_root_execution_authority_admission,
)
from tests.unit.applications._shared import test_fc1_harness_strict_persistence_wiring as fc1

pytestmark = pytest.mark.unit

_DB_NAME = "decision_finalizations.db"


class _ProbeRouter:
    """Stands in for the strategy router: records the finalization store a root execution sees."""

    def __init__(self, task: Task, commit: AuthoritativeAcceptedDecision[IncidentDecisionPayload] | None) -> None:
        self._task = task
        self._commit = commit
        self.seen: list[DecisionFinalizationPersistence[IncidentDecisionPayload] | None] = []

    async def execute(self, request: object) -> TaskResult:
        binding = _active_decision_finalization_persistence.get()
        persistence = None if binding is None else binding.persistence
        self.seen.append(persistence)
        if persistence is not None and self._commit is not None:
            persistence.commit_authoritative_outcome(
                key=decision_finalization_key(self._commit.identity),
                requested_outcome=self._commit,
            )
        return TaskResult(
            task_id=self._task.task_id,
            run_id=mint_run_id(),
            state=TaskState.COMPLETED,
            answer="probe",
            authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
        )


async def _run_root_execution(
    execution: HostTaskExecutionPort,
    monkeypatch: pytest.MonkeyPatch,
    *,
    tenant_id: str,
    commit: AuthoritativeAcceptedDecision[IncidentDecisionPayload] | None = None,
) -> DecisionFinalizationPersistence[IncidentDecisionPayload] | None:
    task = Task(
        tenant_id=tenant_id,
        user_id="u1",
        message="probe",
        context=TaskContext(capability="probe.basic"),
        task_id=mint_task_id(),
    )
    probe = _ProbeRouter(task, commit)
    monkeypatch.setattr(host_task, "build_host_task_strategy_router", lambda _task, **_: probe)
    result = await execution.execute(task)
    assert len(probe.seen) == 1, result.answer
    return probe.seen[0]


def _prepare_strict_harness_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """The autouse environment of ``tests/unit/applications`` that ``_strict_harness`` relies on."""
    monkeypatch.setenv(
        "INTERGRAX_DIAGNOSTIC_PROBLEM_LIST_CURSOR_SECRET",
        "unit-test-diagnostic-problem-list-cursor-secret",
    )
    stub_environment_llm_adapter(monkeypatch)


def _strict_worker(
    monkeypatch: pytest.MonkeyPatch,
    *,
    decision_finalization_persistence: DecisionFinalizationPersistence[IncidentDecisionPayload] | None = None,
) -> HostTaskExecutionPort:
    # The worker signature takes no context manager, which a STRICT loop requires; supply it at the
    # materialization seam so the composition under test is otherwise the real one.
    materialize = worker_composition.materialize_host_orchestration_backend

    def _materialize(registry: AgentRegistry, spec: HostOrchestrationLoopInitSpec):
        context_manager = ContextManager(context_engine=MagicMock(), llm_adapter=MagicMock())
        return materialize(registry, replace(spec, context_manager=context_manager))

    monkeypatch.setattr(worker_composition, "materialize_host_orchestration_backend", _materialize)
    kwargs = {}
    if decision_finalization_persistence is not None:
        kwargs["decision_finalization_persistence"] = decision_finalization_persistence
    backing = ExecutionContinuationDurableBacking()
    backing_execution_continuation_state_store(backing)
    return build_worker_host_task_execution_from_registry(
        AgentRegistry(),
        production_mode=True,
        execution_continuation_state_store=execution_continuation_state_store_from_durable_export(
            export_durable_continuation_state(backing),
        ),
        disable_human_decision_persistence=True,
        disable_task_memory_persistence=True,
        disable_runtime_event_persistence=True,
        admit_root_governance_identity=admit_certified_internal_harness_root_governance_identity,
        root_authority_admission=build_reference_allowing_root_execution_authority_admission(),
        **kwargs,
    )


def _accepted(identity: DecisionIdentity) -> AuthoritativeAcceptedDecision[IncidentDecisionPayload]:
    return AuthoritativeAcceptedDecision(
        identity=identity,
        artifact=DecisionArtifact(
            kind=validate_decision_artifact_kind("incident_resolution"),
            content=IncidentDecisionPayload(recommendation="escalate"),
        ),
        lineage=DecisionVersionLineage(current=decision_lineage_ref(identity.version)),
    )


def _identity() -> DecisionIdentity:
    return DecisionIdentity(
        decision_id=mint_decision_id(),
        version=initial_decision_version(),
        scope=DecisionScope(namespace="incident", subject="incident-123"),
        tenant_id="t1",
        execution=DecisionExecutionLineage(
            task_id=mint_task_id(),
            run_id=mint_run_id(),
            attempt_id=mint_attempt_id(),
            execution_id=mint_execution_id(),
        ),
    )


@pytest.mark.asyncio
async def test_strict_harness_binds_sqlite_store_next_to_checkpoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NT-WF-G2-01."""
    _prepare_strict_harness_env(monkeypatch)
    (tmp_path / "checkpoints").mkdir()
    monkeypatch.setattr(
        fc1,
        "build_harness_host_runtime",
        partial(fc1.build_harness_host_runtime, checkpoints_db_path=tmp_path / "checkpoints" / "tasks.db"),
    )
    runtime = fc1._strict_harness(tmp_path, disable_human_decision_persistence=True)  # noqa: SLF001
    try:
        assert (tmp_path / "checkpoints" / _DB_NAME).is_file()
        seen = await _run_root_execution(runtime.execution, monkeypatch, tenant_id=runtime.tenant_id)
        assert isinstance(seen, SQLiteDecisionFinalizationPersistence)
        assert seen._db_path == tmp_path / "checkpoints" / _DB_NAME  # noqa: SLF001
    finally:
        runtime.close()


def test_strict_harness_refuses_injected_in_memory_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NT-WF-G2-02."""
    from intergrax.runtime.execution.decision_finalization_composition import (
        DecisionFinalizationPersistenceNotConfiguredError,
    )

    _prepare_strict_harness_env(monkeypatch)
    monkeypatch.setattr(
        fc1,
        "build_harness_host_runtime",
        partial(
            fc1.build_harness_host_runtime,
            checkpoints_db_path=tmp_path / "tasks.db",
            decision_finalization_persistence=InMemoryDecisionFinalizationPersistence(),
        ),
    )
    with pytest.raises(DecisionFinalizationPersistenceNotConfiguredError):
        fc1._strict_harness(tmp_path, disable_human_decision_persistence=True)  # noqa: SLF001
    assert not (tmp_path / _DB_NAME).exists()


@pytest.mark.asyncio
async def test_strict_worker_binds_default_durable_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NT-WF-G2-03 (default store)."""
    monkeypatch.setenv(ENV_TASK_CHECKPOINTS_DB, str(tmp_path / "tasks.db"))
    seen = await _run_root_execution(_strict_worker(monkeypatch), monkeypatch, tenant_id="t1")
    assert isinstance(seen, SQLiteDecisionFinalizationPersistence)
    assert seen._db_path == tmp_path / _DB_NAME  # noqa: SLF001


@pytest.mark.asyncio
async def test_strict_worker_outcome_survives_a_second_store_instance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NT-WF-G2-03 (injected store)."""
    monkeypatch.setenv(ENV_TASK_CHECKPOINTS_DB, str(tmp_path / "tasks.db"))
    codecs = conformance_artifact_payload_codec_registry()
    db_path = tmp_path / "injected.db"
    injected = SQLiteDecisionFinalizationPersistence(db_path=db_path, payload_codecs=codecs)
    identity = _identity()
    accepted = _accepted(identity)
    seen = await _run_root_execution(
        _strict_worker(monkeypatch, decision_finalization_persistence=injected),
        monkeypatch,
        tenant_id="t1",
        commit=accepted,
    )
    assert seen is injected

    reopened = SQLiteDecisionFinalizationPersistence(db_path=db_path, payload_codecs=codecs)
    key = decision_finalization_key(identity)
    conflict = reopened.commit_authoritative_outcome(
        key=key,
        requested_outcome=AuthoritativeResolutionRecord(
            identity=identity,
            resolution=DecisionResolution.REJECTED,
        ),
    )
    assert conflict.disposition is DecisionDurableFinalizationDisposition.CONFLICT
    guard = reopened.load_guard_state(key=key)
    assert guard is not None
    assert guard.authoritative_outcome == accepted


@pytest.mark.asyncio
async def test_non_strict_composition_binds_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Control: the lab posture stays unbound and creates no store."""
    monkeypatch.setenv(ENV_TASK_CHECKPOINTS_DB, str(tmp_path / "tasks.db"))
    execution = build_worker_host_task_execution_from_registry(
        AgentRegistry(),
        production_mode=False,
        admit_root_governance_identity=admit_certified_internal_harness_root_governance_identity,
        root_authority_admission=build_reference_allowing_root_execution_authority_admission(),
    )
    seen = await _run_root_execution(execution, monkeypatch, tenant_id="t1")
    assert seen is None
    assert not (tmp_path / _DB_NAME).exists()
