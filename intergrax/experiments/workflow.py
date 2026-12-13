# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""
Experiment workflow helpers for scripts and agent-local notebooks (Phase D.4, §35).

Wraps experiment registry + NexusLoop + trace persistence into a single session API.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field

from intergrax.contracts.execution_identity import mint_run_id
from intergrax.contracts.host_orchestration_application_wiring_target import (
    HostOrchestrationApplicationWiringTarget,
)
from intergrax.contracts.persisted_run_trace import persisted_trace_event_to_wire
from intergrax.experiments.composition import resolve_experiment_persistence
from intergrax.experiments.models import (
    ExperimentDecision,
    ExperimentRecord,
    RegisterExperimentRequest,
)
from intergrax.experiments.persistence_contract import ExperimentPersistence
from intergrax.runtime.execution.certified_internal_harness_governance_identity import (
    admit_certified_internal_harness_root_governance_identity,
)
from intergrax.runtime.execution.debug_lab_nexus_loop import build_debug_minimal_nexus_loop
from intergrax.runtime.execution.harness_task_execution_port import (
    build_harness_root_task_execution_port_from_wiring_target,
)
from intergrax.runtime.persistence.sqlite_composition import (
    create_sqlite_trace_store,
)
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext, TaskResult, TaskState
from intergrax.runtime.task.unified_task_runner import UnifiedTaskRunner


def ensure_repo_root_on_path(start: Path | None = None) -> Path:
    """
    Add repository root to ``sys.path`` when running from a notebook.

    Looks for a directory containing both ``intergrax/`` and ``agents/``.
    """
    probe = (start or Path.cwd()).resolve()
    for candidate in (probe, *probe.parents):
        if (candidate / "intergrax").is_dir() and (candidate / "agents").is_dir():
            root = str(candidate)
            if root not in sys.path:
                sys.path.insert(0, root)
            return candidate
    raise RuntimeError(
        f"Could not locate Intergrax repository root from {probe}. "
        "Open the notebook from the repo or set cwd to the repository root."
    )


class _EventLog(Protocol):
    @property
    def events(self) -> Sequence[object]: ...


@runtime_checkable
class _TraceEmitting(Protocol):
    @property
    def trace_emitter(self) -> _EventLog | None: ...


class ExperimentRunOutcome(BaseModel):
    """Bundle returned after a Nexus experiment run."""

    record: ExperimentRecord
    task_result: TaskResult
    trace_event_count: int = 0
    checks: dict[str, bool] = Field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(self.checks.values())


def _require_non_empty_tenant_id(tenant_id: str) -> str:
    resolved = (tenant_id or "").strip()
    if not resolved:
        raise ValueError("ExperimentSession requires a non-empty tenant_id")
    return resolved


def _resolve_register_tenant(session_tenant: str, request_tenant: str) -> str:
    requested = (request_tenant or "").strip()
    if not requested:
        return session_tenant
    if requested != session_tenant:
        raise ValueError(
            f"RegisterExperimentRequest tenant_id {requested!r} is not authorized for session {session_tenant!r}"
        )
    return session_tenant


def _assert_record_tenant_authorized(session_tenant: str, record: ExperimentRecord) -> None:
    record_tenant = (record.tenant_id or "").strip()
    if not record_tenant:
        raise ValueError("ExperimentRecord tenant_id must not be empty")
    if record_tenant != session_tenant:
        raise ValueError(
            f"ExperimentRecord tenant_id {record_tenant!r} is not authorized for session {session_tenant!r}"
        )


def _assert_record_matches_persisted(record: ExperimentRecord, authoritative: ExperimentRecord) -> None:
    if record.capability != authoritative.capability or record.hypothesis != authoritative.hypothesis:
        raise ValueError("Supplied ExperimentRecord does not match persisted experiment identity")
    if record.agent_id is not None and record.agent_id != authoritative.agent_id:
        raise ValueError("Supplied ExperimentRecord does not match persisted experiment identity")
    if record.expected_output and record.expected_output != authoritative.expected_output:
        raise ValueError("Supplied ExperimentRecord does not match persisted experiment identity")


def evaluate_against_criteria(
    record: ExperimentRecord,
    result: TaskResult,
) -> dict[str, bool]:
    """Apply lightweight checks from registry validation fields."""
    checks: dict[str, bool] = {
        "completed": result.state == TaskState.COMPLETED,
        "validation_valid": result.metadata.get("validation_valid") is True,
        "non_empty_answer": bool(result.answer.strip()),
    }
    expected = record.expected_output.strip()
    if expected:
        checks["expected_output_substring"] = expected in result.answer
    return checks


class ExperimentSession:
    """
    Laboratory session: register hypothesis → run via Nexus → link trace → decide.

    Example (notebook or script)::

        from intergrax.dev_support.agent_registry_bootstrap import build_harness_registry

        session = ExperimentSession(trace_db=Path("build/notebook_trace.db"), workspace_id="my-workspace")
        record = session.register(RegisterExperimentRequest(...))
        loop = session.build_nexus_loop(build_harness_registry())
        outcome = await session.run(loop=loop, record=record, message="hello")
        session.decide(record.experiment_id, ExperimentDecision.KEEP)
    """

    def __init__(
        self,
        *,
        experiment_store: ExperimentPersistence | None = None,
        experiments_db: Path | None = None,
        trace_db: Path | None = None,
        tenant_id: str = "t1",
        user_id: str = "u1",
        workspace_id: str | None = None,
        auto_link_runs: bool = True,
    ) -> None:
        self.tenant_id = _require_non_empty_tenant_id(tenant_id)
        self.user_id = user_id
        # Explicit workspace of the session; ``run`` refuses to admit without one.
        self.workspace_id = workspace_id
        self.auto_link_runs = auto_link_runs
        self._experiment_store = resolve_experiment_persistence(
            experiment_store=experiment_store,
            experiments_db=experiments_db,
        )
        self._trace_db = trace_db
        if trace_db is not None:
            trace_db.parent.mkdir(parents=True, exist_ok=True)

    @property
    def experiment_store(self) -> ExperimentPersistence:
        return self._experiment_store

    @property
    def trace_db(self) -> Path | None:
        return self._trace_db

    def _experiment_store_get(self, experiment_id: str) -> ExperimentRecord:
        return self._experiment_store.get(experiment_id, tenant_id=self.tenant_id)

    def _experiment_store_link_run(self, experiment_id: str, run_id: str) -> ExperimentRecord:
        return self._experiment_store.link_run(
            experiment_id,
            run_id,
            tenant_id=self.tenant_id,
        )

    def _experiment_store_set_decision(
        self,
        experiment_id: str,
        decision: ExperimentDecision,
        *,
        notes: str | None,
    ) -> ExperimentRecord:
        return self._experiment_store.set_decision(
            experiment_id,
            decision,
            notes=notes,
            tenant_id=self.tenant_id,
        )

    def register(self, request: RegisterExperimentRequest) -> ExperimentRecord:
        bound_tenant = _resolve_register_tenant(self.tenant_id, request.tenant_id)
        scoped = request.model_copy(update={"tenant_id": bound_tenant})
        return self._experiment_store.register(scoped)

    def build_nexus_loop(self, registry: AgentRegistry) -> HostOrchestrationApplicationWiringTarget:
        trace_store = None
        if self._trace_db is not None:
            trace_store = create_sqlite_trace_store(db_path=self._trace_db)
        return build_debug_minimal_nexus_loop(registry, trace_store=trace_store)

    async def run(
        self,
        *,
        loop: HostOrchestrationApplicationWiringTarget,
        record: ExperimentRecord,
        message: str,
        capability: str | None = None,
    ) -> ExperimentRunOutcome:
        _assert_record_tenant_authorized(self.tenant_id, record)
        try:
            authoritative = self._experiment_store_get(record.experiment_id)
        except ValueError as exc:
            raise ValueError(
                f"Experiment {record.experiment_id!r} is not available for tenant {self.tenant_id!r}"
            ) from exc
        if authoritative.experiment_id != record.experiment_id:
            raise ValueError("Persisted experiment_id does not match requested experiment")
        _assert_record_tenant_authorized(self.tenant_id, authoritative)
        _assert_record_matches_persisted(record, authoritative)

        task = Task(
            tenant_id=self.tenant_id,
            user_id=self.user_id,
            message=message,
            context=TaskContext(
                capability=capability or authoritative.capability,
            ),
        )
        if self.workspace_id is not None:
            task.metadata["workspace_id"] = self.workspace_id
        if authoritative.agent_id:
            task.agent_id = authoritative.agent_id

        result = await UnifiedTaskRunner(
            build_harness_root_task_execution_port_from_wiring_target(
                loop,
                admit_root_governance_identity=admit_certified_internal_harness_root_governance_identity,
            ),
        ).run_task(task, run_id=mint_run_id())
        run_id = result.run_id or result.task_id

        updated = authoritative
        if self.auto_link_runs and run_id:
            updated = self._experiment_store_link_run(authoritative.experiment_id, run_id)

        trace_count = 0
        trace_emitter = loop.trace_emitter if isinstance(loop, _TraceEmitting) else None
        if trace_emitter is not None:
            trace_count = len(trace_emitter.events)

        checks = evaluate_against_criteria(updated, result)
        return ExperimentRunOutcome(
            record=updated,
            task_result=result,
            trace_event_count=trace_count,
            checks=checks,
        )

    def link_run(self, experiment_id: str, run_id: str) -> ExperimentRecord:
        self._experiment_store_get(experiment_id)
        return self._experiment_store_link_run(experiment_id, run_id)

    def decide(
        self,
        experiment_id: str,
        decision: ExperimentDecision,
        *,
        notes: str | None = None,
    ) -> ExperimentRecord:
        return self._experiment_store_set_decision(
            experiment_id,
            decision,
            notes=notes,
        )

    def summarize_trace(self, run_id: str) -> dict:
        """Read persisted trace metadata when ``trace_db`` was configured."""
        if self._trace_db is None or not self._trace_db.exists():
            raise FileNotFoundError(
                "Trace database not configured or missing. Pass trace_db= to ExperimentSession before running."
            )
        store = create_sqlite_trace_store(db_path=self._trace_db)
        persisted = store.read_run(run_id, self.tenant_id)
        stats = persisted.metadata.stats if persisted.metadata else None
        llm_usage = dict(stats.llm_usage or {}) if stats else {}
        return {
            "run_id": run_id,
            "event_count": len(persisted.events),
            "duration_ms": stats.duration_ms if stats else None,
            "cost": llm_usage.get("cost"),
            "total_tokens": llm_usage.get("total_tokens"),
            "lifecycle_steps": [
                persisted_trace_event_to_wire(event).get("step")
                for event in persisted.events
                if persisted_trace_event_to_wire(event).get("step") == "task_lifecycle"
            ],
        }
