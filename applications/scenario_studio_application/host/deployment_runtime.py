# © Artur Czarnecki. All rights reserved.

"""Runtime builder and runner of a deployed scenario over the platform scenario runtime.

The factory hands in a tree it has already verified against the admitted digest; the loader of the
host reads manifest, registry and environment from that tree. The host runs them only with the
``ScenarioHosting`` a deployment hands in; the delivered host has none (OD-P-05).
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from agents.scenario_factory.contracts import ArtifactVersionRef
from agents.scenario_factory.deployment import ComposedScenario, RunResult, StartJob
from agents.scenario_factory.execution.models import CaseInputRef
from intergrax.applications._shared.scenario_runtime_baseline import (
    ScenarioExecutionRequest,
    ScenarioRuntimeComposition,
    execute_scenario_task,
)
from intergrax.applications._shared.scenario_runtime_profiles import build_scenario_production_runtime
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.manifest import ApplicationManifest
from intergrax.integrations.contracts.document_store import DocumentStore
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import TaskState

from scenario_studio_application.host.scheduled_run import ScheduledRunRecording


@dataclass(frozen=True, slots=True)
class LoadedScenario:
    manifest: ApplicationManifest
    registry: AgentRegistry
    environment: ApplicationEnvironmentProfile


class ScenarioLoader(Protocol):
    """Builds manifest, registry and environment from the files under ``root`` and from nothing else."""

    def load(self, root: Path) -> LoadedScenario: ...


@dataclass(frozen=True, slots=True)
class PlatformScenarioRuntimeBuilder:
    loader: ScenarioLoader

    def build(
        self, root: Path, *, tenant_id: str, storage: Path, document_store: DocumentStore
    ) -> ScenarioRuntimeComposition:
        loaded = self.loader.load(root)
        return build_scenario_production_runtime(
            environment=loaded.environment,
            manifest=loaded.manifest,
            registry=loaded.registry,
            tenant_id=tenant_id,
            runtime_events_db_path=storage / "runtime_events.db",
            trace_db_path=storage / "trace.db",
            document_store=document_store,
        )


@dataclass(frozen=True, slots=True)
class ScenarioWork:
    message: str
    capability: str
    #: The diagnostic test plan this run answers; without it no run is recorded.
    test_plan_ref: ArtifactVersionRef | None = None
    #: Digests of the released sources the run read; findings are checked against them.
    inputs: tuple[CaseInputRef, ...] = ()


@dataclass(frozen=True, slots=True)
class PlatformScenarioRunner:
    """``deployment.ScenarioRunner``: one platform task per start job, in the tenant of the job."""

    work: Callable[[ComposedScenario, StartJob], ScenarioWork]
    recording: ScheduledRunRecording | None = None

    def run(self, composed: ComposedScenario, job: StartJob, *, tenant_id: str) -> RunResult:
        runtime = composed.runtime
        if not isinstance(runtime, ScenarioRuntimeComposition):
            raise TypeError("the composed runtime is not a platform scenario runtime")
        work = self.work(composed, job)
        request = ScenarioExecutionRequest(tenant_id=tenant_id, message=work.message, capability=work.capability)
        opened = None
        if self.recording is not None and work.test_plan_ref is not None:
            opened = self.recording.open(job, tenant_id=tenant_id, plan_ref=work.test_plan_ref)
        result = asyncio.run(execute_scenario_task(runtime, request))
        completed = result.task_result.state is TaskState.COMPLETED
        if opened is None or self.recording is None:
            return RunResult(completed=completed)
        run_id, digest = self.recording.record(opened, job, composed, completed=completed, inputs=work.inputs)
        return RunResult(completed=completed, run_id=run_id, run_digest=digest)
