# © Artur Czarnecki. All rights reserved.

"""The LAB composition of ``ScenarioHosting``: delivered scaffold packages under TEST decisions.

The host imports no generated code. The loader is the sandbox child process of the scaffold runs: a
package the engineering job record does not state as ``DETERMINISTIC_SCAFFOLD`` is refused, because it
may run only in an attested sandbox, which a deployed start does not have here. The work of a run is a
positive case of the scenario's stored test plan. Decisions are read from the operator's file.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

from agents.scenario_factory.blueprint import SandboxBudgets
from agents.scenario_factory.canonical import canonical_digest
from agents.scenario_factory.contracts import EngineeringJobRecord, ScenarioTestPlan, TestCase
from agents.scenario_factory.deployment import ComposedScenario, DeploymentRefused, RunResult, StartJob
from agents.scenario_factory.execution import DeliveredPackage, ExecutionRefused
from agents.scenario_factory.intake import IntakeRefused
from agents.scenario_factory.intake.masking import masked_logger
from agents.scenario_factory.jobs.workspace import job_directory
from agents.scenario_factory.persistence import SfxArtifactStore, SfxScope, sfx_artifact_id
from agents.scenario_factory.persistence.scope import DIAGNOSIS_SCHEDULE_KIND, ENGINEERING_JOB_KIND
from agents.scenario_factory.scheduling import DiagnosisSchedule
from agents.scenario_factory.services.case_inputs import ReleasedFixtures
from agents.scenario_factory.testplan import CaseInputRef, case_message
from agents.scenario_factory.testplan.planner import TEST_PLAN_KIND
from intergrax.collaborative_work.content_storage import ArtifactContentStore
from intergrax.contracts.execution_identity import mint_task_id
from intergrax.integrations.contracts.document_store import DocumentStore
from intergrax.runtime.events.stores.sqlite_runtime_event_store import SQLiteRuntimeEventStore
from intergrax.runtime.task.task import TaskState

from scenario_studio_application.host.deployment_runtime import ScenarioWork
from scenario_studio_application.host.sandbox import SandboxChildError, SandboxEvidence, ScaffoldSandboxRuntime
from scenario_studio_application.host.scheduled_run import ScheduledRunRecording
from scenario_studio_application.operation.lab_decisions import TEST_NOTE, FileTestDecisions
from scenario_studio_application.operation.worker import ScenarioHosting

_LOGGER = masked_logger(__name__)
_USER_ID = "scenario-studio-worker"


@dataclass(frozen=True)
class ScaffoldPackages:
    """``PackageRoots`` over the engineering job records and the job directories of the workspace root."""

    records: SfxArtifactStore
    workspace_root: Path
    budgets: SandboxBudgets
    #: What the job record states about each application root that was handed out.
    delivered: dict[Path, DeliveredPackage] = field(default_factory=dict)

    def root(self, scope: SfxScope, package: object) -> Path | None:
        other_mode: str | None = None
        for artifact_id in self.records.workspace_artifact_ids(scope):
            parts = artifact_id.split(":")
            if len(parts) != 4 or parts[2] != ENGINEERING_JOB_KIND:
                continue
            job = self.records.current(scope, artifact_id, EngineeringJobRecord)
            if job is None or job.job_state != "SUCCEEDED" or job.output is None or job.output.package != package:
                continue
            if job.mode != "DETERMINISTIC_SCAFFOLD":
                other_mode = job.mode
                continue
            tree = job_directory(self.workspace_root, scope, parts[3]).resolve()
            applications = tree / "applications"
            application = (applications / job.output.package.package_id).resolve()
            if application.parent != applications or not application.is_dir():
                continue
            self.delivered[application] = DeliveredPackage(
                package_id=job.output.package.package_id,
                package_root=tree,
                mode=job.mode,
                generated_tree_digest=job.output.generated_tree_digest,
                budgets=self.budgets,
            )
            return application
        if other_mode is not None:
            _LOGGER.warning("scenario studio LAB start refused: sfx.deployment.package_not_scaffold")
            raise DeploymentRefused(
                "sfx.deployment.package_not_scaffold",
                f"the package was built by {other_mode}; only a deterministic scaffold starts here, because "
                "other code runs only in an attested sandbox and none is composed for deployed starts",
            )
        return None


@dataclass(frozen=True)
class ScaffoldScenarioRuntime:
    """``deployment.ScenarioRuntime``: nothing of the package is loaded until a case starts in a child."""

    tenant_id: str
    sandbox: ScaffoldSandboxRuntime

    def close(self) -> None:
        """The child of a case ends with the case; nothing stays open."""


@dataclass(frozen=True)
class ScaffoldRuntimeBuilder:
    packages: ScaffoldPackages
    evidence: SandboxEvidence

    def build(
        self, root: Path, *, tenant_id: str, storage: Path, document_store: DocumentStore
    ) -> ScaffoldScenarioRuntime:
        delivered = self.packages.delivered.get(root)
        if delivered is None:
            raise DeploymentRefused("sfx.deployment.package_missing", "no job record states this package tree")
        return ScaffoldScenarioRuntime(tenant_id, ScaffoldSandboxRuntime(tenant_id, delivered, self.evidence))


@dataclass(frozen=True)
class StoredPlanWork:
    """The first positive case, by identifier, of the stored test plan of the scheduled blueprint."""

    tenant_id: str
    records: SfxArtifactStore
    content: ArtifactContentStore

    def __call__(self, composed: ComposedScenario, job: StartJob) -> ScenarioWork:
        scope = SfxScope(self.tenant_id, job.workspace_id)
        schedule = self.records.current(
            scope,
            sfx_artifact_id(job.scenario_id, DIAGNOSIS_SCHEDULE_KIND, job.deployment_id),
            DiagnosisSchedule,
        )
        plan = self.records.current(scope, sfx_artifact_id(job.scenario_id, TEST_PLAN_KIND), ScenarioTestPlan)
        if schedule is None or plan is None or plan.blueprint_ref != schedule.blueprint_ref:
            raise DeploymentRefused(
                "sfx.diagnosis.plan_unknown",
                f"{job.deployment_id} has no stored test plan of its scheduled blueprint; plan the tests again",
            )
        cases = [case for case in plan.test_cases if case.kind == "POSITIVE"]
        if not cases:
            raise DeploymentRefused("sfx.diagnosis.no_case", "the test plan has no positive case to run")
        message, inputs = self._message(scope, job.scenario_id, cases[0])
        return ScenarioWork(
            message=message,
            capability=composed.package.package_id,
            test_plan_ref=plan.artifact_ref(),
            inputs=inputs,
        )

    def _message(self, scope: SfxScope, scenario_id: str, case: TestCase) -> tuple[str, tuple[CaseInputRef, ...]]:
        if case.fixture_ref is None:
            return case.description, ()
        try:
            case_input = ReleasedFixtures(self.records, self.content).resolve(
                tenant_id=scope.tenant_id,
                workspace_id=scope.workspace_id,
                scenario_id=scenario_id,
                fixture_refs=(case.fixture_ref,),
            )[case.fixture_ref]
        except IntakeRefused as refused:
            raise DeploymentRefused("sfx.diagnosis.case_input", f"case {case.test_id}: {refused}") from refused
        return case_message(case.description, case_input), (case_input.ref,)


@dataclass(frozen=True)
class ScaffoldScenarioRunner:
    """``deployment.ScenarioRunner``: one child process per start, recorded as a scaffold run."""

    work: Callable[[ComposedScenario, StartJob], ScenarioWork]
    recording: ScheduledRunRecording

    def run(self, composed: ComposedScenario, job: StartJob, *, tenant_id: str) -> RunResult:
        runtime = composed.runtime
        if not isinstance(runtime, ScaffoldScenarioRuntime):
            raise TypeError("the composed runtime is not a scaffold scenario runtime")
        work = self.work(composed, job)
        if work.test_plan_ref is None:
            raise DeploymentRefused("sfx.diagnosis.plan_unknown", "a scheduled run names its test plan")
        _LOGGER.info("scenario studio LAB start %s: %s", job.start, TEST_NOTE)
        opened = self.recording.open(job, tenant_id=tenant_id, plan_ref=work.test_plan_ref)
        completed = asyncio.run(_case(runtime.sandbox, work.message))
        run_id, digest = self.recording.record(opened, job, composed, completed=completed, inputs=work.inputs)
        _LOGGER.info("scenario studio LAB run recorded: %s completed=%s (TEST decision)", run_id, completed)
        return RunResult(completed=completed, run_id=run_id, run_digest=digest)


async def _case(sandbox: ScaffoldSandboxRuntime, message: str) -> bool:
    """A failure of the child is a failed run; a refusal of the package is a refused start."""
    try:
        async with asyncio.timeout(sandbox.delivered.budgets.max_wall_time_seconds):
            executed = await sandbox.execute(message=message, user_id=_USER_ID, task_id=mint_task_id())
    except ExecutionRefused as refused:
        raise DeploymentRefused(refused.code, str(refused)) from refused
    except (SandboxChildError, PermissionError, OSError) as failure:
        _LOGGER.warning("scenario studio LAB case failed: %s", type(failure).__name__)
        return False
    return executed.task_result.state is TaskState.COMPLETED


def lab_scenario_hosting(
    *,
    tenant_id: str,
    decisions_path: Path,
    records: SfxArtifactStore,
    content: ArtifactContentStore,
    workspace_root: Path,
    budgets: SandboxBudgets,
    data_dir: Path,
) -> ScenarioHosting:
    evidence = SandboxEvidence(
        events=SQLiteRuntimeEventStore(db_path=data_dir / "runtime_events.sqlite"),
        replay_db=data_dir / "replay.sqlite",
    )
    packages = ScaffoldPackages(records, workspace_root.resolve(), budgets)
    profile = canonical_digest(
        {"runtime": "scaffold-sandbox-child", "budgets": budgets.model_dump(mode="json"), "admission": "TEST"}
    )

    def runner(
        work: Callable[[ComposedScenario, StartJob], ScenarioWork], recording: ScheduledRunRecording
    ) -> ScaffoldScenarioRunner:
        labelled = replace(recording, profile_digest=profile, result_label="SCAFFOLD_NOT_A_POC")
        return ScaffoldScenarioRunner(work, labelled)

    return ScenarioHosting(
        decisions=FileTestDecisions(decisions_path),
        packages=packages,
        builder=ScaffoldRuntimeBuilder(packages, evidence),
        work=StoredPlanWork(tenant_id, records, content),
        runner=runner,
        note=TEST_NOTE,
    )
