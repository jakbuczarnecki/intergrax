# © Artur Czarnecki. All rights reserved.

"""The recorded sandbox run of one start of a deployed diagnosis, through the existing record of runs.

Without this record a completed run cannot be admitted to the portfolio. The record states the run of
the platform scenario runtime; findings are not drafted from its output.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from agents.scenario_factory.canonical import canonical_digest
from agents.scenario_factory.contracts import ArtifactVersionRef, ScenarioTestPlan
from agents.scenario_factory.deployment import ComposedScenario, DeploymentRefused, StartJob
from agents.scenario_factory.deployment.service import read_deployment
from agents.scenario_factory.execution.errors import RunRecordRefused
from agents.scenario_factory.execution.models import CaseInputRef, CaseObservation, SandboxRunResult
from agents.scenario_factory.execution.recorded import RunStart, SandboxRunRecorder
from agents.scenario_factory.persistence import SfxArtifactStore, SfxScope

_CASE_ID = "scheduled-start"
#: The profile of the runtime that ran; it is the platform scenario runtime, not a sandbox profile.
_PROFILE = {"runtime": "platform-scenario-runtime"}


@dataclass(frozen=True, slots=True)
class OpenRun:
    scope: SfxScope
    work_item_id: str
    run_id: str
    plan: ScenarioTestPlan
    plan_ref: ArtifactVersionRef
    environment_class: str
    start: RunStart


@dataclass(frozen=True, slots=True)
class ScheduledRunRecording:
    records: SfxArtifactStore
    recorder: SandboxRunRecorder
    #: What the record states ran, where it is not the platform scenario runtime of this process.
    profile_digest: str = canonical_digest(_PROFILE)
    result_label: Literal["SCAFFOLD_NOT_A_POC"] | None = None

    def open(self, job: StartJob, *, tenant_id: str, plan_ref: ArtifactVersionRef) -> OpenRun:
        """Refuses, before anything runs, a run that could not be recorded."""
        scope = SfxScope(tenant_id, job.workspace_id)
        deployment = read_deployment(self.records, scope, job.scenario_id, job.deployment_id)
        plan = self.records.get(scope, plan_ref.artifact_id, plan_ref.version, ScenarioTestPlan)
        if plan is None or plan.canonical_digest != plan_ref.canonical_digest:
            raise DeploymentRefused("sfx.diagnosis.plan_unknown", "the test plan of the run is not stored")
        run_id = "start:" + canonical_digest([job.deployment_id, job.start]).removeprefix("sha256:")[:40]
        try:
            start = self.recorder.start(
                scope, scenario_id=job.scenario_id, run_id=run_id, work_item_id=deployment.work_item_id
            )
        except RunRecordRefused as refused:
            raise DeploymentRefused(refused.code, str(refused)) from refused
        return OpenRun(scope, deployment.work_item_id, run_id, plan, plan_ref, deployment.environment_class, start)

    def record(
        self,
        opened: OpenRun,
        job: StartJob,
        composed: ComposedScenario,
        *,
        completed: bool,
        inputs: tuple[CaseInputRef, ...],
    ) -> tuple[str, str]:
        """Returns the run id and the digest of the recorded run."""
        run = SandboxRunResult.sealed(
            run_id=opened.run_id,
            tenant_id=opened.scope.tenant_id,
            workspace_id=opened.scope.workspace_id,
            scenario_id=job.scenario_id,
            blueprint_digest=opened.plan.blueprint_ref.canonical_digest,
            test_plan_ref=opened.plan_ref,
            test_plan_digest=opened.plan.canonical_digest,
            package_tree_digest=composed.package.package_checksum,
            sandbox_profile_digest=self.profile_digest,
            environment_class=opened.environment_class,
            result_label=self.result_label,
            code_verdict="PASSED" if completed else "FAILED",
            blocked_reason=None,
            observations=(
                CaseObservation(
                    case_id=_CASE_ID,
                    status="COMPLETED" if completed else "FAILED",
                    output_json=None,
                    evidence_refs=(),
                    inputs=inputs,
                ),
            ),
            evidence_refs=(),
        )
        self.recorder.record(opened.scope, opened.start, run, work_item_id=opened.work_item_id)
        return opened.run_id, run.canonical_digest
