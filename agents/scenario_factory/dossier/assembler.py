# © Artur Czarnecki. All rights reserved.

"""Assemble the admission dossier (CON-17) from recorded artifacts only (SFX-P11-04).

Every part is read from the store with its digest verified and must be the current version.
A part that is absent, superseded or does not pass is listed as missing and no dossier is
written; nothing is filled in. A reference that does not match the stored content is refused.
The dossier is not an admission (``is_admission`` is false and it says so in its limitations).
"""

from __future__ import annotations

from datetime import datetime
from typing import Final

from intergrax.collaborative_work.content_storage import ArtifactContentStorageError

from ..catalog.loading import load_ref
from ..contracts import (
    ArtifactVersionRef,
    BusinessProblemStatement,
    BusinessScenarioSpecification,
    CapabilityResolutionReport,
    DiscoveryRecord,
    EngineeringHandoffRequest,
    EngineeringJobOutput,
    EngineeringJobRecord,
    IntegrationSetupPlan,
    PrincipalRef,
    ProdQualificationNeed,
    ScenarioAdmissionDossier,
    ScenarioBlueprint,
    ScenarioQualificationRecord,
    ScenarioRunReport,
    ScenarioTestPlan,
    ScenarioValueReport,
    SecurityGateResult,
    SfxArtifactRecord,
)
from ..evaluation.contracts import ScenarioEvaluationReport, ScenarioEvaluationVerdict
from ..evaluation.service import (
    REPORT_KIND,
    VERDICT_KIND,
    ScenarioEvaluationService,
    evaluation_artifact_id,
)
from ..persistence import (
    LifecycleStore,
    MissionStore,
    SfxArtifactStore,
    SfxIntegrityError,
    SfxNotFound,
    SfxScope,
    sfx_artifact_id,
)
from ..persistence.scope import ADMISSION_DOSSIER_KIND
from ..proof_level import require_proven
from ..safety.recorded import SafetyReportRecord, safety_report_artifact_id
from ..safety.results import GateStatus, SafetyGate
from .errors import DossierError
from .models import DossierAssembly, DossierRequest, MissingPart

DOSSIER_KIND: Final = ADMISSION_DOSSIER_KIND
NOT_ADMISSION_STATEMENT: Final = (
    "This dossier is not an admission. It grants no production authority and certifies nothing beyond the LAB sandbox."
)
_CERTIFIED_STATES: Final = ("SANDBOX_CERTIFIED", "ADMISSION_DOSSIER_READY")


def require_current(records: SfxArtifactStore, scope: SfxScope, ref: ArtifactVersionRef) -> bool:
    return records.current_version_number(scope, ref.artifact_id) == ref.version


class _Collector:
    """Verified reads of one assembly; remembers what was used and what is missing."""

    def __init__(self, records: SfxArtifactStore, scope: SfxScope, scenario_id: str) -> None:
        self.records = records
        self.scope = scope
        self.scenario_id = scenario_id
        self.missing: list[MissingPart] = []
        self.artifacts: dict[tuple[str, str], ArtifactVersionRef] = {}

    def lack(self, part: str, reason: str) -> None:
        self.missing.append(MissingPart(part=part, reason=reason))

    def use(self, ref: ArtifactVersionRef) -> None:
        self.artifacts[(ref.schema_id, ref.artifact_id)] = ref

    def load[R: SfxArtifactRecord](
        self, part: str, ref: ArtifactVersionRef | None, record_type: type[R], *, named_by: str | None = None
    ) -> R | None:
        """``named_by`` is the part that holds the reference; without that part this one is not checked."""
        if ref is None:
            unread = f"not checked, because the part that names it is missing: {named_by}"
            self.lack(part, "no recorded reference" if named_by is None else unread)
            return None
        try:
            record = load_ref(self.records, self.scope, self.scenario_id, ref, record_type)
        except SfxNotFound:
            self.lack(part, "not recorded in this scope")
            return None
        except (SfxIntegrityError, ArtifactContentStorageError) as error:
            raise DossierError(f"{part} does not match its digest", code="sfx.dossier.integrity") from error
        if not require_current(self.records, self.scope, ref):
            self.lack(part, "superseded by a newer version")
            return None
        self.use(ref)
        return record


class DossierAssembler:
    def __init__(self, records: SfxArtifactStore) -> None:
        self._records = records
        self._evaluations = ScenarioEvaluationService(records)
        self._missions = MissionStore(records)
        self._lifecycle = LifecycleStore(records)

    def assemble(self, request: DossierRequest, *, actor: PrincipalRef, at: datetime) -> DossierAssembly:
        """A new dossier version, the unchanged current one, or the list of missing parts."""
        request.verify_digest()
        scope = SfxScope(request.tenant_id, request.workspace_id)
        found = _Collector(self._records, scope, request.scenario_id)

        job = found.load("engineering_job", request.engineering_job_ref, EngineeringJobRecord)
        output = None if job is None or job.job_state != "SUCCEEDED" else job.output
        if output is None:
            found.lack("package", "no succeeded engineering job recorded a package")
        handoff = found.load(
            "handoff_request",
            None if job is None else job.handoff_request_ref,
            EngineeringHandoffRequest,
            named_by="engineering_job",
        )
        blueprint = found.load(
            "blueprint",
            None if handoff is None else handoff.blueprint_ref,
            ScenarioBlueprint,
            named_by="handoff_request",
        )
        specification = found.load(
            "specification",
            None if blueprint is None else blueprint.specification_ref,
            BusinessScenarioSpecification,
            named_by="blueprint",
        )
        discovery = found.load(
            "discovery_record",
            None if specification is None else specification.discovery_record_ref,
            DiscoveryRecord,
            named_by="specification",
        )
        found.load(
            "problem_statement",
            None if discovery is None else discovery.problem_statement_ref,
            BusinessProblemStatement,
            named_by="discovery_record",
        )
        found.load(
            "resolution_report",
            None if blueprint is None else blueprint.resolution_report_ref,
            CapabilityResolutionReport,
            named_by="blueprint",
        )
        plan = found.load("integration_plan", request.integration_plan_ref, IntegrationSetupPlan)
        if plan is not None and (blueprint is None or plan.blueprint_ref != blueprint.artifact_ref()):
            found.lack("integration_plan", "not the plan of the built blueprint")

        self._evaluation(found, request, None if job is None else job.work_item_id, output, blueprint)
        qualifications = self._qualifications(found, request, output, blueprint)
        gates = self._gates(found, output)
        if output is not None and output.evidence_bundle_digest is None:
            found.lack("engineering_evidence_bundle", "the job recorded no evidence bundle")
        head = self._lifecycle.current(scope, request.scenario_id)
        if head is None or head.to not in _CERTIFIED_STATES:
            found.lack("sandbox_certification", "the scenario is not SANDBOX_CERTIFIED")
        limits = self._soft_inputs(found, request, output)

        if found.missing or job is None or output is None or plan is None:
            return DossierAssembly(dossier=None, missing=tuple(found.missing))
        limitations = {NOT_ADMISSION_STATEMENT, *limits}
        for record in qualifications:
            limitations.update(record.limitations)
        content = {
            "package": output.package,
            "canonical_artifacts": tuple(found.artifacts.values()),
            "engineering_evidence_bundle_digest": output.evidence_bundle_digest,
            "qualification_record_refs": tuple(record.artifact_ref() for record in qualifications),
            "security_gate_results": gates,
            "required_integrations_for_prod_q": tuple(
                ProdQualificationNeed(integration_id=item.integration_id, kind=item.kind, prod_q_status="NOT_QUALIFIED")
                for item in plan.integrations
                if item.prod_q_required
            ),
            "known_limitations": tuple(limitations),
            "admission_owner_ref": None,
            "is_admission": False,
        }
        return DossierAssembly(dossier=self._persist(scope, job, content, actor, at), missing=())

    def _evaluation(
        self,
        found: _Collector,
        request: DossierRequest,
        work_item_id: str | None,
        output: EngineeringJobOutput | None,
        blueprint: ScenarioBlueprint | None,
    ) -> None:
        mission_id, candidate_id, run_id = request.mission_id, request.candidate_id, request.run_id
        verdict: ScenarioEvaluationVerdict | None = None
        report: ScenarioEvaluationReport | None = None
        if mission_id is not None and candidate_id is not None and run_id is not None:
            ids = (request.scenario_id, mission_id, candidate_id, run_id)
            report_id = evaluation_artifact_id(ids[0], REPORT_KIND, *ids[1:])
            try:
                verdict = self._evaluations.verdict(found.scope, *ids)
                report = self._records.current(found.scope, report_id, ScenarioEvaluationReport)
            except (SfxIntegrityError, ArtifactContentStorageError) as error:
                raise DossierError("the evaluation does not match its digest", code="sfx.dossier.integrity") from error
        if verdict is None or report is None or output is None or work_item_id is None:
            found.lack("evaluation_verdict", "no recorded verdict of the exported candidate")
            found.lack("test_plan", "no evaluation names a test plan")
            return
        if (
            verdict.overall != "PASS"
            or report.business_verdict != "PASS"
            or report.verdict_digest != verdict.canonical_digest
            or report.package != output.package
            or report.package_tree_digest != output.generated_tree_digest
        ):
            found.lack("evaluation_verdict", "no PASS verdict of this package on the business oracles")
        test_plan = found.load("test_plan", report.test_plan_ref, ScenarioTestPlan)
        if test_plan is not None and (blueprint is None or test_plan.blueprint_ref != blueprint.artifact_ref()):
            found.lack("test_plan", "not the test plan of the built blueprint")
        found.use(report.artifact_ref())
        found.use(
            ArtifactVersionRef(
                schema_id=verdict.SCHEMA_ID,
                artifact_id=evaluation_artifact_id(
                    request.scenario_id, VERDICT_KIND, mission_id or "", candidate_id or "", run_id or ""
                ),
                version=1,
                canonical_digest=verdict.canonical_digest,
            )
        )
        self._champion(found, work_item_id, request.scenario_id, mission_id or "", candidate_id or "")

    def _champion(
        self, found: _Collector, work_item_id: str, scenario_id: str, mission_id: str, candidate_id: str
    ) -> None:
        mission = self._missions.mission(found.scope, scenario_id, mission_id)
        if mission is None:
            found.lack("champion", "the mission is not recorded")
            return
        champion = mission.champion_candidate_id
        compared = (
            len(self._missions.candidate_ids(found.scope, scenario_id, mission_id, work_item_id=work_item_id)) > 1
        )
        if (champion is not None and champion != candidate_id) or (champion is None and compared):
            found.lack("champion", "the exported candidate is not the recorded champion")

    def _qualifications(
        self,
        found: _Collector,
        request: DossierRequest,
        output: EngineeringJobOutput | None,
        blueprint: ScenarioBlueprint | None,
    ) -> tuple[ScenarioQualificationRecord, ...]:
        usable: list[ScenarioQualificationRecord] = []
        for ref in request.qualification_record_refs:
            record = found.load("qualification_record", ref, ScenarioQualificationRecord)
            if record is None:
                continue
            if (
                output is None
                or blueprint is None
                or record.package != output.package
                or record.blueprint_digest != blueprint.canonical_digest
                or record.engineering_job_ref != request.engineering_job_ref
                or record.verdict != "PASS"
                or any(check.status in ("FAIL", "BLOCKED") for check in record.checks)
            ):
                found.lack("qualification_record", "does not pass for this package")
                continue
            usable.append(record)
        if not any(record.qualification_level == "SANDBOX_CERTIFIED" for record in usable):
            found.lack("qualification_record", "no passing SANDBOX_CERTIFIED record")
        return tuple(usable)

    def _gates(self, found: _Collector, output: EngineeringJobOutput | None) -> tuple[SecurityGateResult, ...]:
        if output is None:
            found.lack("security_gate_results", "no package tree to look up")
            return ()
        tree = output.generated_tree_digest
        artifact_id = safety_report_artifact_id(found.scenario_id, tree)
        try:
            record = self._records.current(found.scope, artifact_id, SafetyReportRecord)
        except (SfxIntegrityError, ArtifactContentStorageError) as error:
            raise DossierError("gate results do not match their digest", code="sfx.dossier.integrity") from error
        if record is None or record.package_tree_digest != tree:
            found.lack("security_gate_results", "no recorded gate results of this package tree")
            return ()
        if not record.report.accepted:
            found.lack("security_gate_results", "the latest gate report rejects the package")
            return ()
        found.use(record.artifact_ref())
        evidence = f"{record.artifact_id}:v{record.version}"
        return tuple(
            SecurityGateResult(
                gate_id=gate.value,
                status="PASS" if record.report.result_of(gate).status is GateStatus.PASSED else "FAIL",
                evidence_ref=evidence,
            )
            for gate in SafetyGate
        )

    def _soft_inputs(
        self, found: _Collector, request: DossierRequest, output: EngineeringJobOutput | None
    ) -> tuple[str, ...]:
        """Verify the supplied reports; return the limitation text of what is absent or did not pass."""
        limits: list[str] = []
        if not request.report_refs:
            limits.append("Scenario reports are not included: no recorded artifact was supplied.")
        for ref in request.report_refs:
            if ref.schema_id == ScenarioRunReport.SCHEMA_ID:
                self._run_report(found, ref, output, limits)
            elif ref.schema_id == ScenarioValueReport.SCHEMA_ID:
                value = found.load("scenario_report", ref, ScenarioValueReport)
                for run_ref in () if value is None else value.run_report_refs:
                    self._run_report(found, run_ref, output, limits)
                if value is not None and value.basis == "ESTIMATE":
                    limits.append("The value report is an estimate, not a measured result.")
            else:
                found.lack("scenario_report", f"{ref.schema_id} is not a scenario report")
        # No record kind of this product carries adversarial results, so no reference can stand for them.
        limits.append("Adversarial test results are not included: no recorded artifact carries them.")
        for ref in request.adversarial_result_refs:
            found.lack("adversarial_result", f"{ref.schema_id} does not carry adversarial test results")
        return tuple(limits)

    @staticmethod
    def _run_report(
        found: _Collector, ref: ArtifactVersionRef, output: EngineeringJobOutput | None, limits: list[str]
    ) -> None:
        report = found.load("scenario_report", ref, ScenarioRunReport)
        if report is None:
            return
        if output is None or report.package != output.package:
            found.lack("scenario_report", "the run report is of another package")
            return
        unpassed = sum(item.status != "PASS" for item in report.test_results)
        if report.outcome != "SUCCEEDED" or unpassed:
            limits.append(
                f"Run {report.run_id} did not pass completely: outcome {report.outcome}, "
                f"{unpassed} of {len(report.test_results)} tests not passed."
            )

    def _persist(
        self,
        scope: SfxScope,
        job: EngineeringJobRecord,
        content: dict[str, object],
        actor: PrincipalRef,
        at: datetime,
    ) -> ScenarioAdmissionDossier:
        artifact_id = sfx_artifact_id(job.scenario_id, DOSSIER_KIND)
        head = self._records.current(scope, artifact_id, ScenarioAdmissionDossier)
        envelope = {
            "tenant_id": scope.tenant_id,
            "workspace_id": scope.workspace_id,
            "work_item_id": job.work_item_id,
            "scenario_id": job.scenario_id,
            "artifact_id": artifact_id,
        }
        if head is not None:
            same = ScenarioAdmissionDossier.sealed(
                **envelope, **content, version=head.version, created_at=head.created_at, created_by=head.created_by
            )
            if same.canonical_digest == head.canonical_digest:
                return head
        dossier = ScenarioAdmissionDossier.sealed(
            **envelope,
            **content,
            version=1 if head is None else head.version + 1,
            created_at=at,
            created_by=actor,
        )
        require_proven(dossier.SCHEMA_ID, dossier.model_dump(mode="json", by_alias=True))
        self._records.append_envelope(scope, dossier)
        return dossier
