# © Artur Czarnecki. All rights reserved.

"""The portable POC package of one reported run, built only from stored records.

The caller names the run and declares where the scenario comes from; it states no digest and no
path. A sealed scenario is refused. The run report must already be stored (``sfx.run_report``) and
is composed again to prove that nothing it rests on has changed. Fixture content comes from the
released intake, which admits synthetic content only.
"""

from __future__ import annotations

import base64
from typing import Annotated, Literal

from ..blueprint import blueprint_contributors
from ..canonical import canonical_digest
from ..contracts import EngineeringHandoffRequest, ScenarioRunReport, SfxContractModel
from ..contracts.base import ArrayOf, Digest, Timestamp, bounded
from ..execution import RecordedSandboxRuns
from ..persistence import sfx_artifact_id
from ..persistence.scope import RUN_REPORT_KIND
from ..reporting import (
    DemonstrationTerms,
    PackageExportRefused,
    PackageRequest,
    PackageSource,
    RecordedRunEvidence,
    RunReportRequest,
    ScenarioRunReporter,
    build_package,
)
from . import commands as c
from .case_inputs import ReleasedFixtures
from .errors import SfxError
from .layer import SfxResult
from .policy import SfxRequestContext
from .ports import SfxPorts, bound
from .support import blueprint_approval, job_workspace, scope_of, stored_record, view_result

PACKAGE_VIEW_SCHEMA = "sfx.poc_package_view.v1"


class PackageFileView(SfxContractModel):
    path: Annotated[str, bounded(500)]
    content_base64: str


class PocPackageView(SfxContractModel):
    """Every file of the package, the manifest included; ``digest`` travels outside the package."""

    label: Literal["NOT PRODUCTION"]
    digest: Digest
    expires_at: Timestamp | None
    files: ArrayOf[PackageFileView]


def export_package(ports: SfxPorts, command: c.ExportPackageCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    records = bound(ports.records, "records")
    job = bound(ports.jobs, "engineering jobs").job(scope, command.scenario_id, command.job_id)
    handoff = stored_record(records, scope, command.scenario_id, job.handoff_request_ref, EngineeringHandoffRequest)
    stored = records.current(
        scope,
        sfx_artifact_id(command.scenario_id, RUN_REPORT_KIND, canonical_digest(command.run_id).removeprefix("sha256:")),
        ScenarioRunReport,
    )
    recorded = RecordedSandboxRuns(records).get(scope, command.scenario_id, command.run_id)
    if stored is None or recorded is None:
        raise SfxError("sfx.reporting.not_reported", "the run has no stored report")
    evidence = RecordedRunEvidence(records, bound(ports.run_evidence, "platform run evidence"))
    report = ScenarioRunReporter(records=records, evidence=evidence).report(
        scope,
        RunReportRequest(
            mission_id=command.mission_id,
            candidate_id=command.candidate_id,
            blueprint_ref=stored.blueprint_ref,
            run=recorded.run,
            created_at=stored.created_at,
            created_by=stored.created_by,
        ),
    )
    if report.run_report != stored:
        raise SfxError("sfx.reporting.report_changed", "the records no longer give the stored report")
    refs = {case.fixture_ref for case in report.test_plan.test_cases if case.fixture_ref is not None}
    fixtures = (
        ReleasedFixtures(records, bound(ports.content_store, "content store")).resolve(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            scenario_id=command.scenario_id,
            fixture_refs=refs,
        )
        if refs
        else {}
    )
    expires_at = command.demonstration_expires_at
    try:
        package = build_package(
            scope,
            PackageRequest(
                report=report,
                approval=blueprint_approval(ports, scope, handoff.approval_ref, report.blueprint),
                contributors=blueprint_contributors(records, scope, report.blueprint),
                package_root=job_workspace(ports, scope, command.job_id),
                scenario_origin=command.scenario_origin,
                sealed_digests=ports.sealed_digests,
                sources=tuple(PackageSource(ref, item.content, "SYNTHETIC") for ref, item in sorted(fixtures.items())),
                demonstration=None if expires_at is None else DemonstrationTerms(expires_at),
            ),
            approvals=bound(ports.approvals, "approvals"),
        )
    except PackageExportRefused as refused:
        raise SfxError(refused.code, str(refused)) from refused
    view = PocPackageView(
        label="NOT PRODUCTION",
        digest=package.digest,
        expires_at=expires_at,
        files=tuple(
            PackageFileView(path=path, content_base64=base64.b64encode(content).decode("ascii"))
            for path, content in package.files
        ),
    )
    return view_result("sfx.export_package", PACKAGE_VIEW_SCHEMA, view)
