# © Artur Czarnecki. All rights reserved.

"""Sandbox qualification as humans decide it: the recorded result, then the independent certification.

SFX generates neither record. A tester states the checks and the verdict about one recorded and
evaluated sandbox run. A different human, who authored neither that record nor the design and did not
submit the build, certifies exactly the digest they reviewed (OD-SFX-17, OD-SFX-18). The certified
record repeats what was reviewed and names the verifier. Nothing here certifies anything for production.
"""

from __future__ import annotations

from typing import Final, Literal, get_args

from intergrax.contracts.collaborative_work import WorkArtifactVersionRef

from ..blueprint import blueprint_contributors
from ..contracts import (
    ArtifactVersionRef,
    EngineeringHandoffRequest,
    EngineeringJobRecord,
    PrincipalRef,
    ScenarioBlueprint,
    ScenarioLifecycleRecord,
    ScenarioQualificationRecord,
)
from ..contracts.evidence import QualificationCheckId
from ..execution import RecordedSandboxRuns
from ..persistence import SfxArtifactStore, SfxScope, SfxTransitionRejected, sfx_artifact_id
from . import commands as c
from .errors import SfxError, SfxPolicyError
from .layer import SfxResult
from .lifecycle import ScenarioProgress
from .policy import SfxRequestContext
from .ports import SfxPorts, bound
from .support import actor_of, command_operation, human_approver, record_result, scope_of, stored_record

QUALIFICATION_KIND: Final = "qualification"

SCAFFOLD_LIMITATION: Final = (
    "DETERMINISTIC_SCAFFOLD: factory determinism and conformance only; no business logic is certified."
)

UNSTATED_CHECKS: Final = "Checks nobody stated a result for: "

#: What a certified record takes unchanged from the record the certifier reviewed.
_REVIEWED_FIELDS: Final = (
    "package",
    "blueprint_digest",
    "engineering_job_ref",
    "measurement_sha",
    "checks",
    "verdict",
    "implementer",
    "evidence_bundle_digest",
)


def _current_build(
    ports: SfxPorts, scope: SfxScope, scenario_id: str, head: ScenarioLifecycleRecord | None
) -> tuple[ScenarioLifecycleRecord, EngineeringJobRecord]:
    """The head and the job it names; certification exists only for a tracked, built scenario."""
    if head is None or head.engineering_job_ref is None:
        raise SfxTransitionRejected("the scenario has no build in its lifecycle")
    job_id = head.engineering_job_ref.artifact_id.rsplit(":", 1)[1]
    return head, bound(ports.jobs, "engineering jobs").job(scope, scenario_id, job_id)


def _with_unstated_checks(command: c.RecordQualificationCommand) -> tuple[str, ...]:
    """The stated limitations, and by name every check the tester said nothing about."""
    stated = {check.check_id for check in command.checks}
    unstated = [check_id for check_id in get_args(QualificationCheckId) if check_id not in stated]
    limitations = set(command.limitations)
    if unstated:
        limitations.add(f"{UNSTATED_CHECKS}{', '.join(unstated)}.")
    return tuple(sorted(limitations))


def _publish(
    records: SfxArtifactStore,
    ports: SfxPorts,
    scope: SfxScope,
    scenario_id: str,
    level: Literal["SANDBOX_TESTED", "SANDBOX_CERTIFIED"],
    work_item_id: str,
    actor: PrincipalRef,
    content: dict[str, object],
) -> ScenarioQualificationRecord:
    """A new version of the level's record, or the current one when it says the same."""
    artifact_id = sfx_artifact_id(scenario_id, QUALIFICATION_KIND, level.lower())
    current = records.current(scope, artifact_id, ScenarioQualificationRecord)

    def _sealed(version: int, created_at: str) -> ScenarioQualificationRecord:
        return ScenarioQualificationRecord.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=work_item_id,
            scenario_id=scenario_id,
            artifact_id=artifact_id,
            version=version,
            created_at=created_at,
            created_by=actor,
            qualification_level=level,
            certifies_production=False,
            **content,
        )

    if current is not None and _sealed(current.version, current.created_at) == current:
        return current
    record = _sealed(1 if current is None else current.version + 1, ports.clock().isoformat())
    records.append(scope, record)
    return record


def _record_qualification(
    ports: SfxPorts, command: c.RecordQualificationCommand, context: SfxRequestContext
) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    human_approver(context, scope.tenant_id)
    records = bound(ports.records, "records")
    progress = ScenarioProgress(ports, scope, command.scenario_id, actor_of(context), context.door)
    head, job = _current_build(ports, scope, command.scenario_id, progress.require("SANDBOX_TESTED"))
    if job.artifact_id.rsplit(":", 1)[1] != command.job_id:
        raise SfxTransitionRejected("this job is not the current build of the scenario")
    output = bound(job.output, "a delivered engineering output")
    recorded = RecordedSandboxRuns(records).get(scope, command.scenario_id, command.run_id)
    if recorded is None or recorded.run.package_tree_digest != output.generated_tree_digest:
        raise SfxError("sfx.persistence.not_found", "no recorded sandbox run of this build with this id")
    verdict = bound(ports.evaluation, "evaluation").verdict(
        scope, command.scenario_id, command.mission_id, command.candidate_id, command.run_id
    )
    if verdict is None:
        raise SfxError("sfx.persistence.not_found", "the run has no recorded evaluation")
    passing = all(check.status not in ("FAIL", "BLOCKED") for check in command.checks)
    if command.verdict == "PASS" and (verdict.overall != "PASS" or not passing):
        raise SfxPolicyError(
            "sfx.policy.verdict_contradicts_evidence",
            "a PASS needs a passing evaluation and no failed or blocked check",
            pointer="/verdict",
        )
    request = records.get(
        scope, job.handoff_request_ref.artifact_id, job.handoff_request_ref.version, EngineeringHandoffRequest
    )
    if request is None:
        raise SfxError("sfx.persistence.not_found", "the handoff request of the build is missing")
    record = _publish(
        records,
        ports,
        scope,
        command.scenario_id,
        "SANDBOX_TESTED",
        head.work_item_id,
        actor_of(context),
        {
            "package": output.package,
            "blueprint_digest": request.blueprint_digest,
            "engineering_job_ref": job.artifact_ref(),
            "measurement_sha": recorded.measurement_sha,
            "checks": command.checks,
            "verdict": command.verdict,
            # The job is run by the worker; who built it is the author of the accepted handoff request.
            "implementer": request.created_by,
            "verifier": None,
            "evidence_bundle_digest": output.evidence_bundle_digest,
            "limitations": _with_unstated_checks(command),
        },
    )
    return record_result("sfx.record_qualification", record)


def _certify_sandbox(ports: SfxPorts, command: c.CertifySandboxCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    evidence, principal = human_approver(context, scope.tenant_id)
    records = bound(ports.records, "records")
    progress = ScenarioProgress(ports, scope, command.scenario_id, actor_of(context), context.door)
    head, job = _current_build(
        ports, scope, command.scenario_id, progress.require("SANDBOX_TESTED", "SANDBOX_CERTIFIED")
    )
    ref: ArtifactVersionRef = command.qualification_ref
    stored = records.require_reference(scope, command.scenario_id, ref)
    tested = stored_record(records, scope, command.scenario_id, ref, ScenarioQualificationRecord)
    current = records.current(scope, ref.artifact_id, ScenarioQualificationRecord)
    if tested.qualification_level != "SANDBOX_TESTED" or current != tested:
        raise SfxTransitionRejected("certification is of the current SANDBOX_TESTED record")
    if tested.engineering_job_ref.artifact_id != job.artifact_id:
        raise SfxTransitionRejected("the record is of another build")
    if tested.verdict != "PASS" or any(check.status in ("FAIL", "BLOCKED") for check in tested.checks):
        raise SfxTransitionRejected("a failed qualification is not certified")
    if principal.principal_id == tested.implementer.principal_id:
        raise SfxPolicyError("sfx.policy.self_certification", "the implementer does not certify their own build")
    if head.to == "SANDBOX_CERTIFIED" and head.subject_artifact_ref != ref:
        raise SfxTransitionRejected("the scenario is already certified on another record")
    request = records.get(
        scope, job.handoff_request_ref.artifact_id, job.handoff_request_ref.version, EngineeringHandoffRequest
    )
    if request is None:
        raise SfxError("sfx.persistence.not_found", "the handoff request of the build is missing")
    blueprint = stored_record(records, scope, command.scenario_id, request.blueprint_ref, ScenarioBlueprint)
    approval = bound(ports.approvals, "approvals").approve(
        approval_kind="SANDBOX_CERTIFICATION",
        artifact=tested,
        reviewed_digest=command.reviewed_digest,
        version_ref=WorkArtifactVersionRef(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=stored.work_item_id,
            work_artifact_id=stored.work_artifact_id,
            work_artifact_version_id=stored.work_artifact_version_id,
        ),
        decision_proposal=command.decision_proposal,
        approver=evidence,
        principal=principal,
        contributors=(*blueprint_contributors(records, scope, blueprint), tested.implementer),
    )
    reviewed = dict(tested)
    content: dict[str, object] = {name: reviewed[name] for name in _REVIEWED_FIELDS}
    limitations = set(tested.limitations)
    if job.mode == "DETERMINISTIC_SCAFFOLD":
        limitations.add(SCAFFOLD_LIMITATION)
    content["limitations"] = tuple(sorted(limitations))
    content["verifier"] = PrincipalRef(principal_id=principal.principal_id, actor_kind="HUMAN")
    certified = _publish(
        records,
        ports,
        scope,
        command.scenario_id,
        "SANDBOX_CERTIFIED",
        head.work_item_id,
        actor_of(context),
        content,
    )
    if head.to == "SANDBOX_TESTED":
        progress.advance(
            head,
            "SANDBOX_CERTIFIED",
            subject=ref,
            evidence=(certified.canonical_digest,),
            binding=approval.binding_id,
            intervention="DESIGNED_APPROVAL",
            job=tested.engineering_job_ref,
            reason="an independent human certified the sandbox qualification",
        )
    return record_result("sfx.certify_sandbox", certified)


CERTIFICATION_OPERATIONS = (
    command_operation("sfx.record_qualification", "L2", c.RecordQualificationCommand, _record_qualification),
    command_operation("sfx.certify_sandbox", "L2", c.CertifySandboxCommand, _certify_sandbox),
)
