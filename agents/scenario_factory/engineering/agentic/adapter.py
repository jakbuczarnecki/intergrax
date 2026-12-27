# © Artur Czarnecki. All rights reserved.

"""``AGENTIC_ENGINEERING`` adapter behind ``EngineeringHandoffPort``; off unless enabled.

``hand_off`` never submits: it returns the reference of a job that a human created with
``submit``. SEF-X owns the job state; SFX keeps the reference only.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Literal

from intergrax.contracts.collaborative_work import CollaborativePrincipal
from intergrax.contracts.human_approver import HumanApproverEvidence

from agents.scenario_factory.blueprint.approval import require_covering_approval, require_human_approver
from agents.scenario_factory.blueprint.errors import ApprovalError
from agents.scenario_factory.canonical import CanonicalizationError, canonical_digest
from agents.scenario_factory.contracts import (
    BusinessScenarioSpecification,
    EngineeringHandoffRequest,
    ScenarioApprovalRef,
    ScenarioBlueprint,
    ScenarioTestPlan,
    SefIntentDraft,
    SefJobRef,
)
from agents.scenario_factory.contracts.base import ArtifactVersionRef, SfxContractModel
from agents.scenario_factory.services.errors import SfxPolicyError
from agents.scenario_factory.services.policy import SfxRequestContext, authorize

from ..errors import ApprovalRefused, BlueprintRefused, EngineeringModeNotSupported, TenantMismatch
from ..port import BlueprintApprovalSource
from .boundaries import (
    EngineeringGates,
    SubmissionLedger,
    SubmissionPath,
    SubmissionRecord,
)
from .draft import build_intent_draft
from .errors import (
    AgenticEngineeringDisabled,
    DelegatedSubmitRefused,
    DraftRefused,
    HumanSubmitRequired,
    SubmissionConflict,
    SubmissionInFlight,
    SubmitRefused,
)
from .sef import SefEngineeringClient
from .verification import BundleVerification, job_state_for_sef_state, verify_delivery_bundle


class AgenticEngineeringSettings(SfxContractModel):
    enabled: bool = False


class SubmitEvidence(SfxContractModel):
    """The authenticated request of the submitting door; never built from a payload."""

    context: SfxRequestContext
    approver: HumanApproverEvidence
    principal: CollaborativePrincipal


class AgenticHandoffResult(SfxContractModel):
    """``EngineeringHandoffResult`` of the agentic mode: a reference, no output."""

    handoff_request_ref: ArtifactVersionRef
    mode: Literal["AGENTIC_ENGINEERING"]
    output: None
    sef_job_ref: SefJobRef


class AgenticEngineeringAdapter:
    def __init__(
        self,
        *,
        approvals: BlueprintApprovalSource,
        ledger: SubmissionLedger,
        settings: AgenticEngineeringSettings | None = None,
        client: SefEngineeringClient | None = None,
        gates: EngineeringGates | None = None,
    ) -> None:
        self._approvals = approvals
        self._ledger = ledger
        self._settings = settings or AgenticEngineeringSettings()
        self._client = client
        self._gates = gates

    def prepare_draft(
        self,
        *,
        tenant_id: str,
        approval_ref: str,
        blueprint: ScenarioBlueprint,
        specification: BusinessScenarioSpecification,
        test_plan: ScenarioTestPlan,
    ) -> SefIntentDraft:
        """Draft the intent of an approved blueprint; nothing is sent."""
        self._require_enabled()
        _require_tenant(tenant_id, blueprint.tenant_id, specification.tenant_id, test_plan.tenant_id)
        approval = self._require_approval(tenant_id, approval_ref, blueprint)
        return build_intent_draft(
            blueprint=blueprint, specification=specification, test_plan=test_plan, approval=approval
        )

    def submit(
        self,
        *,
        tenant_id: str,
        request: EngineeringHandoffRequest,
        blueprint: ScenarioBlueprint,
        specification: BusinessScenarioSpecification,
        test_plan: ScenarioTestPlan,
        evidence: SubmitEvidence,
        delegation_grant_ref: str | None = None,
    ) -> SefJobRef:
        """The human submit of HO-2; repeating it returns the same job reference."""
        client = self._require_enabled()
        if delegation_grant_ref is not None:
            raise DelegatedSubmitRefused("a submit under a delegation grant is not available")
        draft = self._check_request(tenant_id, request, blueprint)
        _require_tenant(tenant_id, specification.tenant_id, test_plan.tenant_id)
        approval = self._require_approval(tenant_id, request.approval_ref, blueprint)
        expected = build_intent_draft(
            blueprint=blueprint, specification=specification, test_plan=test_plan, approval=approval
        )
        if draft != expected:
            raise DraftRefused("the draft is not the one derived from the approved records")
        principal_id = _require_human(tenant_id, evidence)
        if principal_id != draft.operator_id:
            raise SubmitRefused("only the approver named in the draft submits it")

        return self._send_once(client, tenant_id, draft, principal_id, path="HUMAN", blueprint=blueprint)

    def _send_once(
        self,
        client: SefEngineeringClient,
        tenant_id: str,
        draft: SefIntentDraft,
        submitted_by: str,
        *,
        path: SubmissionPath,
        blueprint: ScenarioBlueprint,
        grant_ref: str | None = None,
        envelope_digest: str | None = None,
        before_send: Callable[[], None] | None = None,
    ) -> SefJobRef:
        """The only send to SEF-X, shared by both submit paths; the caller has authorized ``draft``.

        ``before_send`` runs only when a send is about to happen, and raises to stop it. A
        refusal or failure before the send gives the claim back.
        """
        digest = canonical_digest(draft)
        build_key = canonical_digest([blueprint.workspace_id, blueprint.scenario_id, blueprint.canonical_digest])
        claim = self._ledger.claim(
            tenant_id=tenant_id,
            intent_id=draft.intent_id,
            draft_digest=digest,
            submitted_by=submitted_by,
            path=path,
            build_key=build_key,
            grant_ref=grant_ref,
            envelope_digest=envelope_digest,
        )
        record = claim.record
        _require_own_record(record, tenant_id, draft)
        if record.submitted_by != submitted_by:
            raise SubmissionConflict("the draft was claimed by another principal")
        if record.job is not None:
            return _require_job(record.job, draft.intent_id)
        if not claim.acquired:
            raise SubmissionInFlight("another submit of this draft is running")
        try:
            # A crash after an earlier send left no record here: ask before sending again.
            job = client.find_job(tenant_id=tenant_id, intent_id=draft.intent_id)
            if job is None and before_send is not None:
                before_send()
        except Exception:
            # A claim that cannot be given back expires; the refusal itself is what matters.
            with suppress(Exception):
                self._ledger.release(
                    tenant_id=tenant_id,
                    intent_id=draft.intent_id,
                    claim_epoch=claim.claim_epoch,
                    build_key=build_key,
                )
            raise
        if job is None:
            job = client.submit_intent(tenant_id=tenant_id, intent=draft)
        return self._record(tenant_id, draft.intent_id, job)

    def hand_off(
        self,
        *,
        tenant_id: str,
        request: EngineeringHandoffRequest,
        blueprint: ScenarioBlueprint,
        workspace_root: Path,
    ) -> AgenticHandoffResult:
        """Return the recorded job reference; SEF-X builds elsewhere, so nothing is written."""
        client = self._require_enabled()
        draft = self._check_request(tenant_id, request, blueprint)
        self._require_approval(tenant_id, request.approval_ref, blueprint)
        _, job = self._recorded_job(client, tenant_id, draft)
        return AgenticHandoffResult(
            handoff_request_ref=request.artifact_ref(), mode="AGENTIC_ENGINEERING", output=None, sef_job_ref=job
        )

    def submission(
        self, *, tenant_id: str, request: EngineeringHandoffRequest, blueprint: ScenarioBlueprint
    ) -> tuple[SubmissionRecord, SefJobRef]:
        """The recorded submission of this request; nothing is sent."""
        client = self._require_enabled()
        return self._recorded_job(client, tenant_id, self._check_request(tenant_id, request, blueprint))

    def delivery_state(self, *, tenant_id: str, job: SefJobRef) -> Literal["WAITING", "FAILED", "DELIVERED"]:
        """What SEF-X says about the job; an absent or paused execution is ``WAITING``."""
        view = self._require_enabled().read_delivery(tenant_id=tenant_id, job_id=job.job_id)
        if view is None or view.execution is None:
            return "WAITING"
        if (view.execution.job_id, view.execution.intent_id) != (job.job_id, job.intent_id):
            raise SubmissionConflict("SEF-X answered with another job")
        mapped = job_state_for_sef_state(view.execution.state)
        if mapped is None:
            return "DELIVERED"
        return "FAILED" if mapped == "FAILED" else "WAITING"

    def verify_delivery(
        self,
        *,
        tenant_id: str,
        request: EngineeringHandoffRequest,
        blueprint: ScenarioBlueprint,
        delivered_root: Path,
    ) -> BundleVerification:
        """Check the delivery of the recorded job; ``delivered_root`` holds only the delivered files."""
        client = self._require_enabled()
        draft = self._check_request(tenant_id, request, blueprint)
        approval = self._require_approval(tenant_id, request.approval_ref, blueprint)
        record, job = self._recorded_job(client, tenant_id, draft)
        return verify_delivery_bundle(
            tenant_id=tenant_id,
            request=request,
            blueprint=blueprint,
            record=record,
            job=job,
            approver_id=approval.approver.principal_id,
            delivery=client.read_delivery(tenant_id=tenant_id, job_id=job.job_id),
            delivered_root=delivered_root,
            gates=self._gates,
        )

    def _require_enabled(self) -> SefEngineeringClient:
        if not self._settings.enabled:
            raise AgenticEngineeringDisabled("agentic engineering is off")
        if self._client is None:
            raise AgenticEngineeringDisabled("no SEF-X client was supplied")
        return self._client

    def _recorded_job(
        self, client: SefEngineeringClient, tenant_id: str, draft: SefIntentDraft
    ) -> tuple[SubmissionRecord, SefJobRef]:
        record = self._ledger.get(tenant_id=tenant_id, intent_id=draft.intent_id)
        if record is None:
            raise HumanSubmitRequired("this draft was not submitted")
        _require_own_record(record, tenant_id, draft)
        if record.job is None:
            # A submit happened; recover the job SEF-X created, without sending anything.
            job = client.find_job(tenant_id=tenant_id, intent_id=draft.intent_id)
            if job is None:
                raise HumanSubmitRequired("SEF-X holds no job for this draft; submit it again")
            return record.model_copy(update={"job": job}), self._record(tenant_id, draft.intent_id, job)
        return record, _require_job(record.job, draft.intent_id)

    def _record(self, tenant_id: str, intent_id: str, job: SefJobRef) -> SefJobRef:
        _require_job(job, intent_id)
        recorded = self._ledger.record_job(tenant_id=tenant_id, intent_id=intent_id, job=job).job
        if recorded is None or recorded.job_id != job.job_id:
            raise SubmissionConflict("another job is already recorded for this draft")
        return _require_job(recorded, intent_id)

    @staticmethod
    def _check_request(
        tenant_id: str, request: EngineeringHandoffRequest, blueprint: ScenarioBlueprint
    ) -> SefIntentDraft:
        _require_tenant(tenant_id, request.tenant_id, blueprint.tenant_id)
        draft = request.sef_intent_draft
        if request.mode != "AGENTIC_ENGINEERING" or draft is None:
            raise EngineeringModeNotSupported(f"this adapter does not build in mode {request.mode}")
        try:
            request.verify_digest()
            blueprint.verify_digest()
        except CanonicalizationError as exc:
            raise BlueprintRefused("a record does not match its canonical digest") from exc
        if request.blueprint_ref != blueprint.artifact_ref() or request.blueprint_digest != blueprint.canonical_digest:
            raise BlueprintRefused("the request does not reference this exact blueprint")
        if (request.workspace_id, request.work_item_id, request.scenario_id, request.workspace_path) != (
            blueprint.workspace_id,
            blueprint.work_item_id,
            blueprint.scenario_id,
            blueprint.workspace_path,
        ):
            raise BlueprintRefused("request and blueprint differ in scope or workspace path")
        return draft

    def _require_approval(self, tenant_id: str, approval_ref: str, blueprint: ScenarioBlueprint) -> ScenarioApprovalRef:
        approval = self._approvals.resolve_approval(
            tenant_id=tenant_id, workspace_id=blueprint.workspace_id, approval_ref=approval_ref
        )
        if approval is None:
            raise ApprovalRefused("no recorded approval for this reference")
        _require_tenant(tenant_id, approval.tenant_id)
        if approval.binding_id != approval_ref:
            raise ApprovalRefused("the approval is not the one referenced")
        try:
            require_covering_approval(approval, blueprint, approval_kind="BLUEPRINT_APPROVAL")
        except (ApprovalError, CanonicalizationError) as exc:
            raise ApprovalRefused("the approval does not cover this exact blueprint") from exc
        return approval


def _require_tenant(tenant_id: str, *others: str) -> None:
    if not tenant_id or any(other != tenant_id for other in others):
        raise TenantMismatch("every record must belong to the calling tenant")


def _require_human(tenant_id: str, evidence: SubmitEvidence) -> str:
    """OD-SFX-17: the door must allow L2 and the principal must be an authenticated human."""
    context, approver, principal = evidence.context, evidence.approver, evidence.principal
    try:
        authorize(context, operation_level="L2")
    except SfxPolicyError as exc:
        raise SubmitRefused("this door, credential or actor may not submit") from exc
    if context.tenant_id != tenant_id:
        raise TenantMismatch("the submitter belongs to another tenant")
    try:
        require_human_approver(approver, principal, tenant_id)
    except ApprovalError as exc:
        if exc.code == "sfx.approval.tenant":
            raise TenantMismatch("the submitter belongs to another tenant") from exc
        raise SubmitRefused("only the identity-provider authenticated human submits") from exc
    return principal.principal_id


def _require_own_record(record: SubmissionRecord, tenant_id: str, draft: SefIntentDraft) -> None:
    if (record.tenant_id, record.intent_id, record.draft_digest) != (
        tenant_id,
        draft.intent_id,
        canonical_digest(draft),
    ):
        raise SubmissionConflict("the submission record belongs to other content")


def _require_job(job: SefJobRef, intent_id: str) -> SefJobRef:
    if job.intent_id != intent_id:
        raise SubmissionConflict("the job reference answers another intent")
    return job
