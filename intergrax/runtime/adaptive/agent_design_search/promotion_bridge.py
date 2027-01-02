# © Artur Czarnecki. All rights reserved.

"""ADAS shadow / canary / activation / rollback bridge (AHE-W6-01, 03, 04, 05).

Every mutation re-reads the sealed evidence, the owner attestations, the Governance approval and
the control-plane authorization. The active pointer moves only through the AHI profile mutation
store compare-and-set. A replayed operation never repeats an effect: an effect that already
happened is only reconciled into the journal.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime

from intergrax.contracts.agent_run import RequestIdentity, canonical_principal_id_from_request_identity
from intergrax.contracts.execution_identity import mint_event_id
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.runtime.adaptive.agent_design_search.archive import (
    AgentCandidateDeploymentState,
    AgentDesignArchive,
)
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AgentCandidateEvidenceBundle,
    AgentCandidateStatus,
    AgentDesignObjective,
    ConfigurationDelta,
    W2CompositeConfigurationDelta,
    W2ConfigurationDelta,
    W2MultiSurfaceConfigurationDelta,
)
from intergrax.runtime.adaptive.agent_design_search.events import AgentDesignEvent, AgentDesignEventType
from intergrax.runtime.adaptive.agent_design_search.promotion_approvals import (
    approval_reference_id,
    recorded_approval_scope,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import (
    AdasShadowRunRecord,
    AgentCandidatePromotionRequest,
    NoPromotionEvidence,
    PromotionApprovalError,
    PromotionConflictError,
    PromotionEvidenceError,
    PromotionEvidencePort,
    PromotionOperation,
    PromotionOperationState,
    PromotionStage,
    RollbackTrigger,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_evidence import (
    load_promotable_bundle,
    stage_evidence_bundle,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_journal import PromotionOperationJournal
from intergrax.runtime.adaptive.agent_design_search.promotion_registration import (
    AgentActiveRegistration,
    AgentRegistrationStore,
)
from intergrax.runtime.adaptive.agent_design_search.stage_lifecycle import AdasStageEventSink
from intergrax.runtime.adaptive.agent_design_search.static_gate import (
    merge_strategy_configuration_digest,
    w2_configuration_digest,
)
from intergrax.runtime.adaptive.canary_traffic import should_route_canary_traffic
from intergrax.runtime.adaptive.contracts import ProfileVersionDraft, ProfileVersionRecord, ProfileVersionStatus
from intergrax.runtime.adaptive.control_plane_governance import (
    AhiTenantScopeResolver,
    authorize_scoped_ahi_control_plane_mutation,
    build_apply_profile_mutation_request,
    build_rollback_profile_mutation_request,
    enforce_ahi_authorization_result,
    validate_ahi_principal_tenant_authority,
)
from intergrax.runtime.adaptive.profile_mutation_store import AdaptiveProfileMutationStore
from intergrax.runtime.adaptive.profile_pointer_store import (
    ProfileActivePointer,
    ProfileActivePointerStore,
    effective_active_pointer,
)
from intergrax.runtime.adaptive.profile_promotion import ProfilePromotionStage
from intergrax.runtime.adaptive.profile_version_store import ProfileVersionStore
from intergrax.runtime.adaptive.promotion_authority import (
    AhiCandidatePromotionAuthority,
    CandidatePromotionSubmission,
    PromotionAuthorityRefusedError,
    artifact_payload_digest,
    candidate_approval_scope,
)
from intergrax.runtime.governance.contracts.stage_approval import (
    StageApprovalError,
    StageApprovalLookupPort,
    StageApprovalScope,
)
from intergrax.runtime.governance.control_plane_mutation_authorization import (
    ControlPlaneMutationAuthorizationBoundary,
)

_PRIOR_STAGES = {
    PromotionStage.SHADOW: (),
    PromotionStage.CANARY: (PromotionStage.SHADOW,),
    PromotionStage.PRODUCTION: (PromotionStage.SHADOW, PromotionStage.CANARY),
}

_DEPLOYED = {
    PromotionStage.SHADOW: AgentCandidateStatus.SHADOW,
    PromotionStage.CANARY: AgentCandidateStatus.CANARY,
    PromotionStage.PRODUCTION: AgentCandidateStatus.PROMOTED,
}

_STAGE_EVENTS = {
    PromotionStage.SHADOW: AgentDesignEventType.PROMOTION_SHADOW_STARTED,
    PromotionStage.CANARY: AgentDesignEventType.PROMOTION_CANARY_STARTED,
    PromotionStage.PRODUCTION: AgentDesignEventType.PROMOTION_PRODUCTION_APPROVED,
}

_STAGE_ORDER = (AgentCandidateStatus.SHADOW, AgentCandidateStatus.CANARY, AgentCandidateStatus.PROMOTED)

_SOURCE_STATUSES: dict[PromotionStage, tuple[ProfileVersionStatus | None, ...]] = {
    PromotionStage.SHADOW: (None, ProfileVersionStatus.DRAFT),
    PromotionStage.CANARY: (ProfileVersionStatus.SHADOW,),
    PromotionStage.PRODUCTION: (ProfileVersionStatus.CANARY,),
}


def _principal_id(principal: RequestIdentity) -> str:
    try:
        return canonical_principal_id_from_request_identity(principal)
    except ValueError as error:
        raise PromotionApprovalError("principal has no identity") from error


def _target_version_id(bundle: AgentCandidateEvidenceBundle) -> str:
    scope = f"{bundle.tenant_id}\x00{bundle.workspace_id}\x00{bundle.candidate_id}"
    return f"adas_{hashlib.sha256(scope.encode('utf-8')).hexdigest()}"


@dataclass(frozen=True)
class AgentCandidatePromotionBridge:
    archive: AgentDesignArchive
    profile_store: ProfileVersionStore
    pointer_store: ProfileActivePointerStore
    mutation_store: AdaptiveProfileMutationStore
    journal: PromotionOperationJournal
    control_plane: ControlPlaneMutationAuthorizationBoundary
    tenant_resolver: AhiTenantScopeResolver
    registrations: AgentRegistrationStore
    events: AdasStageEventSink
    approvals: StageApprovalLookupPort | None = None
    """Governance durable stage approvals; without them nothing is promoted."""
    evidence: PromotionEvidencePort = field(default_factory=NoPromotionEvidence)
    clock: Callable[[], datetime] = lambda: datetime.now(UTC)
    application_id: str = "adas"

    def prepare(
        self,
        *,
        stage: PromotionStage,
        tenant_id: str,
        workspace_id: str,
        candidate_id: str,
        requested_by: str,
        canary_traffic_percent: float = 0.0,
        canary_tenant_allowlist: tuple[str, ...] = (),
        change_ticket_ref: str = "",
    ) -> AgentCandidatePromotionRequest:
        """Derive the request from sealed evidence; the caller only names scope and candidate."""
        bundle = load_promotable_bundle(
            self.archive, candidate_id=candidate_id, tenant_id=tenant_id, workspace_id=workspace_id
        )
        objective = bundle.objective
        assert objective is not None and bundle.bundle_digest is not None  # required by load_promotable_bundle
        if (stage is PromotionStage.CANARY) != (canary_traffic_percent > 0.0):
            raise PromotionConflictError("a traffic share is required for canary and only for canary")
        if (stage is PromotionStage.CANARY) != bool(canary_tenant_allowlist):
            raise PromotionConflictError("a tenant allow-list is required for canary and only for canary")
        return AgentCandidatePromotionRequest(
            stage=stage,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            task_class=objective.task_class,
            artifact_type=bundle.candidate_record.baseline.artifact_type,
            objective_id=bundle.objective_id,
            candidate_id=candidate_id,
            evidence_bundle_id=bundle.bundle_id,
            evidence_bundle_digest=bundle.bundle_digest,
            candidate_configuration_digest=bundle.candidate_configuration_digest,
            baseline_version_id=bundle.candidate_record.baseline.baseline_version_id,
            target_version_id=_target_version_id(bundle),
            requested_by=requested_by,
            canary_traffic_percent=canary_traffic_percent,
            canary_tenant_allowlist=tuple(sorted(set(canary_tenant_allowlist))),
            change_ticket_ref=change_ticket_ref,
        )

    def approval_scope(
        self,
        request: AgentCandidatePromotionRequest,
        *,
        prior_operations: dict[PromotionStage, str] | None = None,
    ) -> StageApprovalScope:
        """The scope Governance must approve before ``promote``; refuses incomplete evidence."""
        bundle = load_promotable_bundle(
            self.archive,
            candidate_id=request.candidate_id,
            tenant_id=request.tenant_id,
            workspace_id=request.workspace_id,
        )
        return candidate_approval_scope(self._submission(request, bundle, prior_operations or {}))

    @property
    def authority(self) -> AhiCandidatePromotionAuthority:
        """The AHI owner of every status transition and pointer move; ADAS performs none."""
        return AhiCandidatePromotionAuthority(
            profile_store=self.profile_store,
            pointer_store=self.pointer_store,
            mutation_store=self.mutation_store,
            approvals=self.approvals,
            clock=self.clock,
        )

    def promote(
        self,
        principal: RequestIdentity,
        request: AgentCandidatePromotionRequest,
        *,
        approval_reference: str = "",
        prior_operations: dict[PromotionStage, str] | None = None,
    ) -> PromotionOperation:
        """Run one stage. ``prior_operations`` names the committed earlier stages.

        ``approval_reference`` names the durable Governance approval of ``approval_scope(request)``.
        A replay of a pending operation may omit it.
        """
        self._require_principal(principal, request, "promote")
        if request.requested_by != _principal_id(principal):
            raise PromotionApprovalError("requested_by is not the authenticated principal")
        scope = {"tenant_id": request.tenant_id, "workspace_id": request.workspace_id}
        existing = self.journal.get(request.operation_id, **scope)
        if existing is not None:
            if self.journal.get(_rollback_id(request.operation_id), **scope) is not None:
                raise PromotionConflictError("operation was rolled back and cannot be replayed")
            if existing.state is PromotionOperationState.COMMITTED:
                return existing
            if self._effect_applied(request):
                return self._complete(existing)

        bundle = load_promotable_bundle(self.archive, candidate_id=request.candidate_id, **scope)
        submission = self._submission(request, bundle, prior_operations or {})
        reference = approval_reference or ("" if existing is None else existing.approval_reference)
        pointer = self._pointer(request)
        if pointer is None or pointer.active_version_id != request.baseline_version_id:
            raise PromotionConflictError("active configuration is not the evaluated baseline")
        self._require_source_state(request)
        requesters = tuple(
            item for item in (principal.user_id, principal.auth_subject, bundle.created_by) if item is not None
        )
        try:
            approval = self.authority.verify(submission, approval_reference=reference, requester_identities=requesters)
        except PromotionAuthorityRefusedError as error:
            raise PromotionApprovalError(str(error)) from error
        self._authorize(
            build_apply_profile_mutation_request(
                principal=principal,
                tenant_id=request.tenant_id,
                task_class=request.task_class,
                mutation_id=request.operation_id,
                artifact_type=request.artifact_type,
                current_active_version_id=request.baseline_version_id,
                target_version_id=request.target_version_id,
            ),
            operation=f"adas_{request.stage.value}",
        )
        operation = self.journal.begin(
            PromotionOperation(
                operation_id=request.operation_id,
                request=request,
                state=PromotionOperationState.PENDING,
                approval_id=approval_reference_id(reference),
                approver_id=approval.approver_id,
                approval_reference=reference,
                approval_artifact_id=candidate_approval_scope(submission).artifact_id,
                recorded_at=self.clock(),
            )
        )
        if operation.state is PromotionOperationState.COMMITTED:
            return operation
        if request.stage is PromotionStage.SHADOW and self.profile_store.get(request.target_version_id) is None:
            self._register(request, bundle)
        try:
            self.authority.apply(submission, approval_reference=reference, requester_identities=requesters)
        except PromotionAuthorityRefusedError as error:
            raise PromotionApprovalError(str(error)) from error
        return self._complete(operation)

    def rollback(
        self,
        principal: RequestIdentity,
        *,
        tenant_id: str,
        workspace_id: str,
        activation_operation_id: str,
        trigger: RollbackTrigger,
        evidence_ref: str,
    ) -> PromotionOperation:
        """Restore the configuration that was active before one committed activation."""
        if not evidence_ref.strip():
            raise PromotionEvidenceError(("rollback_evidence_ref",))
        scope = {"tenant_id": tenant_id, "workspace_id": workspace_id}
        activation = self.journal.get(activation_operation_id, **scope)
        if activation is None or activation.request.stage is not PromotionStage.PRODUCTION:
            raise PromotionConflictError("no activation operation in this scope")
        request = activation.request
        self._require_principal(principal, request, "rollback")
        pointer = self._pointer(request)
        restored = (
            pointer is not None
            and pointer.active_version_id == request.baseline_version_id
            and pointer.previous_version_id == request.target_version_id
        )
        operation_id = _rollback_id(activation_operation_id)
        existing = self.journal.get(operation_id, **scope)
        if existing is not None:
            if existing.state is PromotionOperationState.COMMITTED:
                return existing
            superseded = self._rollback_superseded(request, activation_operation_id, pointer, restored=restored)
            if superseded or restored:
                return self._complete(existing, superseded=superseded)
        # A pending activation whose pointer already moved is activated and may be rolled back.
        if (
            pointer is None
            or pointer.active_version_id != request.target_version_id
            or pointer.previous_version_id != request.baseline_version_id
        ):
            raise PromotionConflictError("active configuration no longer matches the activation lineage")
        self._authorize(
            build_rollback_profile_mutation_request(
                principal=principal,
                tenant_id=tenant_id,
                task_class=request.task_class,
                mutation_id=operation_id,
                artifact_type=request.artifact_type,
                current_active_version_id=request.target_version_id,
                target_previous_version_id=request.baseline_version_id,
            ),
            operation="adas_rollback",
        )
        operation = self.journal.begin(
            activation.model_copy(
                update={
                    "operation_id": operation_id,
                    "state": PromotionOperationState.PENDING,
                    "recorded_at": self.clock(),
                    "rollback_of": activation_operation_id,
                    "rollback_trigger": trigger,
                    "rollback_evidence_ref": evidence_ref,
                }
            )
        )
        if operation.state is PromotionOperationState.COMMITTED:
            return operation
        self.authority.restore(
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            task_class=request.task_class,
            artifact_type=request.artifact_type,
            version_id=request.target_version_id,
            operation_id=operation_id,
        )
        return self._complete(operation)

    def abort_canary(
        self,
        principal: RequestIdentity,
        *,
        tenant_id: str,
        workspace_id: str,
        canary_operation_id: str,
        trigger: RollbackTrigger,
        evidence_ref: str,
    ) -> PromotionOperation:
        """Guardrail abort: withdraw the candidate so every request gets the previous version."""
        if not evidence_ref.strip():
            raise PromotionEvidenceError(("rollback_evidence_ref",))
        scope = {"tenant_id": tenant_id, "workspace_id": workspace_id}
        canary = self.journal.get(canary_operation_id, **scope)
        if canary is None or canary.request.stage is not PromotionStage.CANARY or canary.rollback_of is not None:
            raise PromotionConflictError("no canary operation in this scope")
        request = canary.request
        self._require_principal(principal, request, "rollback")
        operation_id = _rollback_id(canary_operation_id)
        existing = self.journal.get(operation_id, **scope)
        if existing is not None and existing.state is PromotionOperationState.COMMITTED:
            return existing
        record = self.profile_store.get(request.target_version_id)
        if record is None or (existing is None and record.status is not ProfileVersionStatus.CANARY):
            raise PromotionConflictError("the candidate is not in canary")
        self._authorize(
            build_rollback_profile_mutation_request(
                principal=principal,
                tenant_id=tenant_id,
                task_class=request.task_class,
                mutation_id=operation_id,
                artifact_type=request.artifact_type,
                current_active_version_id=request.target_version_id,
                target_previous_version_id=request.baseline_version_id,
            ),
            operation="adas_canary_abort",
        )
        operation = self.journal.begin(
            canary.model_copy(
                update={
                    "operation_id": operation_id,
                    "state": PromotionOperationState.PENDING,
                    "recorded_at": self.clock(),
                    "rollback_of": canary_operation_id,
                    "rollback_trigger": trigger,
                    "rollback_evidence_ref": evidence_ref,
                }
            )
        )
        if operation.state is PromotionOperationState.COMMITTED:
            return operation
        self.authority.withdraw_canary(
            tenant_id=tenant_id,
            task_class=request.task_class,
            artifact_type=request.artifact_type,
            version_id=request.target_version_id,
            baseline_version_id=request.baseline_version_id,
        )
        return self._complete(operation)

    def reconcile_activation(
        self, operation_id: str, *, tenant_id: str, workspace_id: str
    ) -> PromotionOperation | None:
        """The activation as it took effect, or None when it never did; it applies nothing.

        A pending activation whose effect already happened is only committed into the journal.
        """
        operation = self.journal.get(operation_id, tenant_id=tenant_id, workspace_id=workspace_id)
        if operation is None or operation.request.stage is not PromotionStage.PRODUCTION:
            return None
        if operation.state is PromotionOperationState.COMMITTED:
            return operation
        if self.rollback_record(operation_id, tenant_id=tenant_id, workspace_id=workspace_id) is not None:
            return operation
        return self._complete(operation) if self._effect_applied(operation.request) else None

    def rollback_record(self, operation_id: str, *, tenant_id: str, workspace_id: str) -> PromotionOperation | None:
        """The rollback or canary abort recorded for one operation, pending or committed."""
        return self.journal.get(_rollback_id(operation_id), tenant_id=tenant_id, workspace_id=workspace_id)

    def route_canary(self, *, tenant_id: str, workspace_id: str, canary_operation_id: str, routing_key: str) -> str:
        """Pick exactly one version for a request, so a canary never duplicates effects."""
        scope = {"tenant_id": tenant_id, "workspace_id": workspace_id}
        operation = self.journal.get(canary_operation_id, **scope)
        if (
            operation is None
            or operation.request.stage is not PromotionStage.CANARY
            or operation.state is not PromotionOperationState.COMMITTED
        ):
            raise PromotionConflictError("no committed canary allocation in this scope")
        request = operation.request
        pointer = self._pointer(request)
        record = self.profile_store.get(request.target_version_id)
        if (
            pointer is None
            or pointer.active_version_id != request.baseline_version_id
            or record is None
            or record.status is not ProfileVersionStatus.CANARY
            or not _has_lineage(record, request)
            or not self._approval_is_live(operation)
        ):
            return request.baseline_version_id if pointer is None else pointer.active_version_id
        routed = should_route_canary_traffic(
            tenant_id=tenant_id,
            routing_key=routing_key,
            canary_tenant_allowlist=list(request.canary_tenant_allowlist),
            canary_traffic_percent=request.canary_traffic_percent,
        )
        return request.target_version_id if routed else request.baseline_version_id

    def require_live_shadow(
        self, principal: RequestIdentity, operation: PromotionOperation
    ) -> tuple[AgentCandidateEvidenceBundle, ProfileVersionRecord, ProfileVersionRecord]:
        """Bundle, candidate version and served baseline of an allocation that may execute in shadow."""
        request = operation.request
        self._require_principal(principal, request, "shadow_run")
        if (
            operation.request.stage is not PromotionStage.SHADOW
            or operation.state is not PromotionOperationState.COMMITTED
            or operation.rollback_of is not None
        ):
            raise PromotionConflictError("no committed shadow allocation in this scope")
        pointer = self._pointer(request)
        record = self.profile_store.get(request.target_version_id)
        baseline = self.profile_store.get(request.baseline_version_id)
        if (
            pointer is None
            or pointer.active_version_id != request.baseline_version_id
            or record is None
            or record.status is not ProfileVersionStatus.SHADOW
            or not _has_lineage(record, request)
            or baseline is None
            or not self._approval_is_live(operation)
        ):
            raise PromotionConflictError("the shadow allocation is not live over the served baseline")
        bundle = load_promotable_bundle(
            self.archive,
            candidate_id=request.candidate_id,
            tenant_id=request.tenant_id,
            workspace_id=request.workspace_id,
        )
        if bundle.bundle_digest != request.evidence_bundle_digest:
            raise PromotionConflictError("the sealed evidence differs from the allocated one")
        return bundle, record, baseline

    def record_shadow_evaluated(self, operation: PromotionOperation, record: AdasShadowRunRecord) -> None:
        """A shadow execution is one more evaluation of the candidate (section 17 event set)."""
        self._emit_event(
            operation,
            AgentDesignEventType.CANDIDATE_EVALUATION_COMPLETED,
            references=(operation.operation_id, record.candidate_execution_id, record.evaluation_ref),
            reason_code="shadow_passed" if record.passed else "shadow_failed",
        )

    def _approval_is_live(self, operation: PromotionOperation) -> bool:
        """Ask Governance again: expiry or revocation ends the canary allocation."""
        approval_scope = recorded_approval_scope(operation)
        if self.approvals is None or approval_scope is None:
            return False
        try:
            self.approvals.verify(operation.approval_reference, approval_scope, now=self.clock())
        except StageApprovalError:
            return False
        return True

    def _submission(
        self,
        request: AgentCandidatePromotionRequest,
        bundle: AgentCandidateEvidenceBundle,
        prior_operations: dict[PromotionStage, str],
    ) -> CandidatePromotionSubmission:
        expected = self.prepare(
            stage=request.stage,
            tenant_id=request.tenant_id,
            workspace_id=request.workspace_id,
            candidate_id=request.candidate_id,
            requested_by=request.requested_by,
            canary_traffic_percent=request.canary_traffic_percent,
            canary_tenant_allowlist=request.canary_tenant_allowlist,
            change_ticket_ref=request.change_ticket_ref,
        )
        if expected != request:
            raise PromotionConflictError("request does not match the sealed evidence")
        evidence = stage_evidence_bundle(
            request,
            self.evidence.attestations_for(request),
            stage_operation_ids=self._committed_stages(request, prior_operations),
        )
        return CandidatePromotionSubmission(
            submission_id=request.operation_id,
            stage=ProfilePromotionStage(request.stage.value),
            tenant_id=request.tenant_id,
            workspace_id=request.workspace_id,
            task_class=request.task_class,
            artifact_type=request.artifact_type,
            version_id=request.target_version_id,
            baseline_version_id=request.baseline_version_id,
            payload_digest=artifact_payload_digest(self._candidate_payload(request, bundle)),
            requested_by=request.requested_by,
            evidence=evidence,
            canary_traffic_percent=request.canary_traffic_percent,
            canary_tenant_allowlist=request.canary_tenant_allowlist,
        )

    def _require_principal(
        self, principal: RequestIdentity, request: AgentCandidatePromotionRequest, operation: str
    ) -> None:
        validate_ahi_principal_tenant_authority(
            principal=principal,
            tenant_id=request.tenant_id,
            task_class=request.task_class,
            artifact_type=request.artifact_type,
            operation=operation,
        )

    def _authorize(self, mutation, *, operation: str) -> None:  # type: ignore[no-untyped-def]
        result = authorize_scoped_ahi_control_plane_mutation(
            boundary=self.control_plane, tenant_resolver=self.tenant_resolver, request=mutation
        )
        enforce_ahi_authorization_result(result, operation=operation)

    def _committed_stages(
        self, request: AgentCandidatePromotionRequest, named: dict[PromotionStage, str]
    ) -> dict[PromotionStage, str]:
        committed: dict[PromotionStage, str] = {}
        for stage in _PRIOR_STAGES[request.stage]:
            operation = (
                self.journal.get(named[stage], tenant_id=request.tenant_id, workspace_id=request.workspace_id)
                if stage in named
                else None
            )
            if (
                operation is None
                or operation.state is not PromotionOperationState.COMMITTED
                or operation.rollback_of is not None
                or operation.request.stage is not stage
                or operation.request.candidate_id != request.candidate_id
                or operation.request.evidence_bundle_digest != request.evidence_bundle_digest
            ):
                raise PromotionEvidenceError((f"committed_{stage.value}_stage",))
            committed[stage] = operation.operation_id
        return committed

    def _pointer(self, request: AgentCandidatePromotionRequest) -> ProfileActivePointer | None:
        return effective_active_pointer(
            self.pointer_store,
            tenant_id=request.tenant_id,
            workspace_id=request.workspace_id,
            task_class=request.task_class,
            artifact_type=request.artifact_type,
        )

    def _effect_applied(self, request: AgentCandidatePromotionRequest) -> bool:
        if request.stage is PromotionStage.PRODUCTION:
            pointer = self._pointer(request)
            return pointer is not None and (pointer.active_version_id, pointer.previous_version_id) == (
                request.target_version_id,
                request.baseline_version_id,
            )
        record = self.profile_store.get(request.target_version_id)
        reached = ProfileVersionStatus.SHADOW if request.stage is PromotionStage.SHADOW else ProfileVersionStatus.CANARY
        return record is not None and record.status is reached and _has_lineage(record, request)

    def _require_source_state(self, request: AgentCandidatePromotionRequest) -> None:
        """Refuse before the journal entry, so a refused operation can never be reconciled."""
        record = self.profile_store.get(request.target_version_id)
        if record is not None:
            _require_lineage(record, request)
        status = None if record is None else record.status
        if status not in _SOURCE_STATUSES[request.stage]:
            raise PromotionConflictError(f"candidate version is not ready for {request.stage.value}")

    def _rollback_superseded(
        self,
        request: AgentCandidatePromotionRequest,
        activation_id: str,
        pointer: ProfileActivePointer | None,
        *,
        restored: bool,
    ) -> bool:
        """Whether a pending rollback was applied and later work moved on before it was recorded.

        Needs proof of the effect: otherwise the replay takes the lineage check and authorization.
        """
        history = self._registration_history(request)
        ids = [entry.operation_id for entry in history]
        if activation_id in ids and any(
            entry.rollback_of is None and entry.version_id == request.target_version_id
            for entry in history[ids.index(activation_id) + 1 :]
        ):
            return True  # activating the same version again requires the baseline to have been restored
        record = self.profile_store.get(request.target_version_id)
        return (
            not restored
            and pointer is not None
            and pointer.active_version_id != request.target_version_id
            and record is not None
            and record.status not in (ProfileVersionStatus.ACTIVE, ProfileVersionStatus.RETIRED)
        )

    def _registration_history(self, request: AgentCandidatePromotionRequest) -> list[AgentActiveRegistration]:
        return self.registrations.history(
            (request.tenant_id, request.workspace_id, self.application_id, request.objective_id)
        )

    def _complete(self, operation: PromotionOperation, *, superseded: bool = False) -> PromotionOperation:
        """Record an applied effect, then commit.

        Every write is idempotent per operation, so a crash in between is reconciled on replay.
        """
        request = operation.request
        activation_id = operation.rollback_of
        if activation_id is not None:
            undone = self.journal.get(activation_id, tenant_id=request.tenant_id, workspace_id=request.workspace_id)
            if undone is not None and undone.state is PromotionOperationState.PENDING:
                self._emit(undone)  # its effect was applied, its event not yet recorded
        if activation_id is not None and request.stage is PromotionStage.CANARY:
            self._record_state(request, AgentCandidateStatus.RETIRED, operation.operation_id)
        elif activation_id is None:
            if request.stage is PromotionStage.PRODUCTION:
                self._record_registration(request, operation.operation_id, rollback_of=None)
            self._record_state(request, _DEPLOYED[request.stage], operation.operation_id)
        else:
            # An activation that stayed pending is recorded before its rollback,
            # unless later work superseded it: its binding must not override theirs.
            if not superseded:
                self._record_registration(request, activation_id, rollback_of=None)
            history = self._registration_history(request)
            if not superseded or (history and history[-1].operation_id == activation_id):
                self._record_registration(request, operation.operation_id, rollback_of=activation_id)
            record = self.profile_store.get(request.target_version_id)
            restarted = (ProfileVersionStatus.SHADOW, ProfileVersionStatus.CANARY)
            if superseded:
                restarted += (ProfileVersionStatus.ACTIVE,)
            if record is None or record.status not in restarted:
                self._record_state(request, AgentCandidateStatus.PROMOTED, activation_id)
                self._record_state(request, AgentCandidateStatus.RETIRED, operation.operation_id)
        self._emit(operation)
        return self.journal.commit(
            operation.operation_id,
            tenant_id=request.tenant_id,
            workspace_id=request.workspace_id,
        )

    def _emit(self, operation: PromotionOperation) -> None:
        """One event per transition, before the commit: a failed emit is repeated on replay."""
        request = operation.request
        rolled_back = operation.rollback_of is not None
        self._emit_event(
            operation,
            AgentDesignEventType.ROLLBACK_COMPLETED if rolled_back else _STAGE_EVENTS[request.stage],
            references=(operation.operation_id, request.target_version_id, request.baseline_version_id),
            reason_code=None if operation.rollback_trigger is None else operation.rollback_trigger.value,
        )

    def _emit_event(
        self,
        operation: PromotionOperation,
        event_type: AgentDesignEventType,
        *,
        references: tuple[str, ...],
        reason_code: str | None,
    ) -> None:
        request = operation.request
        bundle = self.archive.get_sealed_evidence_bundle(
            request.evidence_bundle_id, tenant_id=request.tenant_id, workspace_id=request.workspace_id
        )
        objective = None if bundle is None else bundle.objective
        baseline_agent_id = objective.baseline_agent_id if isinstance(objective, AgentDesignObjective) else None
        search_run_id = None if bundle is None else bundle.search_run_id
        correlation_id = None if bundle is None else bundle.correlation_id
        trace_id = None if bundle is None else bundle.trace_id
        self.events.emit(
            AgentDesignEvent(
                event_type=event_type,
                event_id=mint_event_id(),
                timestamp=self.clock(),
                tenant_id=request.tenant_id,
                objective_id=request.objective_id,
                search_run_id=search_run_id or request.objective_id,
                candidate_id=request.candidate_id,
                baseline_agent_id=baseline_agent_id or request.baseline_version_id,
                task_class=request.task_class,
                correlation_id=correlation_id or operation.operation_id,
                trace_id=trace_id or operation.operation_id,
                actor=operation.approver_id,
                references=references,
                reason_code=reason_code,
            )
        )

    def _record_state(
        self,
        request: AgentCandidatePromotionRequest,
        status: AgentCandidateStatus,
        operation_id: str,
    ) -> None:
        history = self.archive.get_deployment_history(
            request.candidate_id, tenant_id=request.tenant_id, workspace_id=request.workspace_id
        )
        if status in _STAGE_ORDER and all(entry.operation_id != operation_id for entry in history):
            # Stages run before deployment states existed left no entry; the version lifecycle proves them.
            prior = history[-1].status if history else None
            start = _STAGE_ORDER.index(prior) + 1 if prior in _STAGE_ORDER else 0
            for missed in _STAGE_ORDER[start : _STAGE_ORDER.index(status)]:
                self._append_state(request, missed, f"{operation_id}_backfill_{missed.value}")
        self._append_state(request, status, operation_id)

    def _append_state(
        self,
        request: AgentCandidatePromotionRequest,
        status: AgentCandidateStatus,
        operation_id: str,
    ) -> None:
        self.archive.append_deployment_state(
            AgentCandidateDeploymentState(
                candidate_id=request.candidate_id,
                tenant_id=request.tenant_id,
                workspace_id=request.workspace_id,
                status=status,
                operation_id=operation_id,
                recorded_at=self.clock(),
            )
        )

    def _record_registration(
        self,
        request: AgentCandidatePromotionRequest,
        operation_id: str,
        *,
        rollback_of: str | None,
    ) -> None:
        self.registrations.record(
            AgentActiveRegistration(
                tenant_id=request.tenant_id,
                workspace_id=request.workspace_id,
                application_id=self.application_id,
                objective_id=request.objective_id,
                task_class=request.task_class,
                candidate_id=None if rollback_of else request.candidate_id,
                version_id=request.baseline_version_id if rollback_of else request.target_version_id,
                operation_id=operation_id,
                rollback_of=rollback_of,
            )
        )

    def _candidate_payload(
        self, request: AgentCandidatePromotionRequest, bundle: AgentCandidateEvidenceBundle
    ) -> dict[str, object]:
        """The configuration the sealed delta describes; its digest must equal the approved one."""
        candidate = bundle.candidate_record
        delta = candidate.configuration_delta
        if isinstance(delta, ConfigurationDelta):
            payload: dict[str, object] = {"merge_strategy": delta.replacement_value.value}
        else:
            baseline = self.profile_store.get(request.baseline_version_id)
            if baseline is None or (baseline.tenant_id, baseline.task_class, baseline.artifact_type) != (
                request.tenant_id,
                request.task_class,
                request.artifact_type,
            ):
                raise PromotionConflictError("the evaluated baseline version is not available in this scope")
            values = _values_of(baseline.artifact_payload)
            if values is None or w2_configuration_digest(*values) != candidate.baseline.baseline_configuration_digest:
                raise PromotionConflictError("the baseline version is not the evaluated baseline")
            components = (
                delta.components
                if isinstance(delta, W2CompositeConfigurationDelta | W2MultiSurfaceConfigurationDelta)
                else (delta,)
            )
            payload = _delta_payload(components, baseline.artifact_payload)
        if not _reproduces(payload, request.candidate_configuration_digest):
            raise _not_reproducible()
        return payload

    def _register(self, request: AgentCandidatePromotionRequest, bundle: AgentCandidateEvidenceBundle) -> None:
        self.profile_store.create_from_draft(
            ProfileVersionDraft(
                version_id=request.target_version_id,
                artifact_type=request.artifact_type,
                artifact_payload=self._candidate_payload(request, bundle),
                parent_version_id=request.baseline_version_id,
                created_by=request.evidence_bundle_digest,
                status=ProfileVersionStatus.DRAFT,
            ),
            tenant_id=request.tenant_id,
            task_class=request.task_class,
        )


_ADMITTED_FIELDS = frozenset({"merge_strategy", "max_parallel_nodes"})


def _not_reproducible() -> PromotionConflictError:
    return PromotionConflictError("candidate configuration cannot be reproduced from the sealed delta")


def _values_of(payload: Mapping[str, object]) -> tuple[MergeStrategy, int | None] | None:
    """Merge strategy and width of an orchestration payload; None when it holds anything else."""
    merge = payload.get("merge_strategy", MergeStrategy.CONCAT.value)
    width = payload.get("max_parallel_nodes")
    if not set(payload) <= _ADMITTED_FIELDS or not isinstance(merge, str):
        return None
    if merge not in {item.value for item in MergeStrategy}:
        return None
    if width is not None and (type(width) is not int or width < 1):
        return None
    return MergeStrategy(merge), width


def _delta_payload(components: tuple[W2ConfigurationDelta, ...], baseline: Mapping[str, object]) -> dict[str, object]:
    """The evaluated baseline with every admitted change applied; anything else is refused."""
    values = _values_of(baseline)
    if values is None:
        raise _not_reproducible()
    merge, width = values
    for delta in components:
        replacement = delta.replacement_value
        if delta.admitted_field == "merge_strategy" and type(replacement) is str:
            if replacement not in {item.value for item in MergeStrategy}:
                raise _not_reproducible()
            merge = MergeStrategy(replacement)
        elif delta.admitted_field == "max_parallel_nodes" and type(replacement) is int and replacement >= 1:
            width = replacement
        else:
            raise _not_reproducible()
    payload: dict[str, object] = {"merge_strategy": merge.value}
    if width is not None:
        payload["max_parallel_nodes"] = width
    return payload


def _reproduces(payload: Mapping[str, object], configuration_digest: str) -> bool:
    """The payload is exactly the approved configuration (W1 or W2 digest)."""
    values = _values_of(payload)
    if values is None or "merge_strategy" not in payload:
        return False
    merge, width = values
    if set(payload) == {"merge_strategy"} and merge_strategy_configuration_digest(merge) == configuration_digest:
        return True
    return w2_configuration_digest(merge, width) == configuration_digest


def _rollback_id(activation_operation_id: str) -> str:
    return f"{activation_operation_id}_rollback"


def _has_lineage(record: ProfileVersionRecord, request: AgentCandidatePromotionRequest) -> bool:
    """The registered version is exactly the evaluated candidate: scope, parent, evidence and payload."""
    return (record.tenant_id, record.task_class, record.artifact_type, record.parent_version_id, record.created_by) == (
        request.tenant_id,
        request.task_class,
        request.artifact_type,
        request.baseline_version_id,
        request.evidence_bundle_digest,
    ) and _reproduces(record.artifact_payload, request.candidate_configuration_digest)


def _require_lineage(record: ProfileVersionRecord, request: AgentCandidatePromotionRequest) -> None:
    if not _has_lineage(record, request):
        raise PromotionConflictError("candidate version lineage does not match the evidence")
