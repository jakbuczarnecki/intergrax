# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""One scoped shadow, canary, approval, promotion and rollback flow over existing owners (IIS-W7-06).

This module adds no store, lifecycle or promotion authority. AHI issues the proposal, keeps the
version lifecycle, applies and rolls back; Experimentation keeps the experiment record; Governance
records the stage approval. The flow only refuses to call the next owner step until the previous
one has passed. Nothing calls it: a host composes it explicitly and supplies every threshold.

Gate results and promotion evidence live in memory, so a trial cannot be resumed or applied after a
restart (fail closed). Rollback works after a restart because it reads only durable AHI records.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from intergrax.applications._shared.durable_adaptation_approval_wiring import (
    wire_durable_adaptation_approval,
)
from intergrax.experiments.models import ExperimentDecision, RegisterExperimentRequest
from intergrax.experiments.workflow import ExperimentSession
from intergrax.integrations.contracts.base import IntegrationConfigurationError
from intergrax.runtime.adaptive.adaptation_executor import (
    AdaptationExecutor,
    RollbackProfileResult,
)
from intergrax.runtime.adaptive.adaptation_models import AdaptationProposalPackage
from intergrax.runtime.adaptive.canary_traffic import should_route_canary_traffic
from intergrax.runtime.adaptive.contracts import (
    ProfileArtifactType,
    ProfileVersionDraft,
    ProfileVersionStatus,
)
from intergrax.runtime.adaptive.policy_learning_approval import PolicyLearningApprovalStore
from intergrax.runtime.adaptive.profile_lifecycle import ProfileVersionLifecycleManager
from intergrax.runtime.adaptive.profile_mutation_store import SQLiteAdaptiveProfileMutationStore
from intergrax.runtime.adaptive.profile_pointer_store import SQLiteProfileActivePointerStore
from intergrax.runtime.adaptive.profile_promotion import (
    InMemoryProfileEvidenceStore,
    ProfilePromotionEvidenceBundle,
)
from intergrax.runtime.adaptive.profile_version_store import SQLiteProfileVersionStore
from intergrax.runtime.adaptive.promotion_authority import (
    ProposalStoreIssuedLedger,
    require_issued_package,
)
from intergrax.runtime.adaptive.proposal_store import SQLiteProposalStore
from intergrax.runtime.governance.contracts.stage_approval import (
    StageApprovalRefusedError,
    StageApprovalScope,
    StageApprovalStage,
)
from intergrax.runtime.governance.sqlite_stage_approval_store import SQLiteStageApprovalStore

_OPERATION_PREFIX = "iis-w7-06"


class PromotionRefusal(StrEnum):
    SCOPE_MISMATCH = "scope_mismatch"
    NOT_ISSUED = "not_issued"
    ALREADY_STARTED = "already_started"
    TRIAL_CLOSED = "trial_closed"
    NO_ROLLBACK_BASELINE = "no_rollback_baseline"
    SHADOW_SKIPPED = "shadow_skipped"
    CANARY_SKIPPED = "canary_skipped"
    QUALITY_GATE_MISSING = "quality_gate_missing"
    QUALITY_GATE_FAILED = "quality_gate_failed"
    CONTAMINATED_DATA = "contaminated_data"
    APPROVAL_MISSING = "approval_missing"
    APPROVAL_REFUSED = "approval_refused"
    SELF_APPROVAL = "self_approval"
    ACTIVE_VERSION_CHANGED = "active_version_changed"


class ControlledPromotionRefusedError(ValueError):
    """The flow refused a step; no production pointer was changed by the refused call."""

    def __init__(self, reason: PromotionRefusal, detail: str) -> None:
        self.reason = reason
        super().__init__(f"controlled promotion refused ({reason.value}): {detail}")


@dataclass(frozen=True, slots=True)
class PromotionScope:
    tenant_id: str
    workspace_id: str
    task_class: str


@dataclass(frozen=True, slots=True)
class QualityBound:
    """Inclusive caller-supplied limits of one metric."""

    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        limits = [value for value in (self.minimum, self.maximum) if value is not None]
        if not limits or not all(math.isfinite(value) for value in limits):
            raise IntegrationConfigurationError("a quality bound needs at least one finite limit")

    def holds(self, value: float) -> bool:
        return (
            math.isfinite(value)
            and (self.minimum is None or value >= self.minimum)
            and (self.maximum is None or value <= self.maximum)
        )


@dataclass(frozen=True, slots=True)
class StageMeasurement:
    """Result of one evaluated stage, produced by the host's experiment run."""

    scope: PromotionScope
    run_ids: tuple[str, ...]
    case_ids: tuple[str, ...]
    metrics: Mapping[str, float]
    report_ref: str


@dataclass(frozen=True, slots=True)
class BaseEvidence:
    """References AHI requires at every stage; their owners are outside this flow."""

    evaluation_report_refs: tuple[str, ...]
    rollback_plan_ref: str
    change_ticket_ref: str
    security_adversarial_ref: str


@dataclass(frozen=True, slots=True)
class PromotionReceipt:
    proposal_id: str
    version_id: str
    restore_version_id: str
    artifact_type: ProfileArtifactType
    experiment_id: str
    approver_id: str


class ControlledPromotion:
    """Scoped composition of the AHI, Experimentation and Governance owners."""

    def __init__(
        self,
        *,
        scope: PromotionScope,
        experiments: ExperimentSession,
        approval_store: SQLiteStageApprovalStore,
        proposal_store: SQLiteProposalStore,
        profile_version_store: SQLiteProfileVersionStore,
        pointer_store: SQLiteProfileActivePointerStore,
        mutation_store: SQLiteAdaptiveProfileMutationStore,
        shadow_bounds: Mapping[str, QualityBound],
        canary_bounds: Mapping[str, QualityBound],
        production_bounds: Mapping[str, QualityBound],
        excluded_identifiers: frozenset[str],
    ) -> None:
        self.scope = scope
        self.experiments = experiments
        self.approval_store = approval_store
        self.proposal_store = proposal_store
        self.profile_version_store = profile_version_store
        self.pointer_store = pointer_store
        self.mutation_store = mutation_store
        self.shadow_bounds = dict(shadow_bounds)
        self.canary_bounds = dict(canary_bounds)
        self.production_bounds = dict(production_bounds)
        self.excluded_identifiers = frozenset(excluded_identifiers)
        self.evidence_store = InMemoryProfileEvidenceStore()
        self.lifecycle = ProfileVersionLifecycleManager(profile_version_store)
        self.ledger = ProposalStoreIssuedLedger(proposal_store)

    def executor(self, approval: PolicyLearningApprovalStore | None = None) -> AdaptationExecutor:
        return AdaptationExecutor(
            profile_store=self.profile_version_store,
            pointer_store=self.pointer_store,
            lifecycle_manager=self.lifecycle,
            mutation_store=self.mutation_store,
            approval_store=approval,
            issued_ledger=self.ledger,
            evidence_store=self.evidence_store,
        )

    def active_version_id(self, artifact_type: ProfileArtifactType) -> str | None:
        pointer = self.pointer_store.get_pointer(
            tenant_id=self.scope.tenant_id,
            task_class=self.scope.task_class,
            artifact_type=artifact_type,
        )
        return None if pointer is None else pointer.active_version_id

    def require_clean_measurement(self, measurement: StageMeasurement) -> None:
        if measurement.scope != self.scope:
            raise ControlledPromotionRefusedError(
                PromotionRefusal.SCOPE_MISMATCH, "measurement belongs to another scope"
            )
        if not (measurement.run_ids and measurement.case_ids and measurement.report_ref.strip()):
            raise ControlledPromotionRefusedError(
                PromotionRefusal.QUALITY_GATE_MISSING, "runs, case identifiers and a report are required"
            )
        used = {*measurement.run_ids, *measurement.case_ids, measurement.report_ref}
        if used & self.excluded_identifiers:
            raise ControlledPromotionRefusedError(
                PromotionRefusal.CONTAMINATED_DATA, "measurement uses excluded identifiers"
            )

    def failed_metrics(self, measurement: StageMeasurement, bounds: Mapping[str, QualityBound]) -> list[str]:
        if not bounds or not set(bounds) <= set(measurement.metrics):
            raise ControlledPromotionRefusedError(
                PromotionRefusal.QUALITY_GATE_MISSING, "no thresholds or a thresholded metric was not measured"
            )
        return sorted(name for name, bound in bounds.items() if not bound.holds(measurement.metrics[name]))

    def start(
        self,
        package: AdaptationProposalPackage,
        *,
        evidence: BaseEvidence,
        hypothesis: str,
        producer_id: str,
    ) -> PromotionTrial:
        """Verify the issued proposal, allocate its shadow version and register the experiment."""
        scope = self.scope
        try:
            require_issued_package(package, tenant_id=scope.tenant_id, task_class=scope.task_class, ledger=self.ledger)
        except ValueError as exc:
            raise ControlledPromotionRefusedError(PromotionRefusal.NOT_ISSUED, str(exc)) from exc
        draft = package.candidate.profile_draft
        if draft is None:
            raise ControlledPromotionRefusedError(PromotionRefusal.NOT_ISSUED, "proposal drafts no version")
        if not producer_id.strip():
            raise ControlledPromotionRefusedError(
                PromotionRefusal.SELF_APPROVAL, "the experiment producer must be named"
            )
        if self.profile_version_store.get(draft.version_id) is not None:
            raise ControlledPromotionRefusedError(
                PromotionRefusal.ALREADY_STARTED, "the version exists and its gate results are not kept"
            )
        baseline = self.active_version_id(draft.artifact_type)
        if baseline is None:
            raise ControlledPromotionRefusedError(
                PromotionRefusal.NO_ROLLBACK_BASELINE, "there is no accepted version to restore"
            )
        trial = PromotionTrial(
            promotion=self,
            package=package,
            draft=draft,
            evidence=evidence,
            baseline_version_id=baseline,
            producer_id=producer_id,
        )
        trial.allocate_shadow(hypothesis)
        return trial

    def rollback_on_regression(
        self,
        measurement: StageMeasurement,
        *,
        artifact_type: ProfileArtifactType,
        version_id: str,
        restore_version_id: str,
        experiment_id: str | None = None,
    ) -> RollbackProfileResult | None:
        """Restore the exact prior version when production bounds fail; ``None`` when they hold."""
        self.require_clean_measurement(measurement)
        failed = self.failed_metrics(measurement, self.production_bounds)
        if not failed:
            return None
        pointer = self.pointer_store.get_pointer(
            tenant_id=self.scope.tenant_id,
            task_class=self.scope.task_class,
            artifact_type=artifact_type,
        )
        if (
            pointer is None
            or pointer.active_version_id != version_id
            or pointer.previous_version_id != restore_version_id
        ):
            raise ControlledPromotionRefusedError(
                PromotionRefusal.ACTIVE_VERSION_CHANGED, "active or prior version differs from the promoted one"
            )
        restored = self.executor().rollback(
            tenant_id=self.scope.tenant_id,
            task_class=self.scope.task_class,
            artifact_type=artifact_type,
            expected_active_version_id=version_id,
            operation_id=f"{_OPERATION_PREFIX}:rollback:{version_id}",
        )
        if experiment_id is not None:
            self.experiments.decide(
                experiment_id,
                ExperimentDecision.PAUSE,
                notes=f"regression in {', '.join(failed)}; restored {restore_version_id}",
            )
        return restored


class PromotionTrial:
    """Gate results of one proposal; held in memory only."""

    def __init__(
        self,
        *,
        promotion: ControlledPromotion,
        package: AdaptationProposalPackage,
        draft: ProfileVersionDraft,
        evidence: BaseEvidence,
        baseline_version_id: str,
        producer_id: str,
    ) -> None:
        self._promotion = promotion
        self._package = package
        self._draft = draft
        self._evidence = evidence
        self._producer_id = producer_id
        self.baseline_version_id = baseline_version_id
        self.version_id = draft.version_id
        self.experiment_id = ""
        self._shadow_ref: str | None = None
        self._canary_started = False
        self._canary_ref: str | None = None
        self._closed = False

    def _put_evidence(self, target: ProfileVersionStatus, source: ProfileVersionStatus) -> None:
        self._promotion.evidence_store.put(
            ProfilePromotionEvidenceBundle(
                version_id=self.version_id,
                source_status=source,
                target_status=target,
                evaluation_report_refs=list(self._evidence.evaluation_report_refs),
                rollback_plan_ref=self._evidence.rollback_plan_ref,
                change_ticket_ref=self._evidence.change_ticket_ref,
                security_adversarial_ref=self._evidence.security_adversarial_ref,
                shadow_evaluation_ref=self._shadow_ref or "",
                canary_evaluation_ref=self._canary_ref or "",
            )
        )

    def _require_open(self) -> None:
        if self._closed:
            raise ControlledPromotionRefusedError(PromotionRefusal.TRIAL_CLOSED, "the trial has ended")

    def allocate_shadow(self, hypothesis: str) -> None:
        promotion = self._promotion
        scope = promotion.scope
        self._put_evidence(ProfileVersionStatus.SHADOW, ProfileVersionStatus.DRAFT)
        promotion.executor().shadow(self._package, tenant_id=scope.tenant_id, task_class=scope.task_class)
        self.experiment_id = promotion.experiments.register(
            RegisterExperimentRequest(
                tenant_id=scope.tenant_id,
                hypothesis=hypothesis,
                capability=scope.task_class,
                notes=f"proposal {self._package.proposal_id}; version {self.version_id}",
            )
        ).experiment_id

    def _close_failed(self, reason: str) -> None:
        """End the trial and take the candidate out of shadow or canary; production is untouched."""
        self._closed = True
        self._promotion.lifecycle.transition(self.version_id, target=ProfileVersionStatus.DRAFT)
        # Not DELETE: the store drops a deleted record, and a failed trial is evidence.
        self._promotion.experiments.decide(self.experiment_id, ExperimentDecision.PAUSE, notes=reason)

    def _evaluate(self, stage: str, measurement: StageMeasurement, bounds: Mapping[str, QualityBound]) -> str:
        try:
            self._promotion.require_clean_measurement(measurement)
        except ControlledPromotionRefusedError as refusal:
            if refusal.reason is PromotionRefusal.CONTAMINATED_DATA:
                self._close_failed(f"{stage}: {refusal.reason.value}")
            raise
        failed = self._promotion.failed_metrics(measurement, bounds)
        for run_id in measurement.run_ids:
            self._promotion.experiments.link_run(self.experiment_id, run_id)
        if failed:
            reason = f"{stage} bounds failed: {', '.join(failed)}"
            self._close_failed(reason)
            raise ControlledPromotionRefusedError(PromotionRefusal.QUALITY_GATE_FAILED, reason)
        return f"experiment:{self.experiment_id}:{stage}:{measurement.report_ref}"

    def record_shadow(self, measurement: StageMeasurement) -> None:
        self._require_open()
        self._shadow_ref = self._evaluate("shadow", measurement, self._promotion.shadow_bounds)

    def start_canary(self) -> None:
        self._require_open()
        if self._shadow_ref is None:
            raise ControlledPromotionRefusedError(PromotionRefusal.SHADOW_SKIPPED, "no passed shadow result")
        scope = self._promotion.scope
        self._put_evidence(ProfileVersionStatus.CANARY, ProfileVersionStatus.SHADOW)
        self._promotion.executor().canary(
            tenant_id=scope.tenant_id,
            task_class=scope.task_class,
            version_id=self.version_id,
            artifact_type=self._draft.artifact_type,
        )
        self._canary_started = True

    def routes_to_candidate(
        self,
        *,
        routing_key: str,
        canary_tenant_allowlist: list[str],
        canary_traffic_percent: float,
    ) -> bool:
        """Ask AHI canary routing; only an open canary ever receives traffic."""
        if self._closed or not self._canary_started:
            return False
        return should_route_canary_traffic(
            tenant_id=self._promotion.scope.tenant_id,
            routing_key=routing_key,
            canary_tenant_allowlist=canary_tenant_allowlist,
            canary_traffic_percent=canary_traffic_percent,
        )

    def record_canary(self, measurement: StageMeasurement) -> None:
        self._require_open()
        if not self._canary_started:
            raise ControlledPromotionRefusedError(PromotionRefusal.CANARY_SKIPPED, "canary was not started")
        self._canary_ref = self._evaluate("canary", measurement, self._promotion.canary_bounds)

    def promote(self, approval_reference: str) -> PromotionReceipt:
        """Apply the version with an independent Governance approval, compare-and-set on the baseline."""
        self._require_open()
        if self._shadow_ref is None:
            raise ControlledPromotionRefusedError(PromotionRefusal.SHADOW_SKIPPED, "no passed shadow result")
        if self._canary_ref is None:
            raise ControlledPromotionRefusedError(PromotionRefusal.CANARY_SKIPPED, "no passed canary result")
        promotion = self._promotion
        scope = promotion.scope
        artifact_type = self._draft.artifact_type
        if not approval_reference.strip():
            raise ControlledPromotionRefusedError(PromotionRefusal.APPROVAL_MISSING, "no approval reference")
        approval_scope = StageApprovalScope(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            artifact_id=artifact_type.value,
            version_id=self.version_id,
            stage=StageApprovalStage.PRODUCTION,
        )
        # Checked here for every proposal: AHI consults approval only when the loop requires a human.
        try:
            approval = promotion.approval_store.verify(approval_reference, approval_scope)
        except StageApprovalRefusedError as exc:
            raise ControlledPromotionRefusedError(PromotionRefusal.APPROVAL_REFUSED, exc.reason.value) from exc
        approver = approval.approver_id.strip().casefold()
        interested = (self._package.candidate.source_engine, self._producer_id, approval.requested_by)
        if approver in {actor.strip().casefold() for actor in interested}:
            raise ControlledPromotionRefusedError(
                PromotionRefusal.SELF_APPROVAL, "the approver proposed, produced or requested the change"
            )
        if promotion.active_version_id(artifact_type) != self.baseline_version_id:
            raise ControlledPromotionRefusedError(
                PromotionRefusal.ACTIVE_VERSION_CHANGED, "production changed since the trial started"
            )
        self._put_evidence(ProfileVersionStatus.ACTIVE, ProfileVersionStatus.CANARY)
        adapter = wire_durable_adaptation_approval(
            approval_store=promotion.approval_store,
            proposal_store=promotion.proposal_store,
            profile_version_store=promotion.profile_version_store,
            scope=approval_scope,
            reference=approval_reference,
            task_class=scope.task_class,
        )
        promotion.executor(adapter).apply(
            self._package,
            tenant_id=scope.tenant_id,
            task_class=scope.task_class,
            version_id=self.version_id,
            expected_active_version_id=self.baseline_version_id,
            operation_id=f"{_OPERATION_PREFIX}:apply:{self.version_id}",
        )
        self._closed = True
        # One promotion per approval: a rolled back version must not reuse it.
        promotion.approval_store.revoke(approval_reference, approval_scope)
        promotion.experiments.decide(self.experiment_id, ExperimentDecision.KEEP, notes=f"promoted {self.version_id}")
        return PromotionReceipt(
            proposal_id=self._package.proposal_id,
            version_id=self.version_id,
            restore_version_id=self.baseline_version_id,
            artifact_type=artifact_type,
            experiment_id=self.experiment_id,
            approver_id=approval.approver_id,
        )


def wire_controlled_promotion(
    *,
    scope: PromotionScope,
    experiments: ExperimentSession,
    approval_store: SQLiteStageApprovalStore,
    proposal_store: SQLiteProposalStore,
    profile_version_store: SQLiteProfileVersionStore,
    pointer_store: SQLiteProfileActivePointerStore,
    mutation_store: SQLiteAdaptiveProfileMutationStore,
    shadow_bounds: Mapping[str, QualityBound],
    canary_bounds: Mapping[str, QualityBound],
    production_bounds: Mapping[str, QualityBound],
    excluded_identifiers: frozenset[str],
) -> ControlledPromotion:
    """Compose the flow for one tenant, workspace and task class; it activates nothing by itself."""
    if not (
        isinstance(approval_store, SQLiteStageApprovalStore)
        and isinstance(proposal_store, SQLiteProposalStore)
        and isinstance(profile_version_store, SQLiteProfileVersionStore)
        and isinstance(pointer_store, SQLiteProfileActivePointerStore)
        and isinstance(mutation_store, SQLiteAdaptiveProfileMutationStore)
    ):
        raise IntegrationConfigurationError("controlled promotion requires durable owner stores")
    if not (scope.tenant_id.strip() and scope.workspace_id.strip() and scope.task_class.strip()):
        raise IntegrationConfigurationError("controlled promotion requires tenant, workspace and task class")
    if experiments.tenant_id != scope.tenant_id or experiments.workspace_id != scope.workspace_id:
        raise ControlledPromotionRefusedError(
            PromotionRefusal.SCOPE_MISMATCH, "the experiment session belongs to another scope"
        )
    if not (shadow_bounds and canary_bounds and production_bounds):
        raise ControlledPromotionRefusedError(
            PromotionRefusal.QUALITY_GATE_MISSING, "thresholds for every stage are caller-supplied"
        )
    return ControlledPromotion(
        scope=scope,
        experiments=experiments,
        approval_store=approval_store,
        proposal_store=proposal_store,
        profile_version_store=profile_version_store,
        pointer_store=pointer_store,
        mutation_store=mutation_store,
        shadow_bounds=shadow_bounds,
        canary_bounds=canary_bounds,
        production_bounds=production_bounds,
        excluded_identifiers=excluded_identifiers,
    )
