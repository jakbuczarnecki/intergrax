# © Artur Czarnecki. All rights reserved.

"""Adaptation executor for shadow/canary/apply/rollback (Phase W-ADAPT-3.3, W-ADAPT-4.4–4.5)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from intergrax.runtime.adaptive.activation_consistency import (
    ActivationOperation,
    ActivationOperationKind,
    ActivationOperationState,
    ActivationReconciliation,
)
from intergrax.runtime.adaptive.adaptation_models import AdaptationProposalPackage
from intergrax.runtime.adaptive.contracts import (
    ProfileArtifactType,
    ProfileVersionDraft,
    ProfileVersionRecord,
    ProfileVersionStatus,
)
from intergrax.runtime.adaptive.policy_learning_approval import PolicyLearningApprovalStore
from intergrax.runtime.adaptive.profile_lifecycle import ProfileVersionLifecycleManager
from intergrax.runtime.adaptive.profile_mutation_store import AdaptiveProfileMutationStore
from intergrax.runtime.adaptive.profile_pointer_store import ProfileActivePointerStore
from intergrax.runtime.adaptive.profile_promotion import (
    ProfileEvidenceReferenceResolver,
    ProfileEvidenceStore,
    evaluate_profile_promotion,
)
from intergrax.runtime.adaptive.profile_version_store import ProfileVersionStore
from intergrax.runtime.adaptive.promotion_authority import (
    IssuedPackageLedger,
    PromotionDecision,
    gates_actually_passed,
    issue_promotion_decision,
    require_issued_package,
    require_issued_proposal,
    verify_promotion_decision,
)


class ShadowAllocationResult(BaseModel):
    """Outcome of allocating a governed proposal for shadow evaluation."""

    model_config = ConfigDict(extra="forbid")

    tenant_id: str
    task_class: str
    candidate_profile_version_id: str
    proposal_id: str
    loop_id: str
    trace_tag: str = Field(
        default="candidate_profile_version_id",
        description="Trace metadata key for shadow runs",
    )


class CanaryPromotionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: str
    task_class: str
    version_id: str
    artifact_type: ProfileArtifactType


class ApplyProfileResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: str
    task_class: str
    applied_version_id: str
    artifact_type: ProfileArtifactType
    previous_version_id: str | None = None


class RollbackProfileResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: str
    task_class: str
    restored_version_id: str
    artifact_type: ProfileArtifactType
    rolled_back_version_id: str | None = None


class AdaptationExecutor:
    """Materialize approved proposals and shift active profile version pointers."""

    def __init__(
        self,
        *,
        profile_store: ProfileVersionStore,
        pointer_store: ProfileActivePointerStore,
        lifecycle_manager: ProfileVersionLifecycleManager,
        mutation_store: AdaptiveProfileMutationStore,
        approval_store: PolicyLearningApprovalStore | None = None,
        issued_ledger: IssuedPackageLedger | None = None,
        evidence_store: ProfileEvidenceStore | None = None,
        evidence_resolver: ProfileEvidenceReferenceResolver | None = None,
    ) -> None:
        self._profile_store = profile_store
        self._pointer_store = pointer_store
        self._lifecycle_manager = lifecycle_manager
        self._mutation_store = mutation_store
        self._approval_store = approval_store
        self._issued_ledger = issued_ledger
        self._evidence_store = evidence_store
        self._evidence_resolver = evidence_resolver

    def shadow(
        self,
        package: AdaptationProposalPackage,
        *,
        tenant_id: str,
        task_class: str,
    ) -> ShadowAllocationResult:
        if not gates_actually_passed(package):
            raise ValueError("Cannot shadow a proposal that failed governance gates")
        draft = package.candidate.profile_draft
        if draft is None:
            raise ValueError("Shadow allocation requires a ProfileVersionDraft")
        require_issued_package(package, tenant_id=tenant_id, task_class=task_class, ledger=self._issued_ledger)
        self._require_evidence(
            draft.version_id,
            source=ProfileVersionStatus.DRAFT,
            target=ProfileVersionStatus.SHADOW,
        )

        record = self._profile_store.create_from_draft(
            ProfileVersionDraft(
                version_id=draft.version_id,
                artifact_type=draft.artifact_type,
                artifact_payload=dict(draft.artifact_payload),
                parent_version_id=draft.parent_version_id,
                created_by=package.proposal_id,
                status=ProfileVersionStatus.DRAFT,
            ),
            tenant_id=tenant_id,
            task_class=task_class,
        )
        promoted = self._lifecycle_manager.transition(
            record.version_id,
            target=ProfileVersionStatus.SHADOW,
        )
        return ShadowAllocationResult(
            tenant_id=tenant_id,
            task_class=task_class,
            candidate_profile_version_id=promoted.version_id,
            proposal_id=package.proposal_id,
            loop_id=package.candidate.loop_id,
        )

    def canary(
        self,
        *,
        tenant_id: str,
        task_class: str,
        version_id: str,
        artifact_type: ProfileArtifactType,
    ) -> CanaryPromotionResult:
        record = self._require_scoped_version(
            version_id,
            tenant_id=tenant_id,
            task_class=task_class,
            artifact_type=artifact_type,
        )
        if record.status != ProfileVersionStatus.SHADOW:
            raise ValueError(f"Canary promotion requires shadow status, got {record.status.value}")
        issued = require_issued_proposal(
            record.created_by,
            tenant_id=tenant_id,
            task_class=task_class,
            ledger=self._issued_ledger,
        )
        draft = issued.candidate.profile_draft
        if draft is None or draft.version_id != version_id:
            raise ValueError("Canary version does not match the issued proposal draft")
        self._require_evidence(version_id, source=record.status, target=ProfileVersionStatus.CANARY)
        promoted = self._lifecycle_manager.transition(version_id, target=ProfileVersionStatus.CANARY)
        return CanaryPromotionResult(
            tenant_id=tenant_id,
            task_class=task_class,
            version_id=promoted.version_id,
            artifact_type=promoted.artifact_type,
        )

    def decide_promotion(
        self,
        package: AdaptationProposalPackage,
        *,
        tenant_id: str,
        task_class: str,
        version_id: str,
    ) -> PromotionDecision:
        """ADAS-facing port: issue one scope-bound decision or raise (fail closed)."""
        record = self._validate_apply_promotion_authority(
            package,
            tenant_id=tenant_id,
            task_class=task_class,
            version_id=version_id,
        )
        return issue_promotion_decision(
            package,
            tenant_id=tenant_id,
            task_class=task_class,
            artifact_type=record.artifact_type,
            version_id=version_id,
            approval_store=self._approval_store,
        )

    def apply(
        self,
        package: AdaptationProposalPackage,
        *,
        tenant_id: str,
        task_class: str,
        version_id: str,
        expected_active_version_id: str | None,
        decision: PromotionDecision | None = None,
        operation_id: str | None = None,
    ) -> ApplyProfileResult:
        """Activate a promoted version with compare-and-set on ``expected_active_version_id``.

        With ``operation_id`` the activation is recorded (identity, expected and new version): a repeat with
        the same identity returns the recorded result, a changed repeat is refused, a crash is reconciled by
        ``reconcile_activations``.
        """
        replayed = self._replay_committed_apply(
            operation_id,
            tenant_id=tenant_id,
            task_class=task_class,
            version_id=version_id,
            expected_active_version_id=expected_active_version_id,
        )
        if replayed is not None:
            return replayed
        record = self._validate_apply_promotion_authority(
            package,
            tenant_id=tenant_id,
            task_class=task_class,
            version_id=version_id,
        )
        if decision is None:
            decision = self.decide_promotion(
                package,
                tenant_id=tenant_id,
                task_class=task_class,
                version_id=version_id,
            )
        verify_promotion_decision(
            decision,
            package,
            tenant_id=tenant_id,
            task_class=task_class,
            artifact_type=record.artifact_type,
            version_id=version_id,
            approval_store=self._approval_store,
        )
        if record.status not in {ProfileVersionStatus.SHADOW, ProfileVersionStatus.CANARY}:
            raise ValueError(f"Apply requires shadow or canary status, got {record.status.value}")
        # Production-stage evidence (including canary evaluation) is mandatory even when the
        # version is applied from shadow; the status check above stays the lifecycle guard.
        self._require_evidence(version_id, source=ProfileVersionStatus.CANARY, target=ProfileVersionStatus.ACTIVE)
        if operation_id is not None:
            self._mutation_store.begin_activation(
                ActivationOperation(
                    operation_id=operation_id,
                    kind=ActivationOperationKind.APPLY,
                    tenant_id=tenant_id,
                    task_class=task_class,
                    artifact_type=record.artifact_type,
                    target_version_id=version_id,
                    expected_active_version_id=expected_active_version_id,
                )
            )
        swapped = self._mutation_store.commit_apply(
            tenant_id=tenant_id,
            task_class=task_class,
            artifact_type=record.artifact_type,
            target_version_id=version_id,
            expected_active_version_id=expected_active_version_id,
            operation_id=operation_id,
        )
        return ApplyProfileResult(
            tenant_id=tenant_id,
            task_class=task_class,
            applied_version_id=swapped.active_version_id,
            artifact_type=record.artifact_type,
            previous_version_id=swapped.previous_version_id,
        )

    def rollback(
        self,
        *,
        tenant_id: str,
        task_class: str,
        artifact_type: ProfileArtifactType,
        expected_active_version_id: str,
        operation_id: str | None = None,
    ) -> RollbackProfileResult:
        """Restore the recorded previous version; ``operation_id`` makes the rollback idempotent."""
        self._require_scoped_version(
            expected_active_version_id,
            tenant_id=tenant_id,
            task_class=task_class,
            artifact_type=artifact_type,
        )
        if operation_id is not None:
            existing = self._mutation_store.get_activation(operation_id)
            if existing is not None:
                target_version_id = existing.target_version_id
            else:
                pointer = self._pointer_store.get_pointer(
                    tenant_id=tenant_id,
                    task_class=task_class,
                    artifact_type=artifact_type,
                )
                target_version_id = pointer.previous_version_id if pointer is not None else None
            self._mutation_store.begin_activation(
                ActivationOperation(
                    operation_id=operation_id,
                    kind=ActivationOperationKind.ROLLBACK,
                    tenant_id=tenant_id,
                    task_class=task_class,
                    artifact_type=artifact_type,
                    target_version_id=target_version_id,
                    expected_active_version_id=expected_active_version_id,
                )
            )
        swapped = self._mutation_store.commit_rollback(
            tenant_id=tenant_id,
            task_class=task_class,
            artifact_type=artifact_type,
            expected_active_version_id=expected_active_version_id,
            operation_id=operation_id,
        )
        return RollbackProfileResult(
            tenant_id=tenant_id,
            task_class=task_class,
            restored_version_id=swapped.active_version_id,
            artifact_type=artifact_type,
            rolled_back_version_id=swapped.previous_version_id,
        )

    def get_activation(self, operation_id: str) -> ActivationOperation | None:
        """Recorded activation operation, or ``None`` (callers derive replay parameters from it)."""
        return self._mutation_store.get_activation(operation_id)

    def _replay_committed_apply(
        self,
        operation_id: str | None,
        *,
        tenant_id: str,
        task_class: str,
        version_id: str,
        expected_active_version_id: str | None,
    ) -> ApplyProfileResult | None:
        """A committed operation replays its recorded result before any promotion or evidence check."""
        if operation_id is None:
            return None
        existing = self._mutation_store.get_activation(operation_id)
        if existing is None or existing.state != ActivationOperationState.COMMITTED:
            return None
        self._mutation_store.begin_activation(
            ActivationOperation(
                operation_id=operation_id,
                kind=ActivationOperationKind.APPLY,
                tenant_id=tenant_id,
                task_class=task_class,
                artifact_type=existing.artifact_type,
                target_version_id=version_id,
                expected_active_version_id=expected_active_version_id,
            )
        )
        swapped = self._mutation_store.commit_apply(
            tenant_id=tenant_id,
            task_class=task_class,
            artifact_type=existing.artifact_type,
            target_version_id=version_id,
            expected_active_version_id=expected_active_version_id,
            operation_id=operation_id,
        )
        return ApplyProfileResult(
            tenant_id=tenant_id,
            task_class=task_class,
            applied_version_id=swapped.active_version_id,
            artifact_type=existing.artifact_type,
            previous_version_id=swapped.previous_version_id,
        )

    def reconcile_activations(self) -> list[ActivationReconciliation]:
        """Restart reconciliation: resolve activations left pending by a crash to one consistent version."""
        return self._mutation_store.reconcile_activations()

    def _require_scoped_version(
        self,
        version_id: str,
        *,
        tenant_id: str,
        task_class: str,
        artifact_type: ProfileArtifactType | None = None,
    ) -> ProfileVersionRecord:
        record = self._profile_store.get(version_id)
        if record is None:
            raise ValueError(f"Unknown profile version: {version_id}")
        if record.tenant_id != tenant_id:
            raise ValueError(f"Profile version tenant mismatch: expected {tenant_id!r}, got {record.tenant_id!r}")
        if record.task_class != task_class:
            raise ValueError(f"Profile version task_class mismatch: expected {task_class!r}, got {record.task_class!r}")
        if artifact_type is not None and record.artifact_type != artifact_type:
            raise ValueError(
                "Profile version artifact_type mismatch: "
                f"expected {artifact_type.value!r}, got {record.artifact_type.value!r}"
            )
        return record

    def _validate_apply_promotion_authority(
        self,
        package: AdaptationProposalPackage,
        *,
        tenant_id: str,
        task_class: str,
        version_id: str,
    ) -> ProfileVersionRecord:
        if not gates_actually_passed(package):
            raise ValueError("Cannot apply a proposal that failed governance gates")
        require_issued_package(package, tenant_id=tenant_id, task_class=task_class, ledger=self._issued_ledger)
        draft = package.candidate.profile_draft
        if draft is None:
            raise ValueError("Apply requires a ProfileVersionDraft")
        if version_id != draft.version_id:
            raise ValueError(f"Apply version_id mismatch: package authorizes {draft.version_id!r}, got {version_id!r}")
        record = self._require_scoped_version(
            version_id,
            tenant_id=tenant_id,
            task_class=task_class,
            artifact_type=draft.artifact_type,
        )
        if record.created_by != package.proposal_id:
            raise ValueError(
                "Profile version lineage mismatch: "
                f"created_by {record.created_by!r} != proposal {package.proposal_id!r}"
            )
        return record

    def _require_evidence(
        self,
        version_id: str,
        *,
        source: ProfileVersionStatus,
        target: ProfileVersionStatus,
    ) -> None:
        """Refuse unless AHI holds a complete evidence bundle for this version and stage."""
        if self._evidence_store is None:
            raise ValueError("Promotion evidence refused: no evidence store is configured")
        bundle = self._evidence_store.get_bundle(version_id, target_status=target)
        if bundle is None or bundle.version_id != version_id:
            raise ValueError(f"Promotion evidence refused: no evidence bundle for {version_id!r} -> {target.value}")
        decision = evaluate_profile_promotion(
            bundle.model_copy(update={"source_status": source, "target_status": target}),
            resolver=self._evidence_resolver,
        )
        if not decision.approved:
            raise ValueError("Promotion evidence refused: " + "; ".join(decision.reasons))
