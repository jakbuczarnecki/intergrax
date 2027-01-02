# © Artur Czarnecki. All rights reserved.

"""AHS-W6-01/02: the AHI candidate authority re-checks evidence and the durable approval itself."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from intergrax.runtime.adaptive.contracts import (
    ProfileArtifactType,
    ProfileVersionDraft,
    ProfileVersionStatus,
)
from intergrax.runtime.adaptive.profile_mutation_store import InMemoryAdaptiveProfileMutationStore
from intergrax.runtime.adaptive.profile_pointer_store import (
    InMemoryProfileActivePointerStore,
    ProfileActivePointer,
)
from intergrax.runtime.adaptive.profile_promotion import (
    ProfilePromotionEvidenceBundle,
    ProfilePromotionStage,
)
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore
from intergrax.runtime.adaptive.promotion_authority import (
    AhiCandidatePromotionAuthority,
    CandidatePromotionSubmission,
    PromotionAuthorityRefusedError,
    artifact_payload_digest,
    candidate_approval_scope,
)
from intergrax.runtime.governance.contracts.stage_approval import StageApproval, StageApprovalScope

pytestmark = pytest.mark.unit


class _Lookup:
    """A lookup that grants every scope, to isolate the authority's own checks."""

    def __init__(self, *, approver_id: str = "approver-a", requested_by: str = "operator-a") -> None:
        self.approver_id = approver_id
        self.requested_by = requested_by

    def verify(self, reference: str, scope: StageApprovalScope, *, now: datetime | None = None) -> StageApproval:
        granted = datetime.now(UTC)
        return StageApproval(
            scope=scope,
            approver_id=self.approver_id,
            requested_by=self.requested_by,
            granted_at=granted,
            expires_at=granted + timedelta(hours=1),
        )


def _submission(*, change_ticket_ref: str = "CHG-1") -> CandidatePromotionSubmission:
    return CandidatePromotionSubmission(
        submission_id="submission-1",
        stage=ProfilePromotionStage.SHADOW,
        tenant_id="t",
        workspace_id="w",
        task_class="tc",
        artifact_type=ProfileArtifactType.ORCHESTRATION,
        version_id="v1",
        baseline_version_id="v0",
        payload_digest="d" * 64,
        requested_by="operator-a",
        evidence=ProfilePromotionEvidenceBundle(
            version_id="v1",
            source_status=ProfileVersionStatus.DRAFT,
            target_status=ProfileVersionStatus.SHADOW,
            evaluation_report_refs=["report"],
            rollback_plan_ref="profile-version:v0",
            change_ticket_ref=change_ticket_ref,
            security_adversarial_ref="security",
        ),
    )


def _authority(approvals: object) -> AhiCandidatePromotionAuthority:
    versions = InMemoryProfileVersionStore()
    pointers = InMemoryProfileActivePointerStore()
    return AhiCandidatePromotionAuthority(
        profile_store=versions,
        pointer_store=pointers,
        mutation_store=InMemoryAdaptiveProfileMutationStore(version_store=versions, pointer_store=pointers),
        approvals=approvals,  # type: ignore[arg-type]
    )


def test_incomplete_evidence_is_refused_by_the_authority_despite_an_approval() -> None:
    with pytest.raises(PromotionAuthorityRefusedError):
        _authority(_Lookup()).verify(_submission(change_ticket_ref=""), approval_reference="r")


@pytest.mark.parametrize(
    "lookup",
    [_Lookup(approver_id=" OPERATOR-A "), _Lookup(approver_id="builder"), _Lookup(requested_by="someone-else")],
)
def test_self_approval_and_foreign_requester_are_refused(lookup: _Lookup) -> None:
    with pytest.raises(PromotionAuthorityRefusedError):
        _authority(lookup).verify(_submission(), approval_reference="r", requester_identities=("builder",))


def test_no_reference_and_no_store_are_refused() -> None:
    with pytest.raises(PromotionAuthorityRefusedError):
        _authority(_Lookup()).verify(_submission(), approval_reference="")
    with pytest.raises(PromotionAuthorityRefusedError):
        _authority(None).verify(_submission(), approval_reference="r")


def test_a_version_that_differs_from_the_submission_is_not_promoted() -> None:
    with pytest.raises(PromotionAuthorityRefusedError, match="differs"):
        _authority(_Lookup()).apply(_submission(), approval_reference="r")


def test_the_scope_changes_with_every_bound_field() -> None:
    base = candidate_approval_scope(_submission())
    other = _submission().model_copy(update={"payload_digest": "e" * 64})
    assert candidate_approval_scope(other).artifact_id != base.artifact_id


def test_production_is_not_applied_to_a_version_without_a_canary() -> None:
    authority = _authority(_Lookup())
    payload = {"merge_strategy": "concat"}
    authority.profile_store.create_from_draft(
        ProfileVersionDraft(
            version_id="v1",
            artifact_type=ProfileArtifactType.ORCHESTRATION,
            artifact_payload=payload,
            parent_version_id="v0",
            status=ProfileVersionStatus.SHADOW,
        ),
        tenant_id="t",
        task_class="tc",
    )
    scope = {"tenant_id": "t", "task_class": "tc", "artifact_type": ProfileArtifactType.ORCHESTRATION}
    pointers = authority.pointer_store
    assert isinstance(pointers, InMemoryProfileActivePointerStore)
    pointers.put_workspace_pointer(ProfileActivePointer(**scope, workspace_id="w", active_version_id="v0"))
    submission = _submission().model_copy(
        update={
            "stage": ProfilePromotionStage.PRODUCTION,
            "payload_digest": artifact_payload_digest(payload),
            "evidence": ProfilePromotionEvidenceBundle(
                version_id="v1",
                source_status=ProfileVersionStatus.CANARY,
                target_status=ProfileVersionStatus.ACTIVE,
                evaluation_report_refs=["report"],
                rollback_plan_ref="profile-version:v0",
                change_ticket_ref="CHG-1",
                security_adversarial_ref="security",
                shadow_evaluation_ref="shadow",
                canary_evaluation_ref="canary",
            ),
        }
    )

    with pytest.raises(PromotionAuthorityRefusedError, match="canary"):
        authority.apply(submission, approval_reference="r")

    pointer = authority.pointer_store.get_pointer(**scope, workspace_id="w")
    assert pointer is not None and pointer.active_version_id == "v0"
    record = authority.profile_store.get("v1")
    assert record is not None and record.status is ProfileVersionStatus.SHADOW
