# © Artur Czarnecki. All rights reserved.

"""AHS-W6-01/02: the AHI candidate authority re-checks evidence and the durable approval itself."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from intergrax.runtime.adaptive.contracts import ProfileArtifactType, ProfileVersionStatus
from intergrax.runtime.adaptive.profile_mutation_store import InMemoryAdaptiveProfileMutationStore
from intergrax.runtime.adaptive.profile_pointer_store import InMemoryProfileActivePointerStore
from intergrax.runtime.adaptive.profile_promotion import (
    ProfilePromotionEvidenceBundle,
    ProfilePromotionStage,
)
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore
from intergrax.runtime.adaptive.promotion_authority import (
    AhiCandidatePromotionAuthority,
    CandidatePromotionSubmission,
    PromotionAuthorityRefusedError,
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
