# © Artur Czarnecki. All rights reserved.

"""Profile promotion evidence and evaluator (Phase W-ADAPT-3.5)."""

from __future__ import annotations

from enum import StrEnum
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from intergrax.runtime.adaptive.contracts import ProfileVersionStatus
from intergrax.runtime.adaptive.profile_lifecycle import validate_profile_transition


class ProfilePromotionStage(StrEnum):
    """Promotion stage a request targets (AHS-XP-05)."""

    SHADOW = "shadow"
    CANARY = "canary"
    PRODUCTION = "production"


class ProfileEvidenceItem(StrEnum):
    """Mandatory evidence items of a profile promotion request."""

    EVALUATION_REPORT = "evaluation_report"
    ROLLBACK_PLAN = "rollback_plan"
    CHANGE_TICKET = "change_ticket"
    SECURITY_ADVERSARIAL = "security_adversarial"
    SHADOW_EVALUATION = "shadow_evaluation"
    CANARY_EVALUATION = "canary_evaluation"


_BASE_EVIDENCE = (
    ProfileEvidenceItem.EVALUATION_REPORT,
    ProfileEvidenceItem.ROLLBACK_PLAN,
    ProfileEvidenceItem.CHANGE_TICKET,
    ProfileEvidenceItem.SECURITY_ADVERSARIAL,
)

# Per-stage mandatory evidence; consumed by AHS-W6-02 through mandatory_evidence_for_stage.
_MANDATORY_EVIDENCE: dict[ProfilePromotionStage, tuple[ProfileEvidenceItem, ...]] = {
    ProfilePromotionStage.SHADOW: _BASE_EVIDENCE,
    ProfilePromotionStage.CANARY: (*_BASE_EVIDENCE, ProfileEvidenceItem.SHADOW_EVALUATION),
    ProfilePromotionStage.PRODUCTION: (
        *_BASE_EVIDENCE,
        ProfileEvidenceItem.SHADOW_EVALUATION,
        ProfileEvidenceItem.CANARY_EVALUATION,
    ),
}

_STAGE_OF_TARGET = {
    ProfileVersionStatus.SHADOW: ProfilePromotionStage.SHADOW,
    ProfileVersionStatus.CANARY: ProfilePromotionStage.CANARY,
    ProfileVersionStatus.ACTIVE: ProfilePromotionStage.PRODUCTION,
}

_MISSING_REASON = {
    ProfileEvidenceItem.EVALUATION_REPORT: "Missing evaluation report evidence",
    ProfileEvidenceItem.ROLLBACK_PLAN: "Missing rollback plan reference",
    ProfileEvidenceItem.CHANGE_TICKET: "Missing change ticket reference",
    ProfileEvidenceItem.SECURITY_ADVERSARIAL: "Missing security adversarial evidence",
    ProfileEvidenceItem.SHADOW_EVALUATION: "Missing shadow evaluation evidence",
    ProfileEvidenceItem.CANARY_EVALUATION: "Missing canary evaluation evidence",
}


def mandatory_evidence_for_stage(stage: ProfilePromotionStage) -> tuple[ProfileEvidenceItem, ...]:
    """Return the mandatory evidence items of a promotion stage."""
    return _MANDATORY_EVIDENCE[stage]


_ATTESTED_ITEMS = frozenset(
    {
        ProfileEvidenceItem.SECURITY_ADVERSARIAL,
        ProfileEvidenceItem.SHADOW_EVALUATION,
        ProfileEvidenceItem.CANARY_EVALUATION,
    }
)


def attested_evidence_for_stage(stage: ProfilePromotionStage) -> tuple[ProfileEvidenceItem, ...]:
    """Return the mandatory items of a stage that evaluation owners attest (AHS-W6-02 port)."""
    return tuple(item for item in _MANDATORY_EVIDENCE[stage] if item in _ATTESTED_ITEMS)


class ProfilePromotionEvidenceBundle(BaseModel):
    """Evidence bundle for profile version promotion (mirrors agent_promotion pattern)."""

    model_config = ConfigDict(extra="forbid")

    version_id: str
    source_status: ProfileVersionStatus
    target_status: ProfileVersionStatus
    evaluation_report_refs: list[str] = Field(default_factory=list)
    rollback_plan_ref: str = ""
    change_ticket_ref: str = ""
    security_adversarial_ref: str = ""
    shadow_evaluation_ref: str = ""
    canary_evaluation_ref: str = ""

    def present_items(self) -> frozenset[ProfileEvidenceItem]:
        """Evidence items carrying a non-blank reference."""
        singles = {
            ProfileEvidenceItem.ROLLBACK_PLAN: self.rollback_plan_ref,
            ProfileEvidenceItem.CHANGE_TICKET: self.change_ticket_ref,
            ProfileEvidenceItem.SECURITY_ADVERSARIAL: self.security_adversarial_ref,
            ProfileEvidenceItem.SHADOW_EVALUATION: self.shadow_evaluation_ref,
            ProfileEvidenceItem.CANARY_EVALUATION: self.canary_evaluation_ref,
        }
        present = {item for item, ref in singles.items() if ref.strip()}
        if any(ref.strip() for ref in self.evaluation_report_refs):
            present.add(ProfileEvidenceItem.EVALUATION_REPORT)
        return frozenset(present)

    def references(self) -> dict[ProfileEvidenceItem, list[str]]:
        """Non-blank references per evidence item (input of reference resolution)."""
        singles = {
            ProfileEvidenceItem.ROLLBACK_PLAN: self.rollback_plan_ref,
            ProfileEvidenceItem.CHANGE_TICKET: self.change_ticket_ref,
            ProfileEvidenceItem.SECURITY_ADVERSARIAL: self.security_adversarial_ref,
            ProfileEvidenceItem.SHADOW_EVALUATION: self.shadow_evaluation_ref,
            ProfileEvidenceItem.CANARY_EVALUATION: self.canary_evaluation_ref,
        }
        refs = {item: [ref] for item, ref in singles.items() if ref.strip()}
        reports = [ref for ref in self.evaluation_report_refs if ref.strip()]
        if reports:
            refs[ProfileEvidenceItem.EVALUATION_REPORT] = reports
        return refs


class ProfileEvidenceReferenceResolver(Protocol):
    """Resolves one evidence reference against the store that owns it.

    No store-backed resolver is shipped yet (residual limit, AHS-XP-05 record): the owning
    stores for rollback plan, change ticket and security evidence are outside AHI.
    """

    def resolves(self, item: ProfileEvidenceItem, reference: str) -> bool: ...


class ProfileEvidenceStore(Protocol):
    """AHI-owned store of the evidence bundle recorded for a version and target status."""

    def get_bundle(
        self,
        version_id: str,
        *,
        target_status: ProfileVersionStatus,
    ) -> ProfilePromotionEvidenceBundle | None: ...


class InMemoryProfileEvidenceStore:
    def __init__(self) -> None:
        self._bundles: dict[tuple[str, ProfileVersionStatus], ProfilePromotionEvidenceBundle] = {}

    def put(self, bundle: ProfilePromotionEvidenceBundle) -> None:
        self._bundles[(bundle.version_id, bundle.target_status)] = bundle

    def get_bundle(
        self,
        version_id: str,
        *,
        target_status: ProfileVersionStatus,
    ) -> ProfilePromotionEvidenceBundle | None:
        return self._bundles.get((version_id, target_status))


class ProfilePromotionDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    approved: bool
    reasons: list[str] = Field(default_factory=list)


def evaluate_profile_promotion(
    bundle: ProfilePromotionEvidenceBundle,
    *,
    resolver: ProfileEvidenceReferenceResolver | None = None,
) -> ProfilePromotionDecision:
    reasons: list[str] = []
    try:
        validate_profile_transition(
            current=bundle.source_status,
            target=bundle.target_status,
        )
    except ValueError as exc:
        reasons.append(str(exc))
    stage = _STAGE_OF_TARGET.get(bundle.target_status)
    required = _MANDATORY_EVIDENCE[stage] if stage is not None else _BASE_EVIDENCE
    present = bundle.present_items()
    reasons.extend(_MISSING_REASON[item] for item in required if item not in present)
    if resolver is not None:
        for item, refs in bundle.references().items():
            if item in required and not all(resolver.resolves(item, ref) for ref in refs):
                reasons.append(f"Unresolved {item.value} reference")
    return ProfilePromotionDecision(approved=not reasons, reasons=reasons)
