# © Artur Czarnecki. All rights reserved.

"""Test doubles for the AHI promotion path: an issuance ledger and a complete evidence store."""

from __future__ import annotations

from intergrax.runtime.adaptive.adaptation_models import AdaptationProposalPackage
from intergrax.runtime.adaptive.contracts import ProfileVersionStatus
from intergrax.runtime.adaptive.profile_promotion import ProfilePromotionEvidenceBundle


class RegisteringLedger:
    """Ledger of the packages a test factory 'issued'; stands in for the governance pipeline."""

    def __init__(self) -> None:
        self._packages: dict[str, AdaptationProposalPackage] = {}

    def register(self, package: AdaptationProposalPackage) -> AdaptationProposalPackage:
        self._packages[package.proposal_id] = package
        return package

    def get_issued(self, proposal_id: str, *, tenant_id: str, task_class: str) -> AdaptationProposalPackage | None:
        return self._packages.get(proposal_id)


class CompleteEvidenceStore:
    """Evidence store holding a complete bundle for every version and stage."""

    def get_bundle(
        self,
        version_id: str,
        *,
        target_status: ProfileVersionStatus,
    ) -> ProfilePromotionEvidenceBundle | None:
        return ProfilePromotionEvidenceBundle(
            version_id=version_id,
            source_status=ProfileVersionStatus.DRAFT,
            target_status=target_status,
            evaluation_report_refs=["eval/report.json"],
            rollback_plan_ref="ref/rollback",
            change_ticket_ref="ref/ticket",
            security_adversarial_ref="ref/security",
            shadow_evaluation_ref="ref/shadow",
            canary_evaluation_ref="ref/canary",
        )


LEDGER = RegisteringLedger()
EVIDENCE = CompleteEvidenceStore()
