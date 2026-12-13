# © Artur Czarnecki. All rights reserved.

"""AHI promotion authority: one scope-bound decision for proposal, gates, approval, tenant and version.

AHS-XP-04 (AHI-PROMOTION-AUTHORITY-INTEGRITY). The decision is the single value an apply
needs; it is issued by AHI-owned code and re-verified at mutation time.

ADAS-facing port (consumed by AHS-W6-01, not implemented here):
``AdaptationExecutor.decide_promotion(...)`` returns a ``PromotionDecision`` or raises; the
caller passes it back to ``AdaptationExecutor.apply(..., decision=...)``. A caller cannot
construct authority: ``passed_all_gates`` on a package is cross-checked against the gate
results, a package changed after the decision is refused (digest), and a human decision
that is required but not recorded (or has no approval store) fails closed.
"""

from __future__ import annotations

import hashlib

from pydantic import BaseModel, ConfigDict

from intergrax.runtime.adaptive.adaptation_models import AdaptationProposalPackage
from intergrax.runtime.adaptive.contracts import ProfileArtifactType
from intergrax.runtime.adaptive.policy_learning_approval import (
    PolicyLearningApprovalRequiredError,
    PolicyLearningApprovalStore,
)
from intergrax.runtime.architecture.adaptive_governance import AdaptiveLoopKind


class PromotionDecision(BaseModel):
    """Frozen decision binding proposal, gates, approval, tenant, task class and exact version."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    proposal_id: str
    package_digest: str
    tenant_id: str
    task_class: str
    artifact_type: ProfileArtifactType
    version_id: str
    gates_passed: bool
    human_decision_required: bool
    human_decision_recorded: bool


def package_digest(package: AdaptationProposalPackage) -> str:
    return hashlib.sha256(package.model_dump_json().encode("utf-8")).hexdigest()


def gates_actually_passed(package: AdaptationProposalPackage) -> bool:
    """Recompute the gate verdict from the gate results; the stored flag alone is never trusted."""
    recomputed = package.envelope_gate.passed and package.capability_gate_passed and package.golden_scenario_gate_passed
    return bool(package.passed_all_gates and recomputed)


def human_decision_required(package: AdaptationProposalPackage) -> bool:
    envelope = package.candidate.proposal.envelope
    return envelope.requires_human_approval or envelope.kind == AdaptiveLoopKind.POLICY_LEARNING


def _require_human_decision(
    package: AdaptationProposalPackage,
    *,
    tenant_id: str,
    approval_store: PolicyLearningApprovalStore | None,
) -> bool:
    """Return True when a required human decision is recorded; raise when it is required and absent."""
    if not human_decision_required(package):
        return False
    if approval_store is None or not approval_store.is_approved(package.proposal_id, tenant_id=tenant_id):
        raise PolicyLearningApprovalRequiredError(
            f"Proposal '{package.proposal_id}' requires a recorded human decision before apply"
        )
    return True


def issue_promotion_decision(
    package: AdaptationProposalPackage,
    *,
    tenant_id: str,
    task_class: str,
    artifact_type: ProfileArtifactType,
    version_id: str,
    approval_store: PolicyLearningApprovalStore | None,
) -> PromotionDecision:
    if not gates_actually_passed(package):
        raise ValueError("Cannot apply a proposal that failed governance gates")
    recorded = _require_human_decision(package, tenant_id=tenant_id, approval_store=approval_store)
    return PromotionDecision(
        proposal_id=package.proposal_id,
        package_digest=package_digest(package),
        tenant_id=tenant_id,
        task_class=task_class,
        artifact_type=artifact_type,
        version_id=version_id,
        gates_passed=True,
        human_decision_required=human_decision_required(package),
        human_decision_recorded=recorded,
    )


def verify_promotion_decision(
    decision: PromotionDecision,
    package: AdaptationProposalPackage,
    *,
    tenant_id: str,
    task_class: str,
    artifact_type: ProfileArtifactType,
    version_id: str,
    approval_store: PolicyLearningApprovalStore | None,
) -> None:
    """Refuse unless the decision still matches the package, the scope and the exact version."""
    if not decision.gates_passed or not gates_actually_passed(package):
        raise ValueError("Cannot apply a proposal that failed governance gates")
    if decision.proposal_id != package.proposal_id or decision.package_digest != package_digest(package):
        raise ValueError("Promotion decision does not match the proposal package")
    if decision.tenant_id != tenant_id:
        raise ValueError(f"Promotion decision tenant mismatch: decided {decision.tenant_id!r}, got {tenant_id!r}")
    if decision.task_class != task_class:
        raise ValueError(f"Promotion decision task_class mismatch: decided {decision.task_class!r}, got {task_class!r}")
    if decision.artifact_type != artifact_type:
        raise ValueError("Promotion decision artifact_type mismatch")
    if decision.version_id != version_id:
        raise ValueError(f"Promotion decision version mismatch: decided {decision.version_id!r}, got {version_id!r}")
    _require_human_decision(package, tenant_id=tenant_id, approval_store=approval_store)
