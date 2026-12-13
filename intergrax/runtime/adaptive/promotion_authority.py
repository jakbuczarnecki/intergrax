# © Artur Czarnecki. All rights reserved.

"""AHI promotion authority: one scope-bound decision for proposal, gates, approval, tenant and version.

AHS-XP-04 (AHI-PROMOTION-AUTHORITY-INTEGRITY). The decision is the single value an apply
needs; it is issued by AHI-owned code and re-verified at mutation time.

ADAS-facing port (consumed by AHS-W6-01, not implemented here):
``AdaptationExecutor.decide_promotion(...)`` returns a ``PromotionDecision`` or raises; the
caller passes it back to ``AdaptationExecutor.apply(..., decision=...)``. A caller cannot
construct authority: the envelope gate is re-evaluated, ``passed_all_gates`` is cross-checked
against the gate results (the gate flags default to not passed), and the package must equal the
package AHI itself issued and recorded (``IssuedPackageLedger``), so a self-built consistent
package is refused. A package changed after the decision is refused (digest), and a human
decision that is required but not recorded (or has no approval store) fails closed.
"""

from __future__ import annotations

import hashlib
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from intergrax.runtime.adaptive.adaptation_models import AdaptationProposalPackage
from intergrax.runtime.adaptive.contracts import ProfileArtifactType
from intergrax.runtime.adaptive.policy_learning_approval import (
    PolicyLearningApprovalRequiredError,
    PolicyLearningApprovalStore,
)
from intergrax.runtime.adaptive.proposal_store import ProposalStore
from intergrax.runtime.architecture.adaptive_governance import AdaptiveLoopKind, evaluate_bounded_adaptive_loop

_LEDGER_SCAN_LIMIT = 1_000_000


class IssuedPackageLedger(Protocol):
    """AHI-owned record of the packages the governance pipeline issued."""

    def get_issued(self, proposal_id: str, *, tenant_id: str, task_class: str) -> AdaptationProposalPackage | None: ...


class ProposalStoreIssuedLedger:
    """Ledger view over the proposal run store the adaptation engine appends to."""

    def __init__(self, proposal_store: ProposalStore) -> None:
        self._store = proposal_store

    def get_issued(self, proposal_id: str, *, tenant_id: str, task_class: str) -> AdaptationProposalPackage | None:
        found: AdaptationProposalPackage | None = None
        for run in self._store.list_runs(tenant_id=tenant_id, limit=_LEDGER_SCAN_LIMIT):
            if run.task_class != task_class:
                continue
            for package in run.packages:
                if package.proposal_id == proposal_id:
                    found = package
        return found


def require_issued_package(
    package: AdaptationProposalPackage,
    *,
    tenant_id: str,
    task_class: str,
    ledger: IssuedPackageLedger | None,
) -> None:
    """Refuse a package that AHI did not issue for this tenant and task class (or that differs from it)."""
    if ledger is None:
        raise ValueError("Cannot verify proposal gates: no issued-package ledger is configured")
    issued = ledger.get_issued(package.proposal_id, tenant_id=tenant_id, task_class=task_class)
    if issued is None:
        raise ValueError(f"Proposal '{package.proposal_id}' was not issued by the governance pipeline")
    if package_digest(issued) != package_digest(package):
        raise ValueError(f"Proposal '{package.proposal_id}' differs from the package issued by governance")
    if not gates_actually_passed(issued):
        raise ValueError("Cannot apply a proposal that failed governance gates")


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
    """Recompute the gate verdict; the envelope gate is re-evaluated, the stored flag alone is never trusted."""
    envelope_passed = evaluate_bounded_adaptive_loop(package.candidate.proposal).passed
    recomputed = (
        envelope_passed
        and package.envelope_gate.passed
        and package.capability_gate_passed
        and package.golden_scenario_gate_passed
    )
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


def require_issued_proposal(
    proposal_id: str,
    *,
    tenant_id: str,
    task_class: str,
    ledger: IssuedPackageLedger | None,
) -> AdaptationProposalPackage:
    """Return the package AHI issued for this scope, or refuse (used where no package is passed)."""
    if ledger is None:
        raise ValueError("Cannot verify proposal gates: no issued-package ledger is configured")
    issued = ledger.get_issued(proposal_id, tenant_id=tenant_id, task_class=task_class)
    if issued is None:
        raise ValueError(f"Proposal '{proposal_id}' was not issued by the governance pipeline")
    if not gates_actually_passed(issued):
        raise ValueError("Cannot promote a proposal that failed governance gates")
    return issued
