# © Artur Czarnecki. All rights reserved.

"""Tier-3 adaptive profile wiring (Phase W-ADAPT-4.2)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from intergrax.applications.contracts.environment_profile import (
    AdaptiveProfile,
    ApplicationEnvironmentProfile,
)
from intergrax.runtime.adaptive.adaptation_executor import AdaptationExecutor
from intergrax.runtime.adaptive.policy_learning_approval import (
    InMemoryPolicyLearningApprovalStore,
    PolicyLearningApprovalStore,
)
from intergrax.runtime.adaptive.profile_lifecycle import ProfileVersionLifecycleManager
from intergrax.runtime.adaptive.profile_mutation_store import SQLiteAdaptiveProfileMutationStore
from intergrax.runtime.adaptive.profile_pointer_store import (
    ProfileActivePointerStore,
    SQLiteProfileActivePointerStore,
)
from intergrax.runtime.adaptive.profile_promotion import (
    InMemoryProfileEvidenceStore,
    ProfileEvidenceStore,
)
from intergrax.runtime.adaptive.profile_resolution import CanaryAuthorizationPort
from intergrax.runtime.adaptive.profile_version_store import (
    ProfileVersionStore,
    SQLiteProfileVersionStore,
)
from intergrax.runtime.adaptive.promotion_authority import (
    AhiCandidatePromotionAuthority,
    ProposalStoreIssuedLedger,
)
from intergrax.runtime.adaptive.proposal_store import SQLiteProposalStore
from intergrax.runtime.adaptive.signal_collector import SignalCollector
from intergrax.runtime.adaptive.signal_store import SQLiteSignalStore, default_signal_store_path
from intergrax.runtime.architecture.runtime_governance_bridge import RuntimeArchitectureGovernanceBridge
from intergrax.runtime.governance.contracts.stage_approval import StageApprovalLookupPort

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ApplicationAdaptiveWiring:
    """Resolved adaptive harness artifacts for a Tier-3 host."""

    profile: AdaptiveProfile
    profile_version_store: ProfileVersionStore | None
    pointer_store: ProfileActivePointerStore | None
    lifecycle_manager: ProfileVersionLifecycleManager | None
    adaptation_executor: AdaptationExecutor | None
    signal_collector: SignalCollector | None
    governance_bridge: RuntimeArchitectureGovernanceBridge | None
    approval_store: PolicyLearningApprovalStore | None
    domain_fragments: dict[str, Any]
    evidence_store: ProfileEvidenceStore | None = None
    canary_authorization: CanaryAuthorizationPort | None = None
    """Without it a design candidate canary gets no host traffic."""


def wire_adaptive_profile(
    env: ApplicationEnvironmentProfile,
    *,
    evaluation_governance_bridge: RuntimeArchitectureGovernanceBridge | None = None,
    tenant_id: str,
    stage_approvals: StageApprovalLookupPort | None = None,
) -> ApplicationAdaptiveWiring:
    """Materialize adaptive stores, executor, and signal collector from environment profile.

    ``stage_approvals`` is the Governance durable approval lookup owned by the composition root;
    without it the candidate canary path stays closed.
    """
    from intergrax.applications._shared.adaptive_feature_flag_gate import (
        resolve_effective_adaptive_profile,
    )

    profile = resolve_effective_adaptive_profile(
        env.adaptive_profile,
        integration_profile=env.integration_profile,
        tenant_id=tenant_id,
    )
    if not profile.enabled:
        return ApplicationAdaptiveWiring(
            profile=profile,
            profile_version_store=None,
            pointer_store=None,
            lifecycle_manager=None,
            adaptation_executor=None,
            signal_collector=None,
            governance_bridge=evaluation_governance_bridge,
            approval_store=None,
            domain_fragments={"adaptive_enabled": False, "adaptive_mode": profile.mode},
        )

    if not tenant_id.strip():
        raise ValueError("tenant_id must be non-empty")

    version_store = SQLiteProfileVersionStore(db_path=profile.adaptive_profile_db_path)
    pointer_store = SQLiteProfileActivePointerStore(db_path=profile.adaptive_profile_db_path)
    mutation_store = SQLiteAdaptiveProfileMutationStore(db_path=profile.adaptive_profile_db_path)
    lifecycle_manager = ProfileVersionLifecycleManager(version_store)
    approval_store = InMemoryPolicyLearningApprovalStore()
    evidence_store = InMemoryProfileEvidenceStore()
    executor = AdaptationExecutor(
        profile_store=version_store,
        pointer_store=pointer_store,
        lifecycle_manager=lifecycle_manager,
        mutation_store=mutation_store,
        approval_store=approval_store,
        issued_ledger=ProposalStoreIssuedLedger(SQLiteProposalStore(db_path=profile.proposal_store_path)),
        evidence_store=evidence_store,
    )
    # Restart reconciliation: activations left pending by a crash resolve to one consistent version.
    for report in executor.reconcile_activations():
        if not report.consistent:
            _LOGGER.error(
                "AHI activation reconciliation found an inconsistent active version: %s",
                report.model_dump_json(),
            )

    signal_db_path = profile.signal_store_path or default_signal_store_path()
    signal_store = SQLiteSignalStore(db_path=signal_db_path)
    signal_collector = SignalCollector(signal_store, application_id=env.profile_id)

    governance_bridge = evaluation_governance_bridge or RuntimeArchitectureGovernanceBridge()

    canary_authorization = None
    if stage_approvals is not None:
        canary_authorization = AhiCandidatePromotionAuthority(
            profile_store=version_store,
            pointer_store=pointer_store,
            mutation_store=mutation_store,
            approvals=stage_approvals,
        )

    return ApplicationAdaptiveWiring(
        profile=profile,
        profile_version_store=version_store,
        pointer_store=pointer_store,
        lifecycle_manager=lifecycle_manager,
        adaptation_executor=executor,
        signal_collector=signal_collector,
        governance_bridge=governance_bridge,
        approval_store=approval_store,
        domain_fragments={
            "adaptive_enabled": True,
            "adaptive_mode": profile.mode,
            "enabled_loops": [loop.value for loop in profile.enabled_loops],
            "canary_traffic_percent": profile.canary_traffic_percent,
        },
        evidence_store=evidence_store,
        canary_authorization=canary_authorization,
    )
