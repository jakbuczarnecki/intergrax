# © Artur Czarnecki. All rights reserved.

"""LAB composition of ADAS promotion, activation, verification and rollback (AHS-W6-01 to W6-05).

One function wires the existing owners over durable stores: the AHI authority, the Governance
durable stage approvals, the operation journal, the registration store and the verification loop.
It only builds; nothing is promoted or activated until a caller asks with its own identity. It
refuses outside the isolated LAB environment (W6-03).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from intergrax.contracts.agent_run import RequestIdentity
from intergrax.memory.contracts.experience_consent import (
    ExperienceEnvironment,
    experience_environment_from_env,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_bridge import AgentCandidatePromotionBridge
from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import (
    PromotionApprovalError,
    PromotionConflictError,
    PromotionEvidencePort,
    PromotionOperation,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_journal import SQLitePromotionOperationJournal
from intergrax.runtime.adaptive.agent_design_search.promotion_owner_adapters import OwnerPromotionEvidence
from intergrax.runtime.adaptive.agent_design_search.promotion_registration import SQLiteAgentRegistrationStore
from intergrax.runtime.adaptive.agent_design_search.promotion_rollback_monitor import AdasActivationVerifier
from intergrax.runtime.adaptive.agent_design_search.promotion_shadow import (
    AdasShadowEvidence,
    AdasShadowExecution,
    AdasShadowSettings,
)
from intergrax.runtime.adaptive.agent_design_search.sqlite_archive import SQLiteAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.stage_lifecycle import AdasStageEventSink
from intergrax.runtime.adaptive.control_plane_governance import AhiTenantScopeResolver
from intergrax.runtime.adaptive.profile_mutation_store import SQLiteAdaptiveProfileMutationStore
from intergrax.runtime.adaptive.profile_pointer_store import SQLiteProfileActivePointerStore
from intergrax.runtime.adaptive.profile_version_store import SQLiteProfileVersionStore
from intergrax.runtime.adaptive.signal_store import SQLiteSignalStore
from intergrax.runtime.adaptive.verification_loop import VerificationLoop
from intergrax.runtime.adaptive.verification_models import VerificationContext, VerificationResult
from intergrax.runtime.governance.control_plane_mutation_authorization import (
    ControlPlaneMutationAuthorizationBoundary,
)
from intergrax.runtime.governance.sqlite_stage_approval_store import SQLiteStageApprovalStore


class AdasPromotionCompositionError(ValueError):
    """The promotion composition was refused; nothing was built."""


@dataclass(frozen=True, slots=True)
class AdasPromotionStores:
    """Durable state of the promotion path; there is no in-memory or default location."""

    archive: SQLiteAgentDesignArchive
    profile_versions: SQLiteProfileVersionStore
    active_pointers: SQLiteProfileActivePointerStore
    profile_mutations: SQLiteAdaptiveProfileMutationStore
    signals: SQLiteSignalStore
    journal_path: Path
    registrations_path: Path
    stage_approvals_path: Path

    def __post_init__(self) -> None:
        required = (
            ("archive", SQLiteAgentDesignArchive),
            ("profile_versions", SQLiteProfileVersionStore),
            ("active_pointers", SQLiteProfileActivePointerStore),
            ("profile_mutations", SQLiteAdaptiveProfileMutationStore),
            ("signals", SQLiteSignalStore),
        )
        for name, durable in required:
            if not isinstance(getattr(self, name), durable):
                raise AdasPromotionCompositionError(f"{name} must be a durable {durable.__name__}")
        for name in ("journal_path", "registrations_path", "stage_approvals_path"):
            if str(getattr(self, name)).strip() in ("", ".", ":memory:"):
                raise AdasPromotionCompositionError(f"{name} must be an explicit database file")


@dataclass(frozen=True, slots=True)
class ResumedVerification:
    """One activation continued after a restart; ``refusal`` says why it has no result."""

    activation: PromotionOperation
    result: VerificationResult | None
    refusal: str | None = None


@dataclass(frozen=True, slots=True)
class AdasPromotionComposition:
    bridge: AgentCandidatePromotionBridge
    verifier: AdasActivationVerifier
    stage_approvals: SQLiteStageApprovalStore
    """The Governance store approvals are recorded in; pass it to the host as ``stage_approvals``."""
    shadow: AdasShadowExecution | None = None
    """Runs committed SHADOW allocations; present when the composition was given shadow settings."""

    def resume_verifications(
        self,
        principal: RequestIdentity,
        *,
        tenant_id: str,
        workspace_id: str,
        context: VerificationContext,
        now: datetime | None = None,
    ) -> tuple[ResumedVerification, ...]:
        """Verify every activation of the scope that has no recorded result.

        Each continues under the authority reference recorded with it; nothing new is approved or
        promoted. An activation that can no longer be verified is reported and blocks no other. A
        ``pending`` result is not recorded, so a later call returns that activation again.
        """
        if principal.tenant_id != tenant_id:
            raise PromotionApprovalError("the principal belongs to another tenant")
        scope = {"tenant_id": tenant_id, "workspace_id": workspace_id}
        resumed: list[ResumedVerification] = []
        for pending in self.bridge.journal.unverified_activations(**scope):
            activation = self.bridge.reconcile_activation(pending.operation_id, **scope)
            if activation is None:
                continue
            try:
                result = self.verifier.verify(
                    principal,
                    **scope,
                    activation_operation_id=activation.operation_id,
                    context=context,
                    now=now,
                )
            except (PromotionApprovalError, PromotionConflictError) as error:
                resumed.append(ResumedVerification(activation, None, str(error)))
                continue
            resumed.append(ResumedVerification(activation, result))
        return tuple(resumed)


def _utc_now() -> datetime:
    return datetime.now(UTC)


def compose_lab_adas_promotion(
    *,
    stores: AdasPromotionStores,
    control_plane: ControlPlaneMutationAuthorizationBoundary,
    tenant_resolver: AhiTenantScopeResolver,
    events: AdasStageEventSink,
    evidence: PromotionEvidencePort | None = None,
    shadow: AdasShadowSettings | None = None,
    rollback_window: timedelta,
    application_id: str = "adas",
    clock: Callable[[], datetime] = _utc_now,
    environment: Callable[[], ExperienceEnvironment] = experience_environment_from_env,
) -> AdasPromotionComposition:
    """Build the promotion path for the isolated LAB; refused anywhere else.

    Evidence comes from exactly one source: the given port, or the shadow execution built from ``shadow``.
    """
    if environment() is not ExperienceEnvironment.LAB:
        raise AdasPromotionCompositionError("ADAS promotion is composed only in the isolated LAB environment")
    if rollback_window <= timedelta(0):
        raise AdasPromotionCompositionError("rollback_window must be positive")
    if (evidence is None) == (shadow is None):
        raise AdasPromotionCompositionError("pass exactly one of evidence or shadow")
    journal = SQLitePromotionOperationJournal(stores.journal_path)
    if shadow is not None:
        owned = AdasShadowEvidence(archive=stores.archive, journal=journal)
        evidence = OwnerPromotionEvidence(evaluation=owned, execution=owned)
    assert evidence is not None  # exactly one source was given
    approvals = SQLiteStageApprovalStore(str(stores.stage_approvals_path))
    bridge = AgentCandidatePromotionBridge(
        archive=stores.archive,
        profile_store=stores.profile_versions,
        pointer_store=stores.active_pointers,
        mutation_store=stores.profile_mutations,
        journal=journal,
        control_plane=control_plane,
        tenant_resolver=tenant_resolver,
        registrations=SQLiteAgentRegistrationStore(stores.registrations_path),
        events=events,
        approvals=approvals,
        evidence=evidence,
        clock=clock,
        application_id=application_id,
    )
    verifier = AdasActivationVerifier(
        bridge=bridge,
        loop=VerificationLoop(signal_store=stores.signals, profile_store=stores.profile_versions),
        rollback_window=rollback_window,
    )
    execution = None if shadow is None else AdasShadowExecution(bridge=bridge, settings=shadow, environment=environment)
    return AdasPromotionComposition(bridge=bridge, verifier=verifier, stage_approvals=approvals, shadow=execution)


__all__ = [
    "AdasPromotionComposition",
    "AdasPromotionCompositionError",
    "AdasPromotionStores",
    "ResumedVerification",
    "compose_lab_adas_promotion",
]
