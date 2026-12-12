# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Strict orchestration Governance Evidence composition (GR-10-R14)."""

from __future__ import annotations

from intergrax.contracts.execution_evidence.persistence_port import EvidencePersistencePort
from intergrax.contracts.governed_execution_governance_evidence import (
    GovernanceEvidencePersistencePort,
)
from intergrax.runtime.governance.governance_evidence_composition import (
    build_governance_evidence_recorder,
    build_runtime_event_governance_evidence_persistence,
)
from intergrax.runtime.governance.governance_evidence_recorder import GovernanceEvidenceRecorder


class OrchestrationGovernanceEvidenceCompositionError(RuntimeError):
    """Fail closed when strict orchestration omits mandatory Governance Evidence persistence."""


def build_orchestration_governance_evidence_recorder(
    *,
    governance_evidence_persistence: GovernanceEvidencePersistencePort,
) -> GovernanceEvidenceRecorder:
    """Wire pluginable GR-8 persistence behind the shared recorder (non-authoritative)."""
    if governance_evidence_persistence is None:
        raise OrchestrationGovernanceEvidenceCompositionError(
            "governance_evidence_persistence must not be None for orchestration evidence",
        )
    return build_governance_evidence_recorder(persistence=governance_evidence_persistence)


def resolve_runtime_event_governance_evidence_persistence(
    evidence_persistence: EvidencePersistencePort | None,
) -> GovernanceEvidencePersistencePort | None:
    """Project the execution evidence port into the GR-8 port when available."""
    if evidence_persistence is None:
        return None
    return build_runtime_event_governance_evidence_persistence(
        evidence_persistence=evidence_persistence,
    )


def require_strict_orchestration_governance_evidence_persistence(
    *,
    explicit: GovernanceEvidencePersistencePort | None,
    evidence_persistence: EvidencePersistencePort | None,
    production_mode: bool,
) -> GovernanceEvidencePersistencePort | None:
    """Strict production orchestration requires an injected or runtime-event-backed GR-8 port."""
    if explicit is not None:
        return explicit
    if not production_mode:
        return None
    resolved = resolve_runtime_event_governance_evidence_persistence(
        evidence_persistence,
    )
    if resolved is None:
        raise OrchestrationGovernanceEvidenceCompositionError(
            "strict orchestration requires GovernanceEvidencePersistencePort; "
            "inject governance_evidence_persistence or enable runtime event persistence",
        )
    return resolved


__all__ = [
    "OrchestrationGovernanceEvidenceCompositionError",
    "build_orchestration_governance_evidence_recorder",
    "require_strict_orchestration_governance_evidence_persistence",
    "resolve_runtime_event_governance_evidence_persistence",
]
