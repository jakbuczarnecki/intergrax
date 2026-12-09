# © Artur Czarnecki. All rights reserved.

"""EBH-2D-D-R3 — legal host runtime composition (not declarative settings)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from intergrax.applications._shared.package_wiring import package_gate_memory_admission_evidence
from intergrax.contracts.decision_requirement_policy import DecisionRequirementPolicy
from intergrax.memory.contracts.provider_admission_evidence import MemoryProviderAdmissionEvidenceContext


@dataclass(frozen=True, slots=True)
class LegalHostRuntimeComposition:
    """Host-scoped runtime overrides for legal_application."""

    orchestration_decision_requirement_policy: DecisionRequirementPolicy | None = None
    memory_admission_evidence: MemoryProviderAdmissionEvidenceContext | None = None


def resolve_legal_memory_admission_evidence() -> MemoryProviderAdmissionEvidenceContext:
    """Run the platform's durable SQLite memory qualification for this host process.

    Failed proofs yield non-qualified evidence, so strict admission still fails closed.
    A worker thread keeps the proof's event loop apart from a serving loop.
    """
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(package_gate_memory_admission_evidence).result()


__all__ = ["LegalHostRuntimeComposition", "resolve_legal_memory_admission_evidence"]
