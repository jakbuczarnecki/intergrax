# © Artur Czarnecki. All rights reserved.

"""Narrow read ports over the platform evidence owner. Reporting never writes evidence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from agents.scenario_factory.contracts import RunMeasurements


@dataclass(frozen=True, slots=True)
class ResolvedEvidence:
    """One evidence reference as its owner holds it for one tenant."""

    evidence_ref: str
    tenant_id: str
    content_digest: str


@dataclass(frozen=True, slots=True)
class RecordedRunFacts:
    """Run facts that no SFX record holds; each group names the evidence that states it.

    A measurement that was not taken is ``None``. ``measurements_evidence_ref`` is required
    as soon as one measurement has a value.
    """

    tenant_id: str
    run_id: str
    started_at: str
    finished_at: str
    timing_evidence_ref: str
    measurement_sha: str
    measurement_sha_evidence_ref: str
    measurements: RunMeasurements
    measurements_evidence_ref: str | None


class EvidenceResolver(Protocol):
    def resolve(self, *, tenant_id: str, workspace_id: str, evidence_ref: str) -> ResolvedEvidence | None:
        """The evidence inside the tenant scope, or ``None``."""
        ...


class RunEvidenceReader(EvidenceResolver, Protocol):
    def run_facts(self, *, tenant_id: str, workspace_id: str, scenario_id: str, run_id: str) -> RecordedRunFacts | None:
        """Recorded facts of one sandbox run, or ``None``."""
        ...
