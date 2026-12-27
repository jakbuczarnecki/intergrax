# © Artur Czarnecki. All rights reserved.

"""Protocols of the owners the adapter depends on: jobs (SFS-W2-04) and safety (SFS-W2-05)."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from agents.scenario_factory.contracts import ScenarioBlueprint, SefJobRef
from agents.scenario_factory.contracts.base import Digest, Identifier, SfxContractModel


class SubmissionRecord(SfxContractModel):
    """Durable trace of one human submit; a reference to the SEF-X job, not its state."""

    tenant_id: Identifier
    intent_id: Identifier
    draft_digest: Digest
    submitted_by: Identifier
    job: SefJobRef | None


class SubmissionClaim(SfxContractModel):
    record: SubmissionRecord
    acquired: bool


class SubmissionLedger(Protocol):
    """Owned by the job layer. Every key includes the tenant."""

    def get(self, *, tenant_id: str, intent_id: str) -> SubmissionRecord | None: ...

    def claim(self, *, tenant_id: str, intent_id: str, draft_digest: str, submitted_by: str) -> SubmissionClaim:
        """Atomically create or read the record and take its exclusive, expiring submit claim.

        ``acquired`` is false while another holder's claim is live; an existing record
        keeps its first ``draft_digest`` and ``submitted_by``.
        """
        ...

    def record_job(self, *, tenant_id: str, intent_id: str, job: SefJobRef) -> SubmissionRecord:
        """Set the job once; a later or duplicate answer never replaces it."""
        ...


class EngineeringGates(Protocol):
    """The SFX safety gates of HO-4."""

    def violations(self, *, tenant_id: str, blueprint: ScenarioBlueprint, delivered_root: Path) -> tuple[str, ...]:
        """Return the violated gate rules; empty means every gate passed."""
        ...
