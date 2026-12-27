# © Artur Czarnecki. All rights reserved.

"""Protocols of the owners the adapter depends on: jobs (SFS-W2-04) and safety (SFS-W2-05)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Protocol

from agents.scenario_factory.contracts import ScenarioBlueprint, SefJobRef
from agents.scenario_factory.contracts.base import Digest, Identifier, PositiveInt, SfxContractModel

SubmissionPath = Literal["HUMAN", "DELEGATED"]


class SubmissionRecord(SfxContractModel):
    """Durable trace of one submit; a reference to the SEF-X job, not its state."""

    tenant_id: Identifier
    intent_id: Identifier
    draft_digest: Digest
    #: The principal that acted: the human, or the actor of a delegated submit.
    submitted_by: Identifier
    job: SefJobRef | None
    #: ``UNKNOWN`` only for a record written before the path was stored; it proves no human.
    path: SubmissionPath | Literal["UNKNOWN"] = "UNKNOWN"
    grant_ref: Identifier | None = None
    envelope_digest: Digest | None = None


class SubmissionClaim(SfxContractModel):
    record: SubmissionRecord
    acquired: bool
    #: Names the claim to ``release``.
    claim_epoch: PositiveInt


class SubmissionLedger(Protocol):
    """Owned by the job layer. Every key includes the tenant."""

    def get(self, *, tenant_id: str, intent_id: str) -> SubmissionRecord | None: ...

    def claim(
        self,
        *,
        tenant_id: str,
        intent_id: str,
        draft_digest: str,
        submitted_by: str,
        path: SubmissionPath,
        build_key: str,
        grant_ref: str | None = None,
        envelope_digest: str | None = None,
    ) -> SubmissionClaim:
        """Atomically create or read the record and take its exclusive, expiring submit claim.

        ``acquired`` is false while another holder's claim is live; an existing record
        keeps its first ``draft_digest``, ``submitted_by``, path and grant. One
        ``build_key`` is submitted on one path only: while an intent of the other path
        holds it, the claim raises ``SubmissionConflict``.
        """
        ...

    def release(self, *, tenant_id: str, intent_id: str, claim_epoch: int, build_key: str) -> None:
        """Give back a claim under which nothing was sent; only its holder calls this.

        The build key is freed only if no earlier holder of this intent can have sent.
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
