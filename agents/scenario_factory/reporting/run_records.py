# © Artur Czarnecki. All rights reserved.

"""Run facts read from the sandbox run records; platform references go to their own resolver."""

from __future__ import annotations

from agents.scenario_factory.execution import RecordedSandboxRuns, SandboxRunRecord
from agents.scenario_factory.persistence import SfxArtifactStore, SfxScope, sfx_artifact_id
from agents.scenario_factory.persistence.scope import SANDBOX_RUN_KIND

from .ports import EvidenceResolver, RecordedRunFacts, ResolvedEvidence

_PREFIX = "sfx-run:"


def run_record_ref(record: SandboxRunRecord) -> str:
    """``sfx-run:<scenario>:<run key>:<record digest>``: locates one run record and binds its content."""
    key = record.artifact_id.rsplit(":", 1)[1]
    return f"{_PREFIX}{record.scenario_id}:{key}:{record.canonical_digest}"


class RecordedRunEvidence:
    """``RunEvidenceReader`` over the run records."""

    def __init__(self, records: SfxArtifactStore, platform: EvidenceResolver) -> None:
        self._records = records
        self._runs = RecordedSandboxRuns(records)
        self._platform = platform

    def run_facts(self, *, tenant_id: str, workspace_id: str, scenario_id: str, run_id: str) -> RecordedRunFacts | None:
        record = self._runs.get(SfxScope(tenant_id, workspace_id), scenario_id, run_id)
        if record is None:
            return None
        ref = run_record_ref(record)
        measured = any(value is not None for value in record.measurements.model_dump().values())
        return RecordedRunFacts(
            tenant_id=record.tenant_id,
            run_id=record.run.run_id,
            started_at=record.started_at,
            finished_at=record.finished_at,
            timing_evidence_ref=ref,
            measurement_sha=record.measurement_sha,
            measurement_sha_evidence_ref=ref,
            measurements=record.measurements,
            measurements_evidence_ref=ref if measured else None,
        )

    def resolve(self, *, tenant_id: str, workspace_id: str, evidence_ref: str) -> ResolvedEvidence | None:
        if not evidence_ref.startswith(_PREFIX):
            return self._platform.resolve(tenant_id=tenant_id, workspace_id=workspace_id, evidence_ref=evidence_ref)
        parts = evidence_ref.removeprefix(_PREFIX).split(":", 2)
        if len(parts) != 3:
            return None
        scenario_id, key, digest = parts
        if not scenario_id or not key or ":" in key:
            return None
        artifact_id = sfx_artifact_id(scenario_id, SANDBOX_RUN_KIND, key)
        record = self._records.get(SfxScope(tenant_id, workspace_id), artifact_id, 1, SandboxRunRecord)
        if record is None or record.canonical_digest != digest:
            return None
        return ResolvedEvidence(evidence_ref, record.tenant_id, record.canonical_digest)
