# © Artur Czarnecki. All rights reserved.

"""The recorded gate verdict: a SafetyReport as an SFX artifact version (``SafetyGateSource``).

One artifact per scenario and package tree digest; versions are append-only, so the latest
report decides and a later rejection supersedes an earlier pass. No store of its own.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Literal

from intergrax.collaborative_work.content_storage import ArtifactContentStorageError
from pydantic import model_validator

from ..contracts import Digest, PrincipalRef, SfxArtifactRecord
from ..persistence import SfxArtifactStore, SfxPersistenceError, SfxScope, sfx_artifact_id
from ..persistence.scope import SAFETY_REPORT_KIND
from .results import SafetyReport


class SafetyReportRecord(SfxArtifactRecord):
    """Gate results for the package tree named by ``package_tree_digest``."""

    SCHEMA_ID: ClassVar[str] = "sfx.safety_report.v1"

    schema_version: Literal["sfx.safety_report.v1"]
    package_tree_digest: Digest
    report: SafetyReport

    @model_validator(mode="after")
    def _a_pass_is_of_this_tree(self) -> SafetyReportRecord:
        if self.report.accepted and self.report.tree_digest != self.package_tree_digest:
            raise ValueError("an accepted report judged another tree")
        return self


@dataclass(frozen=True, slots=True)
class RecordedVerdict:
    """``execution.ports.SafetyVerdict`` read from the record."""

    tenant_id: str
    package_tree_digest: str
    passed: bool


def safety_report_artifact_id(scenario_id: str, package_tree_digest: str) -> str:
    return sfx_artifact_id(scenario_id, SAFETY_REPORT_KIND, package_tree_digest.removeprefix("sha256:"))


class RecordedSafetyGates:
    """``execution.ports.SafetyGateSource`` over the SFX artifact store."""

    def __init__(self, records: SfxArtifactStore) -> None:
        self._records = records

    def record(
        self,
        scope: SfxScope,
        report: SafetyReport,
        *,
        package_tree_digest: str,
        scenario_id: str,
        work_item_id: str,
        created_by: PrincipalRef,
        created_at: str,
    ) -> SafetyReportRecord:
        """Publish ``report`` as the next version; a rejection is recorded like a pass.

        ``package_tree_digest`` is the one the engineering output names, also when the tree
        could not be judged.
        """
        artifact_id = safety_report_artifact_id(scenario_id, package_tree_digest)
        record = SafetyReportRecord.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=work_item_id,
            scenario_id=scenario_id,
            artifact_id=artifact_id,
            version=self._records.current_version_number(scope, artifact_id) + 1,
            created_at=created_at,
            created_by=created_by,
            package_tree_digest=package_tree_digest,
            report=report,
        )
        self._records.append_envelope(scope, record)
        return record

    def verdict(
        self, *, tenant_id: str, workspace_id: str, scenario_id: str, package_tree_digest: str
    ) -> RecordedVerdict | None:
        """``None`` when nothing is recorded in this scope; an unreadable record does not pass."""
        try:
            scope = SfxScope(tenant_id, workspace_id)
            artifact_id = safety_report_artifact_id(scenario_id, package_tree_digest)
            record = self._records.current(scope, artifact_id, SafetyReportRecord)
        except (SfxPersistenceError, ArtifactContentStorageError, TypeError, ValueError):
            return RecordedVerdict(tenant_id, package_tree_digest, passed=False)
        if record is None:
            return None
        passed = (
            record.artifact_id == artifact_id
            and record.scenario_id == scenario_id
            and record.package_tree_digest == package_tree_digest
            and record.report.accepted
        )
        return RecordedVerdict(record.tenant_id, record.package_tree_digest, passed=passed)
