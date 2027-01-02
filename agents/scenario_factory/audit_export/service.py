# © Artur Czarnecki. All rights reserved.

"""Prepare, approve and export the audit package of one tenant for a period (SFP-S11-08).

``prepare`` publishes the manifest; a person approves that digest; ``export`` builds the package again
and hands it out only when it is still the approved one.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from intergrax.contracts.collaborative_work import CollaborativePrincipal, WorkArtifactVersionRef
from intergrax.contracts.human_approver import HumanApproverEvidence
from intergrax.contracts.idempotency_store import IdempotencyStore
from intergrax.contracts.validation import compute_sha256_content_digest

from ..blueprint.approval import DecisionBindingPort
from ..canonical import canonical_json_bytes, parse_json_strict
from ..contracts import PrincipalRef
from ..execution.action_approval import ActionApprovalService
from ..intake.masking import Masker, bound_masker
from ..intake.processing_contracts import DataDeletionProof
from ..metering.contracts import MeteredPeriod
from ..persistence import SfxArtifactStore, SfxConflict, SfxScope, sfx_artifact_id, version_id
from ..proof_level import require_proven_bytes
from ..services.approval_reads import RejectionReader
from . import verify_audit
from .approval import AuditExportApprovalService
from .collect import Stored, in_period, read_all, stamp
from .decisions import approval_rows, rejection_rows
from .errors import AuditExportRefused
from .records import AuditExportApprovalRef, AuditFileDigest, CustomerAuditManifest
from .writes import executed_writes

AUDIT_SCENARIO = "audit-export"
AUDIT_WORK_ITEM = "sfx-audit-export"
#: Printed beside the writes: an empty list must not be read as proof that nothing was written.
WRITES_COVERED = (
    "Writes whose outcome is a stored record, and writes entered in the write ledger of this installation. "
    "A write made outside both is not listed, so an empty list does not prove that nothing was written."
)


@dataclass(frozen=True, slots=True)
class CustomerAuditExport:
    """The approved package: the manifest, every file it lists, and the approval."""

    manifest: CustomerAuditManifest
    approval: AuditExportApprovalRef
    #: Path to bytes, with ``manifest.json`` and ``approval.json``.
    files: tuple[tuple[str, bytes], ...]

    def __post_init__(self) -> None:
        require_proven_bytes(self.manifest.SCHEMA_ID, canonical_json_bytes(self.manifest))

    @property
    def digest(self) -> str:
        return self.manifest.canonical_digest

    def write(self, destination: Path) -> None:
        """Write into a directory that does not exist yet."""
        destination.mkdir(parents=False, exist_ok=False)
        for name, content in self.files:
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)


@dataclass(frozen=True, slots=True)
class _Content:
    files: Mapping[str, bytes]
    counts: Mapping[str, int]


def _masked(value: Any, masker: Masker) -> Any:
    if isinstance(value, str):
        return value if value.startswith("sha256:") else masker.mask(value, "REPORT")
    if isinstance(value, Mapping):
        return {key: _masked(item, masker) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_masked(item, masker) for item in value]
    return value


def _json(value: Mapping[str, Any], masker: Masker | None) -> bytes:
    return canonical_json_bytes(value if masker is None else _masked(value, masker))


class AuditExportService:
    def __init__(
        self,
        *,
        records: SfxArtifactStore,
        bindings: DecisionBindingPort,
        action_approvals: ActionApprovalService,
        rejections: RejectionReader,
        ledger: IdempotencyStore,
        approvals: AuditExportApprovalService,
        clock: Callable[[], datetime],
    ) -> None:
        self._records = records
        self._bindings = bindings
        self._action_approvals = action_approvals
        self._rejections = rejections
        self._ledger = ledger
        self._approvals = approvals
        self._clock = clock

    def prepare(
        self,
        scope: SfxScope,
        *,
        period: MeteredPeriod,
        prepared_by: PrincipalRef,
        workspace_ids: Sequence[str] = (),
    ) -> CustomerAuditManifest:
        """Publish the manifest of the export; the same content gives the same manifest."""
        now = self._clock()
        if period.end > stamp(now):
            raise AuditExportRefused("sfx.audit.open_period", "the period has not ended; export an ended period")
        covered = tuple(sorted({scope.workspace_id, *workspace_ids}))
        content = self._build(scope.tenant_id, covered, period)
        listed = tuple(
            AuditFileDigest(path=path, sha256=compute_sha256_content_digest(body))
            for path, body in sorted(content.files.items())
        )
        identity = canonical_json_bytes(
            {
                "period": period.model_dump(mode="json"),
                "workspaces": list(covered),
                "files": [item.model_dump(mode="json") for item in listed],
                "prepared_by": prepared_by.principal_id,
            }
        )
        artifact_id = sfx_artifact_id(
            AUDIT_SCENARIO, "customer-audit", compute_sha256_content_digest(identity).split(":", 1)[1]
        )
        earlier = self._records.get(scope, artifact_id, 1, CustomerAuditManifest)
        if earlier is not None:
            return earlier
        manifest = CustomerAuditManifest.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=AUDIT_WORK_ITEM,
            scenario_id=AUDIT_SCENARIO,
            artifact_id=artifact_id,
            version=1,
            created_at=now,
            created_by=prepared_by,
            period=period,
            workspace_ids=covered,
            files=listed,
            **content.counts,
        )
        if AUDIT_WORK_ITEM not in self._records.work_item_ids(scope):
            try:
                self._records.open_scenario(
                    scope, work_item_id=AUDIT_WORK_ITEM, principal_id=prepared_by.principal_id, at=now
                )
            except SfxConflict:
                self._records.require_work_item(scope, AUDIT_WORK_ITEM)
        self._records.publish(
            scope,
            manifest,
            work_item_id=AUDIT_WORK_ITEM,
            artifact_id=artifact_id,
            version=1,
            at=now,
            principal_id=prepared_by.principal_id,
        )
        return manifest

    def approve(
        self,
        scope: SfxScope,
        *,
        manifest: CustomerAuditManifest,
        reviewed_digest: str,
        approver: HumanApproverEvidence,
        principal: CollaborativePrincipal,
        reason: str | None = None,
    ) -> AuditExportApprovalRef:
        """``approver`` and ``principal`` come from the door, never from its payload."""
        scope.require(tenant_id=manifest.tenant_id, workspace_id=manifest.workspace_id)
        return self._approvals.approve_audit_export(
            manifest=manifest,
            reviewed_digest=reviewed_digest,
            version_ref=WorkArtifactVersionRef(
                tenant_id=manifest.tenant_id,
                workspace_id=manifest.workspace_id,
                work_item_id=manifest.work_item_id,
                work_artifact_id=manifest.artifact_id,
                work_artifact_version_id=version_id(manifest.artifact_id, manifest.version),
            ),
            approver=approver,
            principal=principal,
            reason=reason,
        )

    def export(
        self, scope: SfxScope, *, manifest: CustomerAuditManifest, approval: AuditExportApprovalRef
    ) -> CustomerAuditExport:
        scope.require(tenant_id=manifest.tenant_id, workspace_id=manifest.workspace_id)
        self._approvals.require_audit_export_approval(approval, manifest)
        content = self._build(scope.tenant_id, manifest.workspace_ids, manifest.period)
        built = {path: compute_sha256_content_digest(body) for path, body in content.files.items()}
        if built != {item.path: item.sha256 for item in manifest.files}:
            raise AuditExportRefused(
                "sfx.audit.changed", "the stored content changed since the approval; prepare and approve again"
            )
        files = dict(content.files)
        files["manifest.json"] = canonical_json_bytes(manifest)
        files["approval.json"] = canonical_json_bytes(approval)
        return CustomerAuditExport(manifest, approval, tuple(sorted(files.items())))

    def _build(self, tenant_id: str, workspace_ids: Sequence[str], period: MeteredPeriod) -> _Content:
        scopes = tuple(SfxScope(tenant_id, workspace_id) for workspace_id in workspace_ids)
        items = read_all(self._records, scopes)
        writes = executed_writes(self._records, self._action_approvals, self._ledger, period, items)
        approved_rows, approved = approval_rows(self._records, self._bindings, scopes, period, items)
        rejected_rows, rejected = rejection_rows(self._rejections, period, items)
        chosen = {item.key for item in in_period(items, period)} | writes.referenced | approved | rejected
        masker = bound_masker()
        files: dict[str, bytes] = {}
        index, absences, masked = self._record_files([i for i in items if i.key in chosen], masker, files)
        documents = {
            "records.json": {"records": index},
            "decisions.json": {"decisions": approved_rows + rejected_rows},
            "writes.json": {"writes": writes.rows, "covers": WRITES_COVERED},
            "findings.json": {"findings": writes.findings},
            "absences.json": {"absences": absences, "source_content": "NOT_EXPORTED"},
        }
        for name, document in documents.items():
            files[name] = _json({"tenant_id": tenant_id, **document}, masker)
        files["verify.py"] = Path(verify_audit.__file__).read_bytes().replace(b"\r\n", b"\n")
        counts = {
            "record_count": len(index),
            "decision_count": len(approved_rows) + len(rejected_rows),
            "write_count": len(writes.rows),
            "unknown_outcome_count": sum(1 for row in writes.rows if row["outcome_unknown"]),
            "finding_count": len(writes.findings),
            "absence_count": len(absences),
            "masked_count": masked,
        }
        return _Content(files, counts)

    def _record_files(
        self, items: Sequence[Stored], masker: Masker | None, files: dict[str, bytes]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
        index: list[dict[str, Any]] = []
        absences: list[dict[str, Any]] = []
        masked = 0
        for item in items:
            version = item.version
            entry: dict[str, Any] = {
                "workspace_id": item.scope.workspace_id,
                "work_item_id": version.work_item_id,
                "artifact_id": version.artifact_id,
                "version": version.version,
                "schema_id": version.schema_id,
                "record_digest": version.digest,
                "recorded_at": item.at,
                "content": "ABSENT",
                "path": None,
            }
            index.append(entry)
            if version.body is None or item.document is None:
                absences.append({"record_digest": version.digest, "reason": "the content is no longer stored"})
                continue
            body = version.body
            entry["content"] = "RECORD"
            if masker is not None:
                hidden = _masked(parse_json_strict(body), masker)
                if hidden != item.document:
                    body, masked = canonical_json_bytes(hidden), masked + 1
                    entry["content"] = "MASKED"
            require_proven_bytes(version.schema_id, body)
            entry["path"] = f"records/{compute_sha256_content_digest(body).split(':', 1)[1]}.json"
            files[entry["path"]] = body
            if version.schema_id == DataDeletionProof.SCHEMA_ID:
                for digest in item.document.get("content_digests", ()):
                    absences.append({"record_digest": digest, "reason": "customer data deleted on request"})
        return index, absences, masked
