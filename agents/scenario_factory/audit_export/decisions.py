# © Artur Czarnecki. All rights reserved.

"""Approvals (decision bindings) and rejections of a period, as rows of the export."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

from ..blueprint.approval import DecisionBindingPort
from ..metering.contracts import MeteredPeriod
from ..persistence import SfxArtifactStore, SfxScope, version_id
from ..persistence.approval_subject import ApprovalSubject, approval_proposal
from ..services.approval_reads import RejectionReader
from .collect import Stored, stamp

#: The approval kind that a rejection of a record type is recorded under.
_KIND_OF_SCHEMA = {
    "sfx.scenario_blueprint.v1": "BLUEPRINT_APPROVAL",
    "sfx.scenario_qualification_record.v1": "SANDBOX_CERTIFICATION",
    "sfx.scenario_admission_dossier.v1": "DOSSIER_EXPORT",
    "sfx.semantic_mapping.v1": "SEMANTIC_MAPPING_APPROVAL",
    "sfx.action_proposal.v1": "ACTION_APPROVAL",
}


def approval_rows(
    records: SfxArtifactStore,
    bindings: DecisionBindingPort,
    scopes: Sequence[SfxScope],
    period: MeteredPeriod,
    items: Sequence[Stored],
) -> tuple[list[dict[str, Any]], set[tuple[str, str, int]]]:
    """The approvals of the period, and the record versions they are about."""
    by_version = {(item.scope.workspace_id, version_id(item.version.artifact_id, item.version.version)): item
                  for item in items}  # fmt: skip
    rows: list[dict[str, Any]] = []
    approved: set[tuple[str, str, int]] = set()
    for scope in scopes:
        for work_item_id in records.work_item_ids(scope):
            for binding in bindings.list_bindings_for_work_item(
                tenant_id=scope.tenant_id, workspace_id=scope.workspace_id, work_item_id=work_item_id
            ):
                scope.require(tenant_id=binding.tenant_id, workspace_id=binding.workspace_id)
                decided = stamp(binding.created_at)
                if not period.holds(decided):
                    continue
                version = binding.work_artifact_version
                item = (
                    None if version is None else by_version.get((scope.workspace_id, version.work_artifact_version_id))
                )
                if item is not None:
                    approved.add(item.key)
                rows.append(
                    {
                        "decision": "APPROVED",
                        "workspace_id": scope.workspace_id,
                        "binding_id": binding.binding_id,
                        "decision_id": str(binding.decision_proposal.identity.decision_id),
                        "decided_by": binding.created_by_principal_id,
                        "decided_at": decided,
                        "artifact_id": None if version is None else version.work_artifact_id,
                        "artifact_version_id": None if version is None else version.work_artifact_version_id,
                        "record_digest": None if item is None else item.version.digest,
                        "schema_id": None if item is None else item.version.schema_id,
                    }
                )
    return sorted(rows, key=lambda row: (row["decided_at"], row["binding_id"])), approved


def rejection_rows(
    rejections: RejectionReader, period: MeteredPeriod, items: Sequence[Stored]
) -> tuple[list[dict[str, Any]], set[tuple[str, str, int]]]:
    rows: list[dict[str, Any]] = []
    rejected: set[tuple[str, str, int]] = set()
    for item in items:
        kind = _KIND_OF_SCHEMA.get(item.version.schema_id)
        document: Mapping[str, Any] | None = item.document
        if kind is None or document is None:
            continue
        found = rejections.rejection(
            approval_proposal(
                ApprovalSubject(
                    approval_kind=kind,
                    tenant_id=item.scope.tenant_id,
                    workspace_id=item.scope.workspace_id,
                    work_item_id=item.version.work_item_id,
                    scenario_id=str(document.get("scenario_id", "")),
                    artifact_id=item.version.artifact_id,
                    version=item.version.version,
                    digest=item.version.digest,
                )
            )
        )
        if found is None:
            continue
        decided = stamp(datetime.fromisoformat(found.decided_at))
        if not period.holds(decided):
            continue
        rejected.add(item.key)
        rows.append(
            {
                "decision": "REJECTED",
                "workspace_id": item.scope.workspace_id,
                "record_id": found.record_id,
                "decided_by": found.principal_id,
                "decided_at": decided,
                "reason": found.reason,
                "artifact_id": item.version.artifact_id,
                "artifact_version_id": version_id(item.version.artifact_id, item.version.version),
                "record_digest": item.version.digest,
                "schema_id": item.version.schema_id,
            }
        )
    return sorted(rows, key=lambda row: (row["decided_at"], row["record_id"])), rejected
