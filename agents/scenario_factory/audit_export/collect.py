# © Artur Czarnecki. All rights reserved.

"""Read everything stored of one tenant and choose what belongs to a period.

Only the caller's scopes are read. A stored record that claims another tenant or workspace stops the
export, and the refusal names nothing of that record.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from ..canonical import parse_json_strict
from ..metering.contracts import MeteredPeriod
from ..persistence import SfxArtifactStore, SfxPersistenceError, SfxScope
from ..persistence.artifacts import StoredVersion
from .errors import AuditExportRefused
from .records import CustomerAuditManifest


def stamp(value: datetime) -> str:
    """The normalized ``Timestamp`` form, which sorts in time order."""
    if value.tzinfo is None or value.utcoffset() is None:
        raise AuditExportRefused("sfx.audit.naive_time", "a stored time has no zone; state UTC")
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


@dataclass(frozen=True, slots=True)
class Stored:
    scope: SfxScope
    version: StoredVersion
    #: ``None`` when the content is no longer stored.
    document: Mapping[str, Any] | None
    #: The record's own creation time, else the time it was published.
    at: str

    @property
    def key(self) -> tuple[str, str, int]:
        return (self.scope.workspace_id, self.version.artifact_id, self.version.version)


def _document(scope: SfxScope, version: StoredVersion) -> Mapping[str, Any] | None:
    if version.body is None:
        return None
    document = parse_json_strict(version.body)
    if not isinstance(document, Mapping):
        raise AuditExportRefused("sfx.audit.record", "a stored record is not an object; repair the store")
    for member, own in (("tenant_id", scope.tenant_id), ("workspace_id", scope.workspace_id)):
        if document.get(member, own) != own:
            raise AuditExportRefused(
                "sfx.audit.foreign_record", "a stored record does not belong to this scope; repair the store"
            )
    return document


def read_all(records: SfxArtifactStore, scopes: Sequence[SfxScope]) -> tuple[Stored, ...]:
    """Every published SFX record version of the scopes, without earlier export manifests."""
    found: list[Stored] = []
    try:
        for scope in scopes:
            for work_item_id in records.work_item_ids(scope):
                for artifact_id in records.artifact_ids(scope, work_item_id):
                    for version in records.stored_versions(scope, artifact_id):
                        if version.schema_id == CustomerAuditManifest.SCHEMA_ID:
                            continue
                        document = _document(scope, version)
                        created = None if document is None else document.get("created_at")
                        at = created if isinstance(created, str) else stamp(version.published_at)
                        found.append(Stored(scope, version, document, at))
    except (SfxPersistenceError, ValueError) as error:
        if isinstance(error, AuditExportRefused):
            raise
        raise AuditExportRefused("sfx.audit.unreadable", "the stored records of this scope cannot be read") from error
    return tuple(sorted(found, key=lambda item: item.key))


def in_period(items: Sequence[Stored], period: MeteredPeriod) -> tuple[Stored, ...]:
    return tuple(item for item in items if period.holds(item.at))
