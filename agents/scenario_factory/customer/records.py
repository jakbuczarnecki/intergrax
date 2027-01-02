# © Artur Czarnecki. All rights reserved.

"""The customer's own records in its first workspace, and a scan of everything stored of the customer."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, TypeVar

from intergrax.runtime.task.host_tenant_gate import HostTenantRefused, refuse_foreign_host_tenant

from ..audit_export.collect import stamp
from ..canonical import parse_json_strict
from ..contracts import PrincipalRef, SfxArtifactRecord
from ..persistence import SfxArtifactStore, SfxConflict, SfxScope, sfx_artifact_id
from ..persistence.artifacts import StoredVersion
from .classification import ERASED_RECORD_SCHEMAS, KEPT_RECORD_SCHEMAS
from .errors import CustomerRefused

CUSTOMER_SCENARIO = "customer"
CUSTOMER_WORK_ITEM = "sfx-customer"

_Record = TypeVar("_Record", bound=SfxArtifactRecord)


def require_host(host_tenant_id: str, tenant_id: str) -> None:
    """One host serves one tenant; a foreign one is refused without a word about the host's."""
    try:
        refuse_foreign_host_tenant(task_tenant_id=tenant_id, host_tenant_id=host_tenant_id, task_id="sfx-customer")
    except HostTenantRefused as exc:
        raise CustomerRefused("sfx.customer.foreign_tenant", "this host serves another tenant") from exc


class CustomerRecords:
    def __init__(self, records: SfxArtifactStore, clock: Callable[[], datetime]) -> None:
        self.store = records
        self.clock = clock

    def current(self, scope: SfxScope, record_type: type[_Record], kind: str) -> _Record | None:
        return self.store.current(scope, sfx_artifact_id(CUSTOMER_SCENARIO, kind, "own"), record_type)

    def append(
        self, scope: SfxScope, record_type: type[_Record], kind: str, by: PrincipalRef, **fields: Any
    ) -> _Record:
        artifact_id = sfx_artifact_id(CUSTOMER_SCENARIO, kind, "own")
        now = self.clock()
        if CUSTOMER_WORK_ITEM not in self.store.work_item_ids(scope):
            try:
                self.store.open_scenario(scope, work_item_id=CUSTOMER_WORK_ITEM, principal_id=by.principal_id, at=now)
            except SfxConflict:
                self.store.require_work_item(scope, CUSTOMER_WORK_ITEM)
        record = record_type.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=CUSTOMER_WORK_ITEM,
            scenario_id=CUSTOMER_SCENARIO,
            artifact_id=artifact_id,
            version=self.store.current_version_number(scope, artifact_id) + 1,
            created_at=stamp(now),
            created_by=by,
            **fields,
        )
        self.store.append_envelope(scope, record)
        return record


@dataclass(frozen=True, slots=True)
class Found:
    scope: SfxScope
    version: StoredVersion

    @property
    def key(self) -> tuple[str, str, int]:
        return (self.scope.workspace_id, self.version.artifact_id, self.version.version)

    @property
    def erasable(self) -> bool:
        return self.version.schema_id in ERASED_RECORD_SCHEMAS

    def document(self) -> dict[str, Any] | None:
        """``None`` when the content is already erased."""
        if self.version.body is None:
            return None
        document = parse_json_strict(self.version.body)
        if not isinstance(document, dict):
            raise CustomerRefused("sfx.customer.damaged_record", f"{self.version.artifact_id} is not an object")
        return document

    def created_before(self, end: str) -> bool:
        return self.at() < end

    def at(self) -> str:
        document = self.document()
        created = None if document is None else document.get("created_at")
        return created if isinstance(created, str) else stamp(self.version.published_at)


def after(instant: str) -> str:
    """The first ``Timestamp`` later than ``instant``."""
    return stamp(datetime.fromisoformat(instant) + timedelta(microseconds=1))


def scan(records: SfxArtifactStore, scopes: Sequence[SfxScope]) -> tuple[Found, ...]:
    """Every stored record version of the scopes; a kind nobody classified stops the caller."""
    found: list[Found] = []
    for scope in scopes:
        for work_item_id in records.work_item_ids(scope):
            for artifact_id in records.artifact_ids(scope, work_item_id):
                found.extend(Found(scope, version) for version in records.stored_versions(scope, artifact_id))
    unknown = sorted({item.version.schema_id for item in found} - ERASED_RECORD_SCHEMAS - set(KEPT_RECORD_SCHEMAS))
    if unknown:
        raise CustomerRefused(
            "sfx.customer.unclassified",
            f"nobody decided whether {', '.join(unknown)} is erased or kept; add it to customer/classification.py",
        )
    return tuple(sorted(found, key=lambda item: item.key))
