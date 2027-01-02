# © Artur Czarnecki. All rights reserved.

"""SFX records as immutable Collaborative Work artifact versions (ADR-SFX-002 D5, D6).

Only the public Collaborative Work ports are used: a version is published once, the current
pointer moves by the revision compare-and-swap of ``ArtifactPublicationRepository`` and the
content body is the canonical byte form, so the content digest is the record digest.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, TypeVar

from intergrax.collaborative_work.content_storage import (
    ArtifactContentStore,
    GetArtifactContentRequest,
    StoreArtifactContentRequest,
)
from intergrax.collaborative_work.repository import (
    INITIAL_RECORD_REVISION,
    ArtifactPublicationRepository,
    CollaborativeDecisionBindingRepository,
    CreateArtifactWithInitialVersionCommand,
    CreateWorkItemCommand,
    PublishWorkArtifactVersionCommand,
    UpdateWorkItemCommand,
    WorkArtifactAlreadyExists,
    WorkArtifactNotFound,
    WorkArtifactRepository,
    WorkArtifactRevisionConflict,
    WorkArtifactTemporalConflict,
    WorkArtifactVersionAlreadyExists,
    WorkArtifactVersionRepository,
    WorkItemAlreadyExists,
    WorkItemRepository,
    WorkItemScopeKey,
)
from intergrax.contracts.collaborative_decision_binding import CollaborativeDecisionBinding
from intergrax.contracts.collaborative_work import WorkArtifactVersion, WorkItem, WorkItemState
from intergrax.contracts.validation import compute_sha256_content_digest

from agents.scenario_factory.canonical import canonical_digest, canonical_json_bytes, parse_json_strict
from agents.scenario_factory.contracts import ScenarioCatalogEntry, ScenarioLifecycleRecord, SfxSessionState
from agents.scenario_factory.contracts.base import ArtifactVersionRef, SfxArtifactRecord, SfxRecord

from .contracts import MissionRecord
from .errors import SfxConflict, SfxIntegrityError, SfxNotFound, SfxScopeViolation
from .scope import (
    CATALOG_WORK_ITEM,
    CUSTOMER_MODEL_KIND,
    CUSTOMER_MODEL_WORK_ITEM,
    FAMILY_ASSET_SCHEMA_ID,
    FAMILY_ASSET_WORK_ITEM,
    MODEL_CONFIGURATION_KIND,
    MODEL_CONFIGURATION_WORK_ITEM,
    RESERVED_KINDS,
    SfxScope,
    require_scenario_artifact,
    sfx_artifact_id,
)

PersistedRecord = SfxRecord
RecordT = TypeVar("RecordT", bound=PersistedRecord)

_VERSION_SUFFIX = re.compile(r":v([1-9][0-9]*)$")


@dataclass(frozen=True, slots=True)
class StoredVersion:
    """One published version; ``body`` is ``None`` when the content is no longer stored."""

    artifact_id: str
    version: int
    work_item_id: str
    schema_id: str
    digest: str
    published_at: datetime
    body: bytes | None


def media_type_for(record_type: type[PersistedRecord]) -> str:
    """Media type that encodes the SFX artifact kind (CW has no kind field)."""
    return f"application/vnd.intergrax.{record_type.SCHEMA_ID}+json"


def version_id(artifact_id: str, version: int) -> str:
    return f"{artifact_id}:v{version}"


class SfxArtifactStore:
    """Append-only, tenant-scoped SFX records over the Collaborative Work ports."""

    def __init__(
        self,
        *,
        work_items: WorkItemRepository,
        artifacts: WorkArtifactRepository,
        versions: WorkArtifactVersionRepository,
        publication: ArtifactPublicationRepository,
        content: ArtifactContentStore,
        decision_bindings: CollaborativeDecisionBindingRepository,
    ) -> None:
        self._work_items = work_items
        self._artifacts = artifacts
        self._versions = versions
        self._publication = publication
        self._content = content
        self._bindings = decision_bindings

    # Scenario container and decision bindings (written only by ``ScenarioApprovalService``).

    def open_scenario(
        self,
        scope: SfxScope,
        *,
        work_item_id: str,
        principal_id: str,
        at: datetime,
        title: str | None = None,
    ) -> WorkItem:
        try:
            return self._work_items.create(
                CreateWorkItemCommand(
                    tenant_id=scope.tenant_id,
                    workspace_id=scope.workspace_id,
                    work_item_id=work_item_id,
                    created_by_principal_id=principal_id,
                    created_at=at,
                    updated_at=at,
                    title=title,
                )
            )
        except WorkItemAlreadyExists as exc:
            raise SfxConflict("work item already exists") from exc

    def is_unused_work_item(self, scope: SfxScope, work_item_id: str, *, principal_id: str, title: str) -> bool:
        """Whether ``work_item_id`` is as :meth:`open_scenario` of this principal and request left it, still empty.

        ``title`` is the mark of the request that opened it: a work item made for anything else is not reused.
        """
        found = self._work_items.get(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=work_item_id,
        )
        return (
            found is not None
            and found.created_by_principal_id == principal_id
            and found.state is WorkItemState.OPEN
            and found.revision == INITIAL_RECORD_REVISION
            and found.title == title
            and found.description is None
            and not self.artifact_ids(scope, work_item_id)
        )

    def require_work_item(self, scope: SfxScope, work_item_id: str) -> None:
        found = self._work_items.get(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=work_item_id,
        )
        if found is None:
            raise SfxNotFound("work item does not exist in the caller scope")

    def get_decision_binding(self, scope: SfxScope, binding_id: str) -> CollaborativeDecisionBinding | None:
        return self._bindings.get(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            binding_id=binding_id,
        )

    # Writes.

    def append(self, scope: SfxScope, record: SfxArtifactRecord) -> None:
        """Publish ``record`` as the next version of its artifact.

        Reserved kinds are refused: their owners enforce their own rules and write them
        through :meth:`append_envelope` or :meth:`publish`.
        """
        if isinstance(record, (ScenarioLifecycleRecord, SfxSessionState)):
            raise SfxScopeViolation("this record kind has its own adapter")
        if require_scenario_artifact(record.scenario_id, record.artifact_id) in RESERVED_KINDS:
            raise SfxScopeViolation("artifact kind is reserved")
        self.append_envelope(scope, record)

    def append_envelope(self, scope: SfxScope, record: SfxArtifactRecord) -> None:
        """Publish a record that carries the common envelope, after the scope checks."""
        scope.require(tenant_id=record.tenant_id, workspace_id=record.workspace_id)
        require_scenario_artifact(record.scenario_id, record.artifact_id)
        self.publish(
            scope,
            record,
            work_item_id=record.work_item_id,
            artifact_id=record.artifact_id,
            version=record.version,
            at=datetime.fromisoformat(record.created_at),
            principal_id=record.created_by.principal_id,
        )

    def publish(
        self,
        scope: SfxScope,
        record: PersistedRecord,
        *,
        work_item_id: str,
        artifact_id: str,
        version: int,
        at: datetime,
        principal_id: str,
    ) -> None:
        """Create version 1 or compare-and-swap the current pointer to ``version``."""
        record.verify_digest()
        if (work_item_id == CATALOG_WORK_ITEM) != isinstance(record, ScenarioCatalogEntry):
            raise SfxScopeViolation("the catalog work item holds catalog entries and nothing else")
        if (work_item_id == FAMILY_ASSET_WORK_ITEM) != (record.SCHEMA_ID == FAMILY_ASSET_SCHEMA_ID):
            raise SfxScopeViolation("the family asset work item holds family assets and nothing else")
        if (work_item_id == MODEL_CONFIGURATION_WORK_ITEM) != artifact_id.endswith(f":{MODEL_CONFIGURATION_KIND}"):
            raise SfxScopeViolation("the model configuration work item holds the model configuration only")
        if (work_item_id == CUSTOMER_MODEL_WORK_ITEM) != artifact_id.endswith(f":{CUSTOMER_MODEL_KIND}"):
            raise SfxScopeViolation("the customer model work item holds the customer domain model only")
        self.require_work_item(scope, work_item_id)
        media_type = media_type_for(type(record))
        current = self._artifacts.get(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_artifact_id=artifact_id,
        )
        if current is None:
            if version != 1:
                raise SfxConflict("the first version of an artifact is 1")
        else:
            if current.work_item_id != work_item_id:
                raise SfxScopeViolation("artifact belongs to another work item")
            head = self._head_number(current.current_version_id)
            if version != head + 1:
                raise SfxConflict(f"next version is {head + 1}, not {version}")
            previous = self._version(scope, artifact_id, head)
            if previous is None or previous.content_ref.media_type != media_type:
                raise SfxIntegrityError("artifact kind of the current version differs")

        content_ref = self._content.put(
            StoreArtifactContentRequest(
                tenant_id=scope.tenant_id,
                workspace_id=scope.workspace_id,
                body=canonical_json_bytes(record),
                media_type=media_type,
            )
        )
        if content_ref.integrity_digest != record.canonical_digest:
            raise SfxIntegrityError("content store digest differs from the record digest")
        common: dict[str, Any] = {
            "tenant_id": scope.tenant_id,
            "workspace_id": scope.workspace_id,
            "work_item_id": work_item_id,
            "work_artifact_id": artifact_id,
            "work_artifact_version_id": version_id(artifact_id, version),
            "created_by_principal_id": principal_id,
            "published_by_principal_id": principal_id,
            "content_ref": content_ref,
            "artifact_updated_at": at,
        }
        try:
            if current is None:
                self._publication.create_artifact_with_initial_version(
                    CreateArtifactWithInitialVersionCommand(
                        **common,
                        artifact_created_at=at,
                        version_created_at=at,
                        version_published_at=at,
                    )
                )
            else:
                self._publication.publish_version(
                    PublishWorkArtifactVersionCommand(
                        **common,
                        expected_revision=current.revision,
                        created_at=at,
                        published_at=at,
                    )
                )
        except (
            WorkArtifactAlreadyExists,
            WorkArtifactVersionAlreadyExists,
            WorkArtifactRevisionConflict,
            WorkArtifactTemporalConflict,
        ) as exc:
            raise SfxConflict("another writer published first or the timestamp is older") from exc
        except WorkArtifactNotFound as exc:
            raise SfxNotFound("artifact does not exist in the caller scope") from exc

    # Reads.

    def current_version_number(self, scope: SfxScope, artifact_id: str) -> int:
        """Number of the current version, or 0 when the artifact is not in this scope."""
        current = self._artifacts.get(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_artifact_id=artifact_id,
        )
        return 0 if current is None else self._head_number(current.current_version_id)

    def get(self, scope: SfxScope, artifact_id: str, version: int, record_type: type[RecordT]) -> RecordT | None:
        stored = self._version(scope, artifact_id, version)
        return None if stored is None else self._decode(scope, stored, record_type)

    def current(self, scope: SfxScope, artifact_id: str, record_type: type[RecordT]) -> RecordT | None:
        number = self.current_version_number(scope, artifact_id)
        return None if number == 0 else self.get(scope, artifact_id, number, record_type)

    def published_at(self, scope: SfxScope, artifact_id: str, version: int) -> datetime | None:
        """When the version was published; for records that state no time themselves."""
        stored = self._version(scope, artifact_id, version)
        return None if stored is None else stored.created_at

    def history(self, scope: SfxScope, artifact_id: str, record_type: type[RecordT]) -> tuple[RecordT, ...]:
        """All versions in version order; a missing or unexpected version fails closed."""
        stored = self._versions.list_for_artifact(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_artifact_id=artifact_id,
        )
        by_id = {item.work_artifact_version_id: item for item in stored}
        records: list[RecordT] = []
        for number in range(1, len(stored) + 1):
            item = by_id.get(version_id(artifact_id, number))
            if item is None:
                raise SfxIntegrityError("version history has a gap")
            records.append(self._decode(scope, item, record_type))
        return tuple(records)

    def artifact_ids(self, scope: SfxScope, work_item_id: str) -> tuple[str, ...]:
        found = self._artifacts.list_for_work_item(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=work_item_id,
        )
        return tuple(item.work_artifact_id for item in found)

    def work_item_ids(self, scope: SfxScope) -> tuple[str, ...]:
        """Every work item of the caller scope."""
        items = self._work_items.list_for_workspace(tenant_id=scope.tenant_id, workspace_id=scope.workspace_id)
        return tuple(sorted(item.work_item_id for item in items))

    def neutralize_work_items(self, scope: SfxScope, *, title: str, at: datetime) -> int:
        """Replace every title by ``title`` and drop every description; may be repeated. Returns the count."""
        items = self._work_items.list_for_workspace(tenant_id=scope.tenant_id, workspace_id=scope.workspace_id)
        for item in items:
            if (item.title, item.description) == (title, None):
                continue
            self._work_items.update(
                UpdateWorkItemCommand(
                    scope=WorkItemScopeKey(
                        tenant_id=scope.tenant_id, workspace_id=scope.workspace_id, work_item_id=item.work_item_id
                    ),
                    expected_revision=item.revision,
                    state=item.state,
                    updated_at=at,
                    title=title,
                )
            )
        return len(items)

    def stored_versions(self, scope: SfxScope, artifact_id: str) -> tuple[StoredVersion, ...]:
        """The published versions in version order as stored bytes, for an export of records of any type."""
        listed = self._versions.list_for_artifact(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_artifact_id=artifact_id,
        )
        found: list[StoredVersion] = []
        for item in sorted(listed, key=lambda one: self._head_number(one.work_artifact_version_id)):
            scope.require(tenant_id=item.tenant_id, workspace_id=item.workspace_id)
            content = self._content.get(
                GetArtifactContentRequest(
                    tenant_id=scope.tenant_id, workspace_id=scope.workspace_id, content_ref=item.content_ref
                )
            )
            digest = item.content_ref.integrity_digest
            if content is not None and compute_sha256_content_digest(content.body) != digest:
                raise SfxIntegrityError("stored bytes differ from the published digest")
            found.append(
                StoredVersion(
                    artifact_id=artifact_id,
                    version=self._head_number(item.work_artifact_version_id),
                    work_item_id=item.work_item_id,
                    schema_id=item.content_ref.media_type.removeprefix("application/vnd.intergrax.").removesuffix(
                        "+json"
                    ),
                    digest=digest,
                    published_at=item.created_at,
                    body=None if content is None else content.body,
                )
            )
        return tuple(found)

    def scenario_artifact_ids(self, scope: SfxScope, scenario_id: str) -> tuple[str, ...]:
        """Every artifact of the scenario in the caller scope, whichever work item holds it."""
        prefix = sfx_artifact_id(scenario_id, "x")[: -len("x")]
        items = self._work_items.list_for_workspace(tenant_id=scope.tenant_id, workspace_id=scope.workspace_id)
        return tuple(
            sorted(
                artifact_id
                for item in items
                for artifact_id in self.artifact_ids(scope, item.work_item_id)
                if artifact_id.startswith(prefix)
            )
        )

    def workspace_artifact_ids(self, scope: SfxScope) -> tuple[str, ...]:
        """Every artifact of the caller's tenant and workspace."""
        items = self._work_items.list_for_workspace(tenant_id=scope.tenant_id, workspace_id=scope.workspace_id)
        return tuple(sorted(key for item in items for key in self.artifact_ids(scope, item.work_item_id)))

    def current_schema_id(self, scope: SfxScope, artifact_id: str) -> str:
        """The contract of the current version, read from its media type; the content is not opened."""
        stored = self._version(scope, artifact_id, self.current_version_number(scope, artifact_id))
        if stored is None:
            raise SfxIntegrityError("the current version of the artifact is missing")
        return stored.content_ref.media_type.removeprefix("application/vnd.intergrax.").removesuffix("+json")

    def require_reference(self, scope: SfxScope, scenario_id: str, ref: ArtifactVersionRef) -> WorkArtifactVersion:
        """Resolve a reference inside the scope and scenario, with the exact digest."""
        require_scenario_artifact(scenario_id, ref.artifact_id)
        stored = self._version(scope, ref.artifact_id, ref.version)
        if stored is None:
            raise SfxNotFound("referenced artifact version does not exist in the caller scope")
        if (
            stored.content_ref.integrity_digest != ref.canonical_digest
            or stored.content_ref.media_type != f"application/vnd.intergrax.{ref.schema_id}+json"
        ):
            raise SfxIntegrityError("reference does not match the stored version")
        return stored

    # Internals.

    def _version(self, scope: SfxScope, artifact_id: str, version: int) -> WorkArtifactVersion | None:
        stored = self._versions.get(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_artifact_version_id=version_id(artifact_id, version),
        )
        if stored is not None and stored.work_artifact_id != artifact_id:
            raise SfxIntegrityError("version belongs to another artifact")
        return stored

    @staticmethod
    def _head_number(current_version_id: str) -> int:
        match = _VERSION_SUFFIX.search(current_version_id)
        if match is None:
            raise SfxIntegrityError("current version was not published by SFX")
        return int(match.group(1))

    def _decode(self, scope: SfxScope, stored: WorkArtifactVersion, record_type: type[RecordT]) -> RecordT:
        scope.require(tenant_id=stored.tenant_id, workspace_id=stored.workspace_id)
        if stored.content_ref.media_type != media_type_for(record_type):
            raise SfxIntegrityError("stored media type does not match the requested contract")
        found = self._content.get(
            GetArtifactContentRequest(
                tenant_id=scope.tenant_id,
                workspace_id=scope.workspace_id,
                content_ref=stored.content_ref,
            )
        )
        if found is None:
            raise SfxIntegrityError("artifact content is missing")
        data = parse_json_strict(found.body)
        data["canonical_digest"] = stored.content_ref.integrity_digest
        record = record_type.model_validate(data)
        record.verify_digest()
        if canonical_digest(record) != stored.content_ref.integrity_digest:
            raise SfxIntegrityError("stored bytes are not the canonical form of the record")
        # CandidateIteration carries no tenant; its isolation is the artifact scope.
        if isinstance(record, (SfxArtifactRecord, MissionRecord)):
            scope.require(tenant_id=record.tenant_id, workspace_id=record.workspace_id)
        return record
