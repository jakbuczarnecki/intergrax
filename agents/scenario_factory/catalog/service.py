# © Artur Czarnecki. All rights reserved.

"""Tenant-scoped catalog sidecar of scenario packages (ADR-SFX-005).

Metadata only: CON-11 records in the SFX artifact store, kept under one Collaborative Work
work item per tenant and workspace so that listing needs no index and no second registry.
Package identity comes from the recorded engineering job, never from the caller. Nothing
here resolves, installs or authorizes, and ``ApplicationManifest`` is not touched.
"""

from __future__ import annotations

from datetime import datetime
from typing import Final, Literal

from ..canonical import canonical_digest
from ..contracts import (
    ArtifactVersionRef,
    Deprecation,
    EngineeringHandoffRequest,
    EngineeringJobRecord,
    PrincipalRef,
    ScenarioBlueprint,
    ScenarioCatalogEntry,
    ScenarioQualificationRecord,
)
from ..persistence import SfxArtifactStore, SfxConflict, SfxScope, sfx_artifact_id
from ..persistence.scope import CATALOG_ENTRY_KIND, CATALOG_WORK_ITEM
from .errors import CatalogError
from .loading import load_ref

ENTRY_KIND: Final = CATALOG_ENTRY_KIND
ListingState = Literal["listed", "deprecated", "retired"]


def entry_artifact_id(scenario_id: str, package_id: str, package_version: str) -> str:
    key = canonical_digest([package_id, package_version]).removeprefix("sha256:")
    return sfx_artifact_id(scenario_id, ENTRY_KIND, key)


class ScenarioCatalog:
    def __init__(self, records: SfxArtifactStore) -> None:
        self._records = records

    def list_package(
        self,
        scope: SfxScope,
        *,
        scenario_id: str,
        qualification_record_ref: ArtifactVersionRef,
        title: str,
        summary: str,
        tags: tuple[str, ...],
        actor: PrincipalRef,
        at: datetime,
    ) -> ScenarioCatalogEntry:
        """List the package the current, passing sandbox certification names.

        The same listing again answers the stored entry; another one of the same package is refused.
        """
        qualification = load_ref(
            self._records, scope, scenario_id, qualification_record_ref, ScenarioQualificationRecord
        )
        current = self._records.current(scope, qualification_record_ref.artifact_id, ScenarioQualificationRecord)
        if (
            current != qualification
            or qualification.qualification_level != "SANDBOX_CERTIFIED"
            or qualification.verdict != "PASS"
        ):
            raise CatalogError(
                "only the current passing sandbox certification is listed", code="sfx.catalog.not_certified"
            )
        job = load_ref(self._records, scope, scenario_id, qualification.engineering_job_ref, EngineeringJobRecord)
        if job.job_state != "SUCCEEDED" or job.output is None:
            raise CatalogError("the job produced no package", code="sfx.catalog.no_package")
        request = load_ref(self._records, scope, scenario_id, job.handoff_request_ref, EngineeringHandoffRequest)
        blueprint = load_ref(self._records, scope, scenario_id, request.blueprint_ref, ScenarioBlueprint)
        package = job.output.package
        if qualification.package != package or qualification.blueprint_digest != blueprint.canonical_digest:
            raise CatalogError(
                "the qualification record does not qualify this package",
                code="sfx.catalog.qualification_mismatch",
            )
        stored = self.lookup(scope, package.package_id, package.package_version)
        entry = ScenarioCatalogEntry.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=CATALOG_WORK_ITEM,
            scenario_id=scenario_id,
            artifact_id=entry_artifact_id(scenario_id, package.package_id, package.package_version),
            version=1,
            created_at=at if stored is None else stored.created_at,
            created_by=actor if stored is None else stored.created_by,
            scenario_work_item_id=job.work_item_id,
            package_id=package.package_id,
            package_version=package.package_version,
            package_checksum=package.package_checksum,
            listing_state="listed",
            title=title,
            summary=summary,
            tags=tags,
            blueprint_ref=request.blueprint_ref,
            qualification_record_ref=qualification_record_ref,
            max_authority_level=blueprint.authority_level,
            certification_scope="SANDBOX_ONLY",
            deprecation=None,
        )
        if stored is not None:
            if stored != entry:
                raise CatalogError("this package version is already listed", code="sfx.catalog.already_listed")
            return stored
        self._open_container(scope, actor, at)
        self._records.append_envelope(scope, entry)
        return entry

    def set_listing_state(
        self,
        scope: SfxScope,
        *,
        package_id: str,
        package_version: str,
        state: ListingState,
        reason: str,
        replacement_package_id: str | None,
        actor: PrincipalRef,
        at: datetime,
        accepted_dependents: tuple[str, ...] = (),
    ) -> ScenarioCatalogEntry:
        """Deprecate or retire as a new version; ``retired`` is final, the same change again adds nothing.

        Retiring the last package of a scenario that others use is refused until a person names
        exactly these dependents in ``accepted_dependents`` (SFP-S16-02).
        """
        head = self.lookup(scope, package_id, package_version)
        if head is None:
            raise CatalogError("no such catalog entry", code="sfx.catalog.not_found")
        deprecation = Deprecation(reason=reason, replacement_package_id=replacement_package_id)
        if (head.listing_state, head.deprecation) == (state, deprecation):
            return head
        if head.listing_state == "retired" or state == "listed":
            raise CatalogError("this listing state change is not allowed", code="sfx.catalog.state")
        if state == "retired":
            self._require_accepted(scope, head, actor, accepted_dependents)
        fields = dict(head)
        del fields["canonical_digest"]
        fields.update(
            version=head.version + 1,
            created_at=at,
            created_by=actor,
            listing_state=state,
            deprecation=deprecation,
        )
        entry = ScenarioCatalogEntry.sealed(**fields)
        self._records.append_envelope(scope, entry)
        return entry

    def _require_accepted(
        self, scope: SfxScope, head: ScenarioCatalogEntry, actor: PrincipalRef, accepted: tuple[str, ...]
    ) -> None:
        if any(
            entry.scenario_id == head.scenario_id and entry.artifact_id != head.artifact_id
            for entry in self.entries(scope)
        ):
            return  # another package of the scenario stays; the scenario is not retired
        # The links read the register, which reads the catalog: imported here to break that cycle.
        from ..links.dependents import dependents_of

        affected = dependents_of(self._records, scope, head.scenario_id)
        if affected and (actor.actor_kind != "HUMAN" or tuple(sorted(set(accepted))) != affected):
            raise CatalogError(
                f"retiring {head.scenario_id} affects {', '.join(affected)}; "
                "a person accepts it by naming exactly these scenarios",
                code="sfx.catalog.dependents",
            )

    def entries(
        self, scope: SfxScope, *, tag: str | None = None, include_retired: bool = False
    ) -> tuple[ScenarioCatalogEntry, ...]:
        """Current entries of the caller's tenant and workspace only."""
        found: list[ScenarioCatalogEntry] = []
        for artifact_id in self._records.artifact_ids(scope, CATALOG_WORK_ITEM):
            entry = self._records.current(scope, artifact_id, ScenarioCatalogEntry)
            if entry is None:
                continue
            if (tag is None or tag in entry.tags) and (include_retired or entry.listing_state != "retired"):
                found.append(entry)
        return tuple(sorted(found, key=lambda item: (item.package_id, item.package_version)))

    def lookup(self, scope: SfxScope, package_id: str, package_version: str) -> ScenarioCatalogEntry | None:
        return next(
            (
                entry
                for entry in self.entries(scope, include_retired=True)
                if (entry.package_id, entry.package_version) == (package_id, package_version)
            ),
            None,
        )

    def _open_container(self, scope: SfxScope, actor: PrincipalRef, at: datetime) -> None:
        try:
            self._records.open_scenario(scope, work_item_id=CATALOG_WORK_ITEM, principal_id=actor.principal_id, at=at)
        except SfxConflict:
            self._records.require_work_item(scope, CATALOG_WORK_ITEM)
