# © Artur Czarnecki. All rights reserved.

"""Reuse by clone: a new scenario draft with recorded lineage (SFX-P11-03).

Only the business problem statement is copied. Approval, verdict, qualification, champion,
grant and secret records are never read for copying, so the draft holds none of them. Source
and target are the one caller scope, so a clone cannot cross a tenant or workspace.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import ClassVar, Final, Literal

from ..canonical import canonical_digest
from ..contracts import (
    ArtifactVersionRef,
    BusinessProblemStatement,
    BusinessScenarioSpecification,
    DiscoveryRecord,
    Door,
    Identifier,
    PackageIdentity,
    PrincipalRef,
    ScenarioBlueprint,
    ScenarioLifecycleRecord,
    SfxArtifactRecord,
)
from ..persistence import LifecycleStore, SfxArtifactStore, SfxScope, sfx_artifact_id
from ..persistence.scope import CLONE_LINEAGE_KIND
from .errors import CatalogError
from .loading import load_ref
from .service import CATALOG_WORK_ITEM, ScenarioCatalog

LINEAGE_KIND: Final = CLONE_LINEAGE_KIND
PROBLEM_KIND: Final = "problem-statement"
_ENVELOPE: Final = frozenset(SfxArtifactRecord.model_fields)


class ScenarioCloneLineage(SfxArtifactRecord):
    """Where a cloned draft comes from; a reference grants nothing."""

    SCHEMA_ID: ClassVar[str] = "sfx.scenario_clone_lineage.v1"

    schema_version: Literal["sfx.scenario_clone_lineage.v1"]
    source_scenario_id: Identifier
    source_package: PackageIdentity
    source_catalog_entry_ref: ArtifactVersionRef
    source_blueprint_ref: ArtifactVersionRef
    source_problem_ref: ArtifactVersionRef
    problem_ref: ArtifactVersionRef


@dataclass(frozen=True, slots=True)
class ClonedScenario:
    problem: BusinessProblemStatement
    lineage: ScenarioCloneLineage
    lifecycle: ScenarioLifecycleRecord


class ScenarioReuse:
    def __init__(self, records: SfxArtifactStore, catalog: ScenarioCatalog) -> None:
        self._records = records
        self._catalog = catalog

    def clone(
        self,
        scope: SfxScope,
        *,
        package_id: str,
        package_version: str,
        scenario_id: str,
        work_item_id: str,
        door: Door,
        actor: PrincipalRef,
        at: datetime,
    ) -> ClonedScenario:
        """Open ``scenario_id`` as a new ``DRAFT`` from a listed package of this scope.

        The same request again by the same person returns the stored clone, also when the entry was
        retired in the meantime; a retired entry starts no new one and finishes none
        that was interrupted before its lineage was stored.
        """
        entry = self._catalog.lookup(scope, package_id, package_version)
        if entry is None:
            raise CatalogError("no such catalog entry", code="sfx.catalog.not_found")
        problem_id = sfx_artifact_id(scenario_id, PROBLEM_KIND)
        stored = self._records.current(scope, problem_id, BusinessProblemStatement)
        own = stored is not None and (stored.work_item_id, stored.created_by) == (work_item_id, actor)
        recorded = self.lineage(scope, scenario_id)
        source_package = PackageIdentity(
            package_id=entry.package_id,
            package_version=entry.package_version,
            package_checksum=entry.package_checksum,
        )
        cloned_before = own and recorded is not None and recorded.source_package == source_package
        if entry.listing_state == "retired" and not cloned_before:
            raise CatalogError("a retired entry is not reused", code="sfx.catalog.retired")
        lifecycle_id = sfx_artifact_id(scenario_id, "lifecycle")
        lifecycle = LifecycleStore(self._records)
        history = lifecycle.history(scope, scenario_id)
        opened_otherwise = bool(history) and recorded is None
        if scenario_id == entry.scenario_id or work_item_id == CATALOG_WORK_ITEM or opened_otherwise:
            raise CatalogError("a clone needs a new scenario and work item", code="sfx.catalog.not_new")

        source = entry.scenario_id
        blueprint = load_ref(self._records, scope, source, entry.blueprint_ref, ScenarioBlueprint)
        specification = load_ref(
            self._records, scope, source, blueprint.specification_ref, BusinessScenarioSpecification
        )
        discovery = load_ref(self._records, scope, source, specification.discovery_record_ref, DiscoveryRecord)
        original = load_ref(self._records, scope, source, discovery.problem_statement_ref, BusinessProblemStatement)

        if stored is None:
            # An interrupted clone with this request leaves an empty work item; any other existing one is
            # refused, so a clone never writes into a running scenario.
            request = {"package_id": package_id, "package_version": package_version, "scenario_id": scenario_id}
            mark = f"sfx.scenario_clone:{canonical_digest(request)}"
            if not self._records.is_unused_work_item(scope, work_item_id, principal_id=actor.principal_id, title=mark):
                self._records.open_scenario(
                    scope, work_item_id=work_item_id, principal_id=actor.principal_id, at=at, title=mark
                )
        elif not own:
            raise CatalogError("a clone needs a new scenario and work item", code="sfx.catalog.not_new")
        envelope = {
            "tenant_id": scope.tenant_id,
            "workspace_id": scope.workspace_id,
            "work_item_id": work_item_id,
            "scenario_id": scenario_id,
            "version": 1,
            "created_at": at if stored is None else stored.created_at,
            "created_by": actor,
        }
        content = {
            name: value for name, value in dict(original).items() if name not in _ENVELOPE and name != "schema_version"
        }
        content["source_door"] = door if stored is None else stored.source_door
        problem = BusinessProblemStatement.sealed(**envelope, **content, artifact_id=problem_id)
        if stored is None:
            self._records.append(scope, problem)
        elif stored.canonical_digest != problem.canonical_digest:
            raise CatalogError("a clone needs a new scenario and work item", code="sfx.catalog.not_new")
        # Read again: the same request may have finished in the meantime.
        recorded = self.lineage(scope, scenario_id)
        if recorded is not None and (recorded.source_package, recorded.problem_ref) != (
            source_package,
            problem.artifact_ref(),
        ):
            raise CatalogError("another clone uses this scenario", code="sfx.catalog.not_new")
        lineage = recorded or ScenarioCloneLineage.sealed(
            **envelope,
            artifact_id=sfx_artifact_id(scenario_id, LINEAGE_KIND),
            source_scenario_id=source,
            source_package=source_package,
            source_catalog_entry_ref=entry.artifact_ref(),
            source_blueprint_ref=entry.blueprint_ref,
            source_problem_ref=original.artifact_ref(),
            problem_ref=problem.artifact_ref(),
        )
        if recorded is None:
            self._records.append_envelope(scope, lineage)
        if history:
            return ClonedScenario(problem, lineage, history[0])
        draft = ScenarioLifecycleRecord.sealed(
            **envelope,
            artifact_id=lifecycle_id,
            event_kind="TRANSITION",
            sequence=1,
            previous_record_digest=None,
            from_state=None,
            to="DRAFT",
            actor=actor,
            intervention_class="AUTOMATED",
            subject_artifact_ref=problem.artifact_ref(),
            evidence_refs=(lineage.canonical_digest,),
            decision_binding_ref=None,
            engineering_job_ref=None,
            legacy_lifecycle_projection="DESIGN",
            reason=f"cloned from {entry.package_id} {entry.package_version}",
            door=door,
        )
        lifecycle.append(scope, draft)
        return ClonedScenario(problem, lineage, draft)

    def lineage(self, scope: SfxScope, scenario_id: str) -> ScenarioCloneLineage | None:
        return self._records.current(scope, sfx_artifact_id(scenario_id, LINEAGE_KIND), ScenarioCloneLineage)
