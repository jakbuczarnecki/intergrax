# © Artur Czarnecki. All rights reserved.

"""Start a second scenario from a family and count what it reused (SFP-S12-03).

The scenario is opened by the clone of the catalog, so it copies the problem statement and no approval,
verdict, qualification or grant. The ratio needs the approval of the new scenario's own blueprint, and a
reader gets the record only after everything in it was counted again from the stored records.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

from pydantic import ValidationError

from ..blueprint.authorship import blueprint_contributors
from ..blueprint.errors import ApprovalError
from ..contracts import (
    ArtifactVersionRef,
    Door,
    PrincipalRef,
    ScenarioApprovalRef,
    ScenarioBlueprint,
    SfxArtifactRecord,
)
from ..contracts.records import ApprovalKind
from ..persistence import SfxArtifactStore, SfxPersistenceError, SfxScope, sfx_artifact_id
from ..persistence.scope import FAMILY_INSTANTIATION_KIND, FAMILY_REUSE_KIND
from .family_assets import FamilyAssetCatalog
from .family_records import FamilyAssetEntry
from .instantiation_counting import AssetUse, asset_outcomes, counted, recompared, refused
from .instantiation_records import FamilyInstantiation, FamilyReuseRecord, StartingAsset
from .loading import load_ref
from .reuse import ScenarioReuse
from .service import ScenarioCatalog


class BlueprintApprovalCheck(Protocol):
    """Satisfied by ``ScenarioApprovalService``."""

    def require_valid(
        self,
        approval: ScenarioApprovalRef,
        artifact: SfxArtifactRecord,
        *,
        approval_kind: ApprovalKind,
        contributors: tuple[PrincipalRef, ...],
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class FamilyOrder:
    family_id: str
    customer_ref: str
    #: The listed package of the first scenario that the new one is cloned from.
    package_id: str
    package_version: str
    scenario_id: str
    work_item_id: str
    door: Door


class FamilyInstantiationService:
    def __init__(
        self,
        *,
        records: SfxArtifactStore,
        catalog: ScenarioCatalog,
        assets: FamilyAssetCatalog,
        approvals: BlueprintApprovalCheck,
    ) -> None:
        self._records = records
        self._catalog = catalog
        self._assets = assets
        self._reuse = ScenarioReuse(records, catalog)
        self._approvals = approvals

    def instantiate(
        self, scope: SfxScope, order: FamilyOrder, *, actor: PrincipalRef, at: datetime
    ) -> FamilyInstantiation:
        """Open the new scenario from the family assets that may be offered to this customer."""
        entry = self._catalog.lookup(scope, order.package_id, order.package_version)
        if entry is None:
            raise refused("not_found", "no such catalog entry; list the package of the first scenario")
        offered = self._assets.offered(scope, order.customer_ref, family_id=order.family_id)
        if not offered:
            raise refused(
                "family_empty",
                f"family {order.family_id} offers this customer no asset; register one or record a right to reuse it",
            )
        if all(item.provenance.source_scenario_id != entry.scenario_id for item in offered):
            raise refused(
                "not_of_family",
                f"no offered asset of family {order.family_id} comes from scenario {entry.scenario_id}; "
                "clone a package of a scenario of the family",
            )
        cloned = self._reuse.clone(
            scope,
            package_id=order.package_id,
            package_version=order.package_version,
            scenario_id=order.scenario_id,
            work_item_id=order.work_item_id,
            door=order.door,
            actor=actor,
            at=at,
        )
        stored = self._instantiation(scope, order.scenario_id)
        if stored is not None:
            if (stored.family_id, stored.customer_ref) != (order.family_id, order.customer_ref):
                raise refused("not_new", "this scenario was started from another family or customer; use another id")
            return stored
        record = _sealed(
            FamilyInstantiation,
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=order.work_item_id,
            scenario_id=order.scenario_id,
            artifact_id=sfx_artifact_id(order.scenario_id, FAMILY_INSTANTIATION_KIND),
            version=1,
            created_at=at.isoformat(),
            created_by=actor,
            family_id=order.family_id,
            customer_ref=order.customer_ref,
            source_scenario_id=cloned.lineage.source_scenario_id,
            lineage_ref=cloned.lineage.artifact_ref(),
            assets=tuple(_starting(item) for item in offered),
        )
        self._records.append_envelope(scope, record)
        return record

    def measure(
        self,
        scope: SfxScope,
        *,
        scenario_id: str,
        blueprint_ref: ArtifactVersionRef,
        approval: ScenarioApprovalRef,
        uses: Sequence[AssetUse],
        measured_by: PrincipalRef,
        at: datetime,
    ) -> FamilyReuseRecord:
        """Count the reuse of the approved blueprint of the new scenario and what had to change."""
        instantiation = self._instantiation(scope, scenario_id)
        if instantiation is None:
            raise refused("not_instantiated", f"{scenario_id} was not started from a family; instantiate it first")
        blueprint = self._approved_blueprint(scope, instantiation, blueprint_ref, approval)
        artifact_id = sfx_artifact_id(scenario_id, FAMILY_REUSE_KIND)
        record = _sealed(
            FamilyReuseRecord,
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=instantiation.work_item_id,
            scenario_id=scenario_id,
            artifact_id=artifact_id,
            version=self._records.current_version_number(scope, artifact_id) + 1,
            created_at=at.isoformat(),
            created_by=measured_by,
            instantiation_ref=instantiation.artifact_ref(),
            blueprint_ref=blueprint_ref,
            approval=approval,
            **counted(blueprint, asset_outcomes(instantiation, uses)),
        )
        current = self._records.current(scope, artifact_id, FamilyReuseRecord)
        stamp = {"version", "created_at", "created_by", "canonical_digest"}
        if current is not None and current.model_dump(exclude=stamp) == record.model_dump(exclude=stamp):
            return current
        self._records.append_envelope(scope, record)
        return record

    def read(self, scope: SfxScope, scenario_id: str) -> FamilyReuseRecord:
        """The reuse record, after it was counted again; a record that does not hold is refused."""
        artifact_id = sfx_artifact_id(scenario_id, FAMILY_REUSE_KIND)
        record = self._records.current(scope, artifact_id, FamilyReuseRecord)
        instantiation = self._instantiation(scope, scenario_id)
        if record is None or instantiation is None:
            raise refused("not_measured", f"the reuse of {scenario_id} was not measured; measure it")
        if record.instantiation_ref != instantiation.artifact_ref():
            raise refused("reuse_mismatch", "the record was counted from another start; measure again")
        blueprint = self._approved_blueprint(scope, instantiation, record.blueprint_ref, record.approval)
        expected = counted(blueprint, recompared(instantiation, record.assets))
        stored = {name: value for name, value in dict(record).items() if name in expected}
        if stored != expected:
            raise refused("reuse_mismatch", "the stored counts differ from the records they name; measure again")
        return record

    def _instantiation(self, scope: SfxScope, scenario_id: str) -> FamilyInstantiation | None:
        artifact_id = sfx_artifact_id(scenario_id, FAMILY_INSTANTIATION_KIND)
        return self._records.current(scope, artifact_id, FamilyInstantiation)

    def _approved_blueprint(
        self,
        scope: SfxScope,
        instantiation: FamilyInstantiation,
        ref: ArtifactVersionRef,
        approval: ScenarioApprovalRef,
    ) -> ScenarioBlueprint:
        scenario_id = instantiation.scenario_id
        try:
            blueprint = load_ref(self._records, scope, scenario_id, ref, ScenarioBlueprint)
            contributors = blueprint_contributors(self._records, scope, blueprint)
        except SfxPersistenceError as error:
            raise refused(
                "blueprint_unknown", f"{scenario_id} has no such stored blueprint and specification: {error}"
            ) from error
        try:
            self._approvals.require_valid(
                approval, blueprint, approval_kind="BLUEPRINT_APPROVAL", contributors=contributors
            )
        except ApprovalError as error:
            raise refused(
                "not_approved",
                f"{error.code}: a person approves this scenario's own blueprint; no earlier approval counts",
            ) from error
        return blueprint


def _sealed[RecordT: SfxArtifactRecord](record_type: type[RecordT], **fields: Any) -> RecordT:
    try:
        return record_type.sealed(**fields)
    except ValidationError as error:
        first = error.errors()[0]
        where = "/".join(str(part) for part in first["loc"])
        raise refused("reuse_invalid", f"{where}: {first['msg']}; correct it") from error


def _starting(entry: FamilyAssetEntry) -> StartingAsset:
    return StartingAsset(
        asset_kind=entry.asset_kind,
        asset_id=entry.asset_id,
        content_digest=entry.content_digest,
        entry_ref=entry.artifact_ref(),
    )
