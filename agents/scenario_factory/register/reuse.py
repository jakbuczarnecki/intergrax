# © Artur Czarnecki. All rights reserved.

"""SFP-S16-01: a second scenario reuses a qualified connection for the same use only.

The qualification stays the one of the first scenario. The second one declares its own scope, which is
a subset of the qualified one for the same data, and needs its own approval. Anything wider is refused.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Final

from intergrax.runtime.vendor_knowledge.tenant_connections import (
    TenantConnectionAdministrativeStatus,
    TenantConnectionRepository,
)

from ..canonical import canonical_digest
from ..catalog.loading import load_ref
from ..contracts import ArtifactVersionRef, LifecycleState, PrincipalRef
from ..execution.connection_records import ConnectionQualification
from ..persistence import LifecycleStore, SfxArtifactStore, SfxNotFound, SfxScope, sfx_artifact_id
from ..persistence.scope import INTEGRATION_USE_KIND
from ..resolution.inventory import InventorySystem, SystemInventory
from .approval import IntegrationUseApprovalService, use_approval_artifact_id
from .contracts import IntegrationUse, IntegrationUseApproval
from .errors import RegisterRefused

APPROVED_STATES: Final[frozenset[LifecycleState]] = frozenset(
    {"APPROVED", "BUILDING", "BUILT", "SANDBOX_TESTED", "SANDBOX_CERTIFIED", "ADMISSION_DOSSIER_READY"}
)


@dataclass(frozen=True, slots=True)
class ReuseOrder:
    scenario_id: str
    work_item_id: str
    inventory_ref: ArtifactVersionRef
    source_scenario_id: str
    qualification_ref: ArtifactVersionRef
    system_id: str
    operation_ids: tuple[str, ...]
    data_origin: str


def use_artifact_id(scenario_id: str, system_id: str, source_scenario_id: str) -> str:
    part = canonical_digest([system_id, source_scenario_id]).removeprefix("sha256:")
    return sfx_artifact_id(scenario_id, INTEGRATION_USE_KIND, part)


def _again(detail: str) -> RegisterRefused:
    return RegisterRefused("sfx.register.qualification_required", f"{detail}; qualify the connection for this use")


class IntegrationReuse:
    def __init__(
        self,
        *,
        records: SfxArtifactStore,
        connections: TenantConnectionRepository,
        approvals: IntegrationUseApprovalService,
    ) -> None:
        self._records = records
        self._connections = connections
        self._approvals = approvals

    def declare(self, scope: SfxScope, order: ReuseOrder, *, actor: PrincipalRef, at: datetime) -> IntegrationUse:
        """Record the use after every check; it permits nothing until a person approved it."""
        if order.source_scenario_id == order.scenario_id:
            raise RegisterRefused("sfx.register.same_scenario", "name the qualification of another scenario")
        qualification = self._qualification(scope, order)
        inventory = self._own_inventory(scope, order)
        self._require_same_use(scope, order, qualification, inventory)
        self._require_live(scope, qualification)
        artifact_id = use_artifact_id(order.scenario_id, order.system_id, order.source_scenario_id)
        current = self._records.current(scope, artifact_id, IntegrationUse)
        use = IntegrationUse.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=order.work_item_id,
            scenario_id=order.scenario_id,
            artifact_id=artifact_id,
            version=1 if current is None else current.version + 1,
            created_at=at,
            created_by=actor,
            inventory_ref=order.inventory_ref,
            source_scenario_id=order.source_scenario_id,
            qualification_ref=order.qualification_ref,
            system_id=order.system_id,
            operation_ids=order.operation_ids,
            connection_ref=qualification.connection_ref,
            configuration_version=qualification.configuration_version,
            data_origin=order.data_origin,
        )
        stamp = {"version", "created_at", "created_by", "canonical_digest"}
        if current is not None and current.model_dump(exclude=stamp) == use.model_dump(exclude=stamp):
            return current
        self._records.append_envelope(scope, use)
        return use

    def require_use(
        self, scope: SfxScope, scenario_id: str, source_scenario_id: str, system_id: str, operation_ids: tuple[str, ...]
    ) -> IntegrationUse:
        """The approved use that covers exactly these operations now, or a refusal."""
        artifact_id = use_artifact_id(scenario_id, system_id, source_scenario_id)
        use = self._records.current(scope, artifact_id, IntegrationUse)
        if use is None:
            raise RegisterRefused("sfx.register.no_use", f"scenario {scenario_id} declared no use of {system_id}")
        approval = self._records.current(scope, use_approval_artifact_id(use), IntegrationUseApproval)
        if approval is None or approval.use_ref != use.artifact_ref():
            raise RegisterRefused(
                "sfx.register.use_not_approved", f"a person approves the use of {system_id} in {scenario_id} first"
            )
        self._approvals.require_use_approval(approval, use)
        wider = sorted(set(operation_ids) - set(use.operation_ids))
        if wider or not operation_ids:
            raise _again(f"operations {', '.join(wider) or '(none named)'} are outside the approved use")
        qualification = self._current_qualification(scope, use.source_scenario_id, use.qualification_ref)
        self._require_live(scope, qualification)
        return use

    def _current_qualification(
        self, scope: SfxScope, source_scenario_id: str, ref: ArtifactVersionRef
    ) -> ConnectionQualification:
        try:
            qualification = load_ref(self._records, scope, source_scenario_id, ref, ConnectionQualification)
        except SfxNotFound as error:
            raise RegisterRefused(
                "sfx.register.integration_unknown", "there is no such qualification; name one of your own scenarios"
            ) from error
        if self._records.current_version_number(scope, ref.artifact_id) != ref.version:
            raise _again("a newer qualification of this connection exists")
        return qualification

    def _qualification(self, scope: SfxScope, order: ReuseOrder) -> ConnectionQualification:
        qualification = self._current_qualification(scope, order.source_scenario_id, order.qualification_ref)
        state = LifecycleStore(self._records).history(scope, order.source_scenario_id)
        if not state or state[-1].to not in APPROVED_STATES:
            raise RegisterRefused(
                "sfx.register.source_not_approved",
                f"scenario {order.source_scenario_id} is not approved; only an approved integration is reused",
            )
        return qualification

    def _own_inventory(self, scope: SfxScope, order: ReuseOrder) -> SystemInventory:
        inventory = load_ref(self._records, scope, order.scenario_id, order.inventory_ref, SystemInventory)
        if self._records.current_version_number(scope, order.inventory_ref.artifact_id) != order.inventory_ref.version:
            raise RegisterRefused("sfx.register.inventory_superseded", "name the current inventory of the scenario")
        return inventory

    def _require_same_use(
        self,
        scope: SfxScope,
        order: ReuseOrder,
        qualification: ConnectionQualification,
        inventory: SystemInventory,
    ) -> None:
        if order.system_id != qualification.system_id:
            raise _again(f"the qualification is of {qualification.system_id}, not {order.system_id}")
        if order.data_origin != qualification.data_origin:
            raise _again(f"the qualification covers {qualification.data_origin} data only")
        wider = sorted(set(order.operation_ids) - set(qualification.operation_ids))
        if wider or not order.operation_ids:
            raise _again(f"operations {', '.join(wider) or '(none named)'} are not qualified")
        first = load_ref(
            self._records, scope, order.source_scenario_id, qualification.inventory_ref, SystemInventory
        ).system(order.system_id)
        own = inventory.system(order.system_id)
        if first is None or own is None or own.product != first.product:
            raise _again(f"the inventory does not describe the same system {order.system_id}")
        for operation_id in order.operation_ids:
            if _use_of(own, operation_id) != _use_of(first, operation_id) or _use_of(own, operation_id) is None:
                raise _again(f"operation {operation_id} is another use (access, data or classification)")

    def _require_live(self, scope: SfxScope, qualification: ConnectionQualification) -> None:
        found = self._connections.get(tenant_id=scope.tenant_id, connection_ref=qualification.connection_ref)
        if found is None or found.tenant_id != scope.tenant_id:
            raise RegisterRefused("sfx.register.connection_unknown", "the tenant has no such connection")
        if found.administrative_status is not TenantConnectionAdministrativeStatus.ACTIVE:
            raise RegisterRefused("sfx.register.connection_inactive", "the connection is not active; ask its owner")
        if found.configuration_version != qualification.configuration_version:
            raise _again("the connection changed after it was qualified")


def _use_of(system: InventorySystem, operation_id: str) -> tuple[str, str, str] | None:
    """Access, data and classification of one operation; ``None`` for one without a provider."""
    operation = system.operation(operation_id)
    if operation is None or system.provider_of(operation_id) is None:
        return None
    data = next(item for item in system.data if item.data_id == operation.data_id)
    return operation.access, operation.data_id, data.classification
