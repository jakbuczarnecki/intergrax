# © Artur Czarnecki. All rights reserved.

"""The operations owned by the other packages, registered in the one catalog.

Their handlers bind one authenticated request, so they are built for every call from the
caller's context. A payload selects records; it never supplies an identity.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial
from typing import Any

from pydantic import BaseModel

from ..autonomy.contracts import GrantRequest
from ..autonomy.operations import AUTONOMY_INPUTS, AUTONOMY_OPERATIONS, autonomy_handlers, autonomy_loader
from ..autonomy.service import AutonomyGrantService
from ..blueprint import blueprint_contributors
from ..catalog.operations import (
    CATALOG_LIST,
    CATALOG_LIST_PACKAGE,
    CATALOG_LOOKUP,
    CATALOG_SET_STATE,
    SCENARIO_CLONE,
    CatalogListPackageRequest,
    CatalogListRequest,
    CatalogLookupRequest,
    CatalogSetStateRequest,
    ScenarioCloneRequest,
    catalog_handlers,
    request_loader,
)
from ..catalog.reuse import ScenarioReuse
from ..catalog.service import ScenarioCatalog
from ..contracts import PrincipalRef, ScenarioBlueprint
from ..contracts.base import SfxRecord
from ..dossier.assembler import DossierAssembler
from ..dossier.export import DossierExportService
from ..dossier.models import DossierRequest
from ..dossier.operations import DOSSIER_ASSEMBLE, DOSSIER_EXPORT, DossierExportRequest, dossier_handlers
from ..mission.control import MissionControlService
from ..mission.operations import MISSION_OPERATIONS, MissionCommand, load_mission_command, mission_handlers
from ..persistence import MissionStore
from ..value.operations import VALUE_INPUTS, VALUE_OPERATIONS, value_handlers, value_loader
from ..value.service import ScenarioValueService
from .catalog import SfxOperation
from .customer_map_doors import CUSTOMER_MAP_OPERATIONS
from .layer import OperationHandler, SfxResult
from .lifecycle_read import LIFECYCLE_READ, LifecycleQuery, read_lifecycle
from .measurement_doors import MEASUREMENT_OPERATIONS
from .monitoring_doors import MONITORING_OPERATIONS
from .policy import SfxRequestContext
from .portfolio_doors import PORTFOLIO_OPERATIONS
from .ports import SfxPorts, bound
from .proposal_doors import PROPOSAL_OPERATIONS
from .scheduling_doors import SCHEDULING_OPERATIONS
from .support import Operation, actor_of, human_approver, scope_of, stored_record, workspace_of

Handlers = Callable[[SfxPorts, SfxRequestContext], Mapping[str, OperationHandler]]


def _grants(ports: SfxPorts) -> AutonomyGrantService:
    records = bound(ports.records, "records")
    return AutonomyGrantService(
        records=records,
        missions=MissionStore(records),
        approvals=bound(ports.approvals, "approvals"),
        clock=ports.clock,
    )


def _autonomy(ports: SfxPorts, context: SfxRequestContext) -> Mapping[str, OperationHandler]:
    scope = scope_of(context, workspace_of(context))

    def contributors(payload: GrantRequest) -> tuple[PrincipalRef, ...]:
        records = bound(ports.records, "records")
        blueprint = stored_record(records, scope, payload.scenario_id, payload.blueprint_ref, ScenarioBlueprint)
        return blueprint_contributors(records, scope, blueprint)

    return autonomy_handlers(
        _grants(ports),
        scope=scope,
        human=partial(human_approver, context, scope.tenant_id),
        contributors=contributors,
    )


def _mission(ports: SfxPorts, context: SfxRequestContext) -> Mapping[str, OperationHandler]:
    scope = scope_of(context, workspace_of(context))
    control = MissionControlService(records=bound(ports.records, "records"), grants=_grants(ports), clock=ports.clock)
    return mission_handlers(
        control, scope=scope, human=partial(human_approver, context, scope.tenant_id), actor=actor_of(context)
    )


def _catalog(ports: SfxPorts, context: SfxRequestContext) -> Mapping[str, OperationHandler]:
    records = bound(ports.records, "records")
    catalog = ScenarioCatalog(records)
    return catalog_handlers(
        catalog,
        ScenarioReuse(records, catalog),
        actor=partial(actor_of, context),
        clock=ports.clock,
        door=context.door,
    )


def _dossier(ports: SfxPorts, context: SfxRequestContext) -> Mapping[str, OperationHandler]:
    records = bound(ports.records, "records")
    return dossier_handlers(
        DossierAssembler(records),
        DossierExportService(records, bound(ports.approvals, "approvals")),
        actor=partial(actor_of, context),
        clock=ports.clock,
    )


def _value(ports: SfxPorts, context: SfxRequestContext) -> Mapping[str, OperationHandler]:
    service = ScenarioValueService(records=bound(ports.records, "records"), measurements=ports.business_measurements)
    return value_handlers(
        service, scope=scope_of(context, workspace_of(context)), principal=actor_of(context), clock=ports.clock
    )


def _operation(
    descriptor: SfxOperation,
    input_type: type[BaseModel],
    load: Callable[[bytes], Any],
    handlers: Handlers,
    derived: type[SfxRecord] | None = None,
) -> Operation:
    def handle(ports: SfxPorts, payload: Any, context: SfxRequestContext) -> SfxResult:
        run = handlers(ports, context)[descriptor.operation_id].run
        assert run is not None
        return run(payload)

    return Operation(descriptor, input_type, load, handle, derived=None if derived is None else ((), derived))


_CATALOG_INPUTS = (
    (CATALOG_LIST, CatalogListRequest),
    (CATALOG_LOOKUP, CatalogLookupRequest),
    (CATALOG_LIST_PACKAGE, CatalogListPackageRequest),
    (CATALOG_SET_STATE, CatalogSetStateRequest),
    (SCENARIO_CLONE, ScenarioCloneRequest),
)
_DOSSIER_INPUTS = ((DOSSIER_ASSEMBLE, DossierRequest), (DOSSIER_EXPORT, DossierExportRequest))

PACKAGE_OPERATIONS: tuple[Operation, ...] = (
    *(
        _operation(
            item,
            AUTONOMY_INPUTS[item.operation_id],
            autonomy_loader(item.operation_id),
            _autonomy,
            AUTONOMY_INPUTS[item.operation_id],
        )
        for item in AUTONOMY_OPERATIONS
    ),
    *(_operation(item, MissionCommand, load_mission_command, _mission, MissionCommand) for item in MISSION_OPERATIONS),
    Operation(
        LIFECYCLE_READ,
        LifecycleQuery,
        request_loader(LifecycleQuery),
        read_lifecycle,
        derived=((), LifecycleQuery),
    ),
    *(_operation(item, record, request_loader(record), _catalog, record) for item, record in _CATALOG_INPUTS),
    *(_operation(item, record, request_loader(record), _dossier, record) for item, record in _DOSSIER_INPUTS),
    *(
        _operation(
            item,
            VALUE_INPUTS[item.operation_id],
            value_loader(item.operation_id),
            _value,
            VALUE_INPUTS[item.operation_id],
        )
        for item in VALUE_OPERATIONS
    ),
    *PORTFOLIO_OPERATIONS,
    *PROPOSAL_OPERATIONS,
    *MEASUREMENT_OPERATIONS,
    *CUSTOMER_MAP_OPERATIONS,
    *SCHEDULING_OPERATIONS,
    *MONITORING_OPERATIONS,
)
