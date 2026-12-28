# © Artur Czarnecki. All rights reserved.

"""``sfx.lifecycle_read``: the lifecycle stream of one scenario and its specification verdicts.

A read of records their owners wrote; the chain is verified by the lifecycle store and
nothing is persisted here.
"""

from __future__ import annotations

from typing import ClassVar, Final, Literal

from ..contracts import ArrayOf, Identifier, ScenarioLifecycleRecord, SfxRecord
from ..persistence import LifecycleStore, SfxNotFound
from ..specification.validation_record import SpecificationValidationRecord, validation_history
from .catalog import SfxOperation
from .errors import SfxError
from .layer import SfxResult
from .policy import SfxRequestContext
from .ports import SfxPorts, bound
from .support import scope_of

LIFECYCLE_READ: Final = SfxOperation(
    operation_id="sfx.lifecycle_read",
    level="L0",
    modes=("ASSISTED", "MANUAL"),
    offline=False,
    writes_shared_state=False,
)


class LifecycleQuery(SfxRecord):
    SCHEMA_ID: ClassVar[str] = "sfx.lifecycle_query.v1"

    schema_version: Literal["sfx.lifecycle_query.v1"]
    tenant_id: Identifier
    workspace_id: Identifier
    scenario_id: Identifier


class LifecycleStreamView(SfxRecord):
    """Derived view; not an authority and never persisted."""

    SCHEMA_ID: ClassVar[str] = "sfx.lifecycle_stream.v1"

    schema_version: Literal["sfx.lifecycle_stream.v1"]
    tenant_id: Identifier
    workspace_id: Identifier
    scenario_id: Identifier
    events: ArrayOf[ScenarioLifecycleRecord]
    #: Oldest first; the first entry is the first-pass attempt.
    specification_validations: ArrayOf[SpecificationValidationRecord]


def read_lifecycle(ports: SfxPorts, query: LifecycleQuery, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, query.workspace_id)
    if query.tenant_id != scope.tenant_id:
        raise SfxError("sfx.lifecycle.tenant", "the query belongs to another tenant", pointer="/tenant_id")
    records = bound(ports.records, "records")
    events = LifecycleStore(records).history(scope, query.scenario_id)
    validations = validation_history(records, scope, query.scenario_id)
    if not events and not validations:
        raise SfxNotFound("the scenario has no lifecycle stream in the caller scope")
    view = LifecycleStreamView.sealed(
        tenant_id=scope.tenant_id,
        workspace_id=scope.workspace_id,
        scenario_id=query.scenario_id,
        events=events,
        specification_validations=validations,
    )
    return SfxResult(
        LIFECYCLE_READ.operation_id, view.SCHEMA_ID, view.canonical_digest, view.model_dump(mode="json"), None
    )
