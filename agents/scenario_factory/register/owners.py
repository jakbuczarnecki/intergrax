# © Artur Czarnecki. All rights reserved.

"""Who at the customer owns a scenario: declared once, changed by a newer version."""

from __future__ import annotations

from datetime import datetime

from pydantic import ValidationError

from ..contracts import PrincipalRef
from ..persistence import LifecycleStore, SfxArtifactStore, SfxScope, sfx_artifact_id
from ..persistence.scope import SCENARIO_OWNER_KIND
from .contracts import ScenarioOwnerDeclaration
from .errors import RegisterRefused


def declare_owner(
    records: SfxArtifactStore,
    scope: SfxScope,
    *,
    scenario_id: str,
    work_item_id: str,
    customer_owner: PrincipalRef,
    actor: PrincipalRef,
    at: datetime,
) -> ScenarioOwnerDeclaration:
    if LifecycleStore(records).current(scope, scenario_id) is None:
        raise RegisterRefused("sfx.register.unknown_scenario", f"scenario {scenario_id} does not exist; create it")
    artifact_id = sfx_artifact_id(scenario_id, SCENARIO_OWNER_KIND)
    current = records.current(scope, artifact_id, ScenarioOwnerDeclaration)
    if current is not None and current.customer_owner == customer_owner:
        return current
    try:
        record = ScenarioOwnerDeclaration.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=work_item_id,
            scenario_id=scenario_id,
            artifact_id=artifact_id,
            version=1 if current is None else current.version + 1,
            created_at=at,
            created_by=actor,
            customer_owner=customer_owner,
        )
    except ValidationError as error:
        raise RegisterRefused("sfx.register.invalid_owner", f"customer_owner: {error.errors()[0]['msg']}") from error
    records.append_envelope(scope, record)
    return record
