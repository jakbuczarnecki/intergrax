# © Artur Czarnecki. All rights reserved.

"""Integration setup plan (CON-06): sandbox adapters and secret references only."""

from __future__ import annotations

import re
from datetime import datetime

from intergrax.core.security.secret_safety import is_secret_shaped_string

from ..contracts import (
    BusinessScenarioSpecification,
    IntegrationSetup,
    IntegrationSetupPlan,
    PrincipalRef,
    ScenarioBlueprint,
)
from .errors import BlueprintError
from .profile import SANDBOX_ADAPTER_KINDS
from .scope import require_same_scope

_SECRET_REF = re.compile(r"^secretref:[a-z0-9_-]+(/[A-Za-z0-9_-]+)+$")
_MAX_SECRET_REF_SEGMENT = 64


def _require_reference(value: str) -> None:
    segments = value.partition(":")[2].split("/")
    if (
        not _SECRET_REF.match(value)
        or any(len(segment) > _MAX_SECRET_REF_SEGMENT for segment in segments)
        or any(is_secret_shaped_string(segment) for segment in segments)
    ):
        # The rejected text may be a pasted secret: it is never echoed.
        raise BlueprintError(
            "a secret is given only as secretref:<scope>/<name>",
            code="sfx.integration.not_a_secret_reference",
        )


def compose_integration_plan(
    specification: BusinessScenarioSpecification,
    blueprint: ScenarioBlueprint,
    integrations: tuple[IntegrationSetup, ...],
    *,
    artifact_id: str,
    version: int,
    created_at: datetime,
    created_by: PrincipalRef,
) -> IntegrationSetupPlan:
    """Plan exactly the specified integrations on sandbox adapters with egress denied."""
    require_same_scope(specification, blueprint)
    if blueprint.specification_ref != specification.artifact_ref():
        raise BlueprintError(
            "the blueprint composes another specification version",
            code="sfx.integration.stale_blueprint",
        )
    required = sorted(item.integration_id for item in specification.integrations_required)
    planned = sorted(item.integration_id for item in integrations)
    if required != planned:
        raise BlueprintError(
            f"planned integrations {planned} do not match the required {required}",
            code="sfx.integration.coverage",
        )
    for setup in integrations:
        if setup.kind not in SANDBOX_ADAPTER_KINDS:
            raise BlueprintError(
                f"adapter kind {setup.kind} is outside the sandbox profile",
                code="sfx.integration.kind",
            )
        if setup.network_egress.mode != "DENY_ALL":
            raise BlueprintError("the sandbox denies all egress", code="sfx.integration.open_egress")
        for key, value in setup.settings.items():
            if isinstance(value, str) and is_secret_shaped_string(value, key=key):
                raise BlueprintError(
                    f"setting {key!r} holds a secret-shaped value",
                    code="sfx.integration.secret_value",
                )
        if is_secret_shaped_string(setup.adapter_ref):
            raise BlueprintError("adapter_ref holds a secret-shaped value", code="sfx.integration.secret_value")
        for binding in setup.secret_refs:
            _require_reference(binding.secret_ref)
    return IntegrationSetupPlan.sealed(
        tenant_id=blueprint.tenant_id,
        workspace_id=blueprint.workspace_id,
        work_item_id=blueprint.work_item_id,
        scenario_id=blueprint.scenario_id,
        artifact_id=artifact_id,
        version=version,
        created_at=created_at,
        created_by=created_by,
        blueprint_ref=blueprint.artifact_ref(),
        integrations=tuple(integrations),
    )
