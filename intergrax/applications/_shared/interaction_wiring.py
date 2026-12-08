# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Production Slack / Teams / lab interaction intake for Tier-3 hosts (§18, B.12)."""

from __future__ import annotations

import os
from collections.abc import Callable

from fastapi import HTTPException, Request, status

from intergrax.applications._shared.harness_auth import (
    resolve_harness_auth_state_from_app,
    resolve_harness_authenticated_principal,
)
from intergrax.applications._shared.task_control_wiring import TaskEnricher
from intergrax.applications._shared.wiring_posture import wiring_fails_closed
from intergrax.applications.contracts.application_host import ApplicationProfile
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.core.security.security_configuration import (
    INBOUND_VERIFIER_NONE_FORBIDDEN,
    LAB_OPT_IN_FORBIDDEN_IN_PRODUCT,
    SecurityConfigurationError,
)
from intergrax.integrations.contracts.base import LabSelectorOptIn
from intergrax.runtime.interactions.factory import (
    create_interaction_adapter,
    resolve_interaction_settings,
)
from intergrax.runtime.interactions.intake_service import InteractionIntakeService
from intergrax.runtime.interactions.task_executor import TaskExecutor
from intergrax.runtime.interactions.verification.factory import (
    ENV_INBOUND_VERIFIER,
    InboundVerifierMode,
    create_inbound_verifier,
)


def _fail_closed_intake_tenant(request: Request) -> str:
    """Tenant of an inbound request on a fail-closed host: verified principal, else host configuration."""
    if resolve_harness_auth_state_from_app(request.app) is not None:
        try:
            principal = resolve_harness_authenticated_principal(
                request,
                x_api_key=request.headers.get("x-api-key"),
                authorization=request.headers.get("authorization"),
            )
        except HTTPException as exc:
            # Vendor webhooks carry a signature (verified by the service), not harness credentials.
            if exc.status_code != status.HTTP_401_UNAUTHORIZED:
                raise
            principal = None
        if principal is not None:
            return principal.tenant_id
    configured = (os.environ.get("INTERGRAX_HARNESS_TENANT_ID") or "").strip()
    if configured:
        return configured
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="interaction_tenant_not_bound",
    )


def intake_tenant_authority(env: ApplicationEnvironmentProfile) -> Callable[[object], str] | None:
    """Request-to-tenant binding of an intake service; fail-closed hosts never take the client's value."""
    return _fail_closed_intake_tenant if wiring_fails_closed(env) else None


def wire_interaction_intake_service(
    *,
    env: ApplicationEnvironmentProfile,
    interaction_surface: str = "auto",
    task_executor: TaskExecutor | None = None,
    task_enricher: TaskEnricher | None = None,
    lab_opt_in: LabSelectorOptIn | None = None,
) -> InteractionIntakeService:
    """
    Build :class:`InteractionIntakeService` for ``POST /v1/interactions/intake``.

    ``interaction_surface`` follows ``LAB_INTERACTION_SURFACE`` semantics:
    ``auto`` | ``slack`` | ``teams`` | ``lab`` | ``lab_json``.
    """
    settings = resolve_interaction_settings(surface=interaction_surface)
    adapter = create_interaction_adapter(settings)

    if wiring_fails_closed(env):
        if lab_opt_in is not None:
            if env.application_profile is ApplicationProfile.PRODUCT:
                raise SecurityConfigurationError(
                    item="lab_opt_in",
                    reason_code=LAB_OPT_IN_FORBIDDEN_IN_PRODUCT,
                    message="laboratory opt-in is forbidden for PRODUCT application profile",
                )
            raise SecurityConfigurationError(
                item="lab_opt_in",
                reason_code=INBOUND_VERIFIER_NONE_FORBIDDEN,
                message="laboratory opt-in is forbidden under strict wiring posture",
            )
        verifier = create_inbound_verifier()
    else:
        derived_opt_in = lab_opt_in or LabSelectorOptIn(
            selector=InboundVerifierMode.NONE.value,
            reason="derived laboratory inbound verifier default for non-strict host wiring",
        )
        verifier = create_inbound_verifier(lab_opt_in=derived_opt_in)

    return InteractionIntakeService(
        task_executor=task_executor,
        adapter=adapter,
        verifier=verifier,
        task_enricher=task_enricher,
        tenant_authority=intake_tenant_authority(env),
    )


__all__ = [
    "ENV_INBOUND_VERIFIER",
    "intake_tenant_authority",
    "wire_interaction_intake_service",
]
