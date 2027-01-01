# © Artur Czarnecki. All rights reserved.

"""HTTP routes for GOV-PROD.1 unified product observability dashboard."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from intergrax.applications._shared.checkpoint_introspection_routes import resolve_read_tenant_id
from intergrax.http_auth.harness_auth import require_harness_api_key, resolve_harness_authenticated_principal
from intergrax.http_auth.harness_principal import HarnessAuthenticatedPrincipal
from intergrax.runtime.observability.product_observability_dashboard import ProductObservabilityDashboard


def _require_authenticated_tenant(
    request: Request,
    principal: HarnessAuthenticatedPrincipal | None = Depends(resolve_harness_authenticated_principal),
) -> None:
    resolve_read_tenant_id(request, None, principal=principal, fails_closed=True)


# The dashboard is mounted on product hosts only, so its data reads always need a verified tenant.
_TENANT_READ = [Depends(require_harness_api_key), Depends(_require_authenticated_tenant)]


def create_product_observability_dashboard_router(
    *,
    dashboard: ProductObservabilityDashboard,
    enabled: bool = True,
) -> APIRouter:
    router = APIRouter(prefix="/ops/dashboard", tags=["observability-dashboard"])

    @router.get("/health")
    def dashboard_health() -> dict[str, str]:
        if not enabled:
            return {"status": "disabled"}
        return {"status": "ok", "host_id": dashboard.host_id}

    @router.get("/unified", dependencies=_TENANT_READ)
    def unified_dashboard() -> dict[str, object]:
        if not enabled:
            return {"enabled": False}
        return {"enabled": True, "dashboard": dashboard.model_dump()}

    @router.get("/governance", dependencies=_TENANT_READ)
    def governance_dashboard() -> dict[str, object]:
        if not enabled:
            return {"enabled": False}
        return {"enabled": True, "governance": dashboard.governance.model_dump()}

    return router
