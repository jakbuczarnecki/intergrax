# © Artur Czarnecki. All rights reserved.

"""HTTP routes for GOV-PROD.1 unified product observability dashboard."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, params

from intergrax.applications._shared.checkpoint_introspection_routes import resolve_read_tenant_id
from intergrax.http_auth.harness_auth import require_harness_api_key, resolve_harness_authenticated_principal
from intergrax.http_auth.harness_principal import HarnessAuthenticatedPrincipal
from intergrax.runtime.observability.product_observability_dashboard import ProductObservabilityDashboard
from intergrax.runtime.task.host_tenant_gate import HostTenantRefused, refuse_foreign_host_tenant


def _tenant_read_dependencies(host_tenant_id: str, operator_tenant_id: str) -> list[params.Depends]:
    """The dashboard is mounted on product hosts only, so its data reads always need a verified tenant.

    A host that serves one tenant refuses the others; a host composed without one compares nothing.
    ``operator_tenant_id`` owns the diagnostics the panes show, so that caller reads them too.
    """

    def _require_host_tenant(
        request: Request,
        principal: HarnessAuthenticatedPrincipal | None = Depends(resolve_harness_authenticated_principal),
    ) -> None:
        tenant_id = resolve_read_tenant_id(request, None, principal=principal, fails_closed=True)
        if operator_tenant_id and tenant_id == operator_tenant_id:
            return
        try:
            refuse_foreign_host_tenant(
                task_tenant_id=tenant_id or "",
                host_tenant_id=host_tenant_id,
                task_id=request.url.path,
            )
        except HostTenantRefused as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    return [Depends(require_harness_api_key), Depends(_require_host_tenant)]


def create_product_observability_dashboard_router(
    *,
    dashboard: ProductObservabilityDashboard,
    enabled: bool = True,
    host_tenant_id: str = "",
    operator_tenant_id: str = "",
) -> APIRouter:
    tenant_read = _tenant_read_dependencies(host_tenant_id.strip(), operator_tenant_id.strip())
    router = APIRouter(prefix="/ops/dashboard", tags=["observability-dashboard"])

    @router.get("/health")
    def dashboard_health() -> dict[str, str]:
        if not enabled:
            return {"status": "disabled"}
        return {"status": "ok", "host_id": dashboard.host_id}

    @router.get("/unified", dependencies=tenant_read)
    def unified_dashboard() -> dict[str, object]:
        if not enabled:
            return {"enabled": False}
        return {"enabled": True, "dashboard": dashboard.model_dump()}

    @router.get("/governance", dependencies=tenant_read)
    def governance_dashboard() -> dict[str, object]:
        if not enabled:
            return {"enabled": False}
        return {"enabled": True, "governance": dashboard.governance.model_dump()}

    return router
