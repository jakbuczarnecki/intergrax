# © Artur Czarnecki. All rights reserved.

"""Unified product observability dashboard wiring (AUDIT-IDEAL-5.3 / 21.3 / DIAG-FOUNDATION-2)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from fastapi import APIRouter, FastAPI

from intergrax.applications._shared.architecture_health_wiring import resolve_architecture_health_wiring
from intergrax.applications._shared.auditability_health_wiring import (
    HostAuditabilityHealthFacts,
    assert_host_auditability_health_valid,
    project_auditability_health_snapshot,
    project_host_auditability_health_facts_from_runtime,
)
from intergrax.applications._shared.compliance_profile_wiring import resolve_compliance_profile_wiring
from intergrax.applications._shared.diagnostic_assembly_resolver import DiagnosticAssemblyError
from intergrax.applications._shared.diagnostic_read_wiring import resolve_host_diagnostic_read_service
from intergrax.applications._shared.harness_host_runtime import HarnessHostRuntime
from intergrax.applications._shared.health_dashboard_wiring import (
    resolve_health_dashboard_wiring,
    resolve_health_dashboard_wiring_from_runtime,
)
from intergrax.applications._shared.product_observability_dashboard_routes import (
    create_product_observability_dashboard_router,
)
from intergrax.applications._shared.strategy_review_wiring import resolve_strategy_review_wiring
from intergrax.applications._shared.tenant_storage_wiring import tenant_storage_isolation_ready
from intergrax.applications.contracts.application_host import ApplicationProfile
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.runtime.diagnostics.diagnostic_read_service import DiagnosticReadService
from intergrax.runtime.diagnostics.problem_lifecycle import ProblemStatus
from intergrax.runtime.observability.product_observability_dashboard import (
    ArchitectureHealthPane,
    DiagnosticOperationsPane,
    GovernanceDashboardPane,
    ProductObservabilityDashboard,
    build_product_observability_dashboard,
)
from intergrax.runtime.task.host_tenant_gate import TenantBoundHostTaskExecution


@dataclass(frozen=True, slots=True)
class ProductObservabilityDashboardWiring:
    enabled: bool
    router: APIRouter | None
    dashboard: ProductObservabilityDashboard | None


def resolve_harness_operator_diagnostic_tenant_id(runtime: HarnessHostRuntime) -> str:
    """Canonical operator diagnostic tenant scope from harness host runtime authority."""
    tenant = (runtime.tenant_id or "").strip()
    if not tenant:
        raise DiagnosticAssemblyError(
            ("harness host runtime tenant_id is required for operator diagnostic read scope",),
        )
    return tenant


def _build_diagnostic_operations_pane(
    env: ApplicationEnvironmentProfile,
    diagnostic_read_service: DiagnosticReadService | None,
    *,
    operator_tenant_id: str | None = None,
    auditability_facts: HostAuditabilityHealthFacts | None = None,
) -> DiagnosticOperationsPane:
    """Project central diagnostic read capability for the host tenant scope."""
    if not env.observability_profile.diagnostics_pane_enabled:
        return DiagnosticOperationsPane(
            ready=False,
            problem_count=0,
            open_problem_count=0,
        )

    auditability = project_auditability_health_snapshot(auditability_facts) if auditability_facts is not None else None
    read_side_ready = diagnostic_read_service is not None
    if auditability is not None and not auditability.auditability_ready:
        return DiagnosticOperationsPane(
            ready=False,
            problem_count=0,
            open_problem_count=0,
        )
    if not read_side_ready:
        return DiagnosticOperationsPane(
            ready=False,
            problem_count=0,
            open_problem_count=0,
        )

    tenant_id = (operator_tenant_id or "").strip() or env.profile_id
    all_problems = diagnostic_read_service.list_problems(tenant_id=tenant_id)
    open_problems = diagnostic_read_service.list_problems(
        tenant_id=tenant_id,
        status=ProblemStatus.OPEN,
    )
    return DiagnosticOperationsPane(
        ready=True,
        problem_count=all_problems.total_count if all_problems.total_count is not None else all_problems.returned_count,
        open_problem_count=open_problems.total_count
        if open_problems.total_count is not None
        else open_problems.returned_count,
        problem_count_is_exact=all_problems.total_count is not None,
        open_problem_count_is_exact=open_problems.total_count is not None,
    )


def _build_dashboard(
    env: ApplicationEnvironmentProfile,
    *,
    repo_root: Path | None = None,
    diagnostic_read_service: DiagnosticReadService | None = None,
    operator_tenant_id: str | None = None,
    auditability_facts: HostAuditabilityHealthFacts | None = None,
) -> ProductObservabilityDashboard | None:
    health_wiring = resolve_health_dashboard_wiring(
        env,
        auditability_facts=auditability_facts,
    )
    if not health_wiring.enabled or health_wiring.contract is None:
        return None

    architecture_wiring = resolve_architecture_health_wiring(env)
    compliance_wiring = resolve_compliance_profile_wiring(env)
    strategy_wiring = resolve_strategy_review_wiring(
        env,
        repo_root=repo_root or Path.cwd(),
    )

    modularity = 0.0
    debt_index = 0.0
    capability_count = 0
    if architecture_wiring.enabled and architecture_wiring.pipeline_report is not None:
        snapshots = architecture_wiring.pipeline_report.snapshots
        if snapshots:
            summary = snapshots[-1].report.summary
            modularity = summary.modularity_score
            debt_index = summary.architecture_debt_index
            capability_count = summary.nodes_total

    diagnostics = _build_diagnostic_operations_pane(
        env,
        diagnostic_read_service,
        operator_tenant_id=operator_tenant_id,
        auditability_facts=auditability_facts,
    )

    governance = GovernanceDashboardPane(
        compliance_profile_enabled=compliance_wiring.enabled,
        strategy_review_enabled=strategy_wiring.enabled,
        tenant_isolation_verified=tenant_storage_isolation_ready(env),
        policy_denial_rate=health_wiring.contract.governance.policy_denial_rate,
        prompt_approval_pending_count=health_wiring.contract.governance.prompt_approval_pending_count,
    )
    architecture = ArchitectureHealthPane(
        modularity_score=modularity,
        debt_index=debt_index,
        capability_count=capability_count,
    )
    return build_product_observability_dashboard(
        host_id=env.profile_id,
        governance=governance,
        health=health_wiring.contract,
        architecture=architecture,
        diagnostics=diagnostics,
    )


def resolve_product_observability_dashboard_wiring(
    env: ApplicationEnvironmentProfile,
    *,
    repo_root: Path | None = None,
    diagnostic_read_service: DiagnosticReadService | None = None,
    auditability_facts: HostAuditabilityHealthFacts | None = None,
) -> ProductObservabilityDashboardWiring:
    """Mount GOV-PROD.1 dashboard routes when product observability flags are enabled."""
    if env.application_profile is not ApplicationProfile.PRODUCT:
        return ProductObservabilityDashboardWiring(enabled=False, router=None, dashboard=None)

    obs = env.observability_profile
    gov = env.governance_profile
    if not obs.unified_observability_dashboard_enabled and not gov.governance_dashboard_enabled:
        return ProductObservabilityDashboardWiring(enabled=False, router=None, dashboard=None)

    dashboard = _build_dashboard(
        env,
        repo_root=repo_root,
        diagnostic_read_service=diagnostic_read_service,
        auditability_facts=auditability_facts,
    )
    if dashboard is None:
        return ProductObservabilityDashboardWiring(enabled=False, router=None, dashboard=None)

    return ProductObservabilityDashboardWiring(
        enabled=True,
        router=create_product_observability_dashboard_router(dashboard=dashboard, enabled=True),
        dashboard=dashboard,
    )


def _diagnostics_pane_requires_read_service(env: ApplicationEnvironmentProfile) -> bool:
    return env.observability_profile.diagnostics_pane_enabled


def _resolve_diagnostic_read_side_ready(
    runtime: HarnessHostRuntime,
    diagnostic_read_service: DiagnosticReadService | None,
) -> bool:
    if not _diagnostics_pane_requires_read_service(runtime.environment):
        return True
    return diagnostic_read_service is not None


def wire_harness_product_observability_dashboard(
    app: FastAPI,
    *,
    runtime: HarnessHostRuntime,
    repo_root: Path | None = None,
) -> ProductObservabilityDashboardWiring:
    """
    Mount GOV-PROD.1 dashboard routes on a Tier-3 product harness host.

    When ``diagnostics_pane_enabled`` is true, wires the central ``DiagnosticReadService``
    from shared platform persistence on the same harness runtime — no dashboard-local stores.
    """
    env = runtime.environment
    operator_tenant_id: str | None = None
    diagnostic_read_service: DiagnosticReadService | None = None
    if _diagnostics_pane_requires_read_service(env):
        operator_tenant_id = resolve_harness_operator_diagnostic_tenant_id(runtime)
        try:
            diagnostic_read_service = resolve_host_diagnostic_read_service(runtime)
        except ValueError as exc:
            raise DiagnosticAssemblyError((str(exc),)) from exc

    read_side_ready = _resolve_diagnostic_read_side_ready(runtime, diagnostic_read_service)
    auditability_facts = project_host_auditability_health_facts_from_runtime(
        runtime,
        diagnostic_read_side_ready=read_side_ready,
    )
    if env.application_profile is ApplicationProfile.PRODUCT:
        assert_host_auditability_health_valid(auditability_facts, env)
    health_wiring = resolve_health_dashboard_wiring_from_runtime(
        runtime,
        diagnostic_read_side_ready=read_side_ready,
    )
    bound = getattr(runtime, "execution", None)
    if not health_wiring.enabled or health_wiring.contract is None:
        wiring = ProductObservabilityDashboardWiring(enabled=False, router=None, dashboard=None)
    else:
        dashboard = _build_dashboard(
            env,
            repo_root=repo_root,
            diagnostic_read_service=diagnostic_read_service,
            operator_tenant_id=operator_tenant_id,
            auditability_facts=auditability_facts,
        )
        if dashboard is None:
            wiring = ProductObservabilityDashboardWiring(enabled=False, router=None, dashboard=None)
        else:
            wiring = ProductObservabilityDashboardWiring(
                enabled=True,
                router=create_product_observability_dashboard_router(
                    dashboard=dashboard,
                    enabled=True,
                    host_tenant_id=(bound.host_tenant_id if isinstance(bound, TenantBoundHostTaskExecution) else ""),
                    operator_tenant_id=runtime.tenant_id or "",
                ),
                dashboard=dashboard,
            )

    if wiring.enabled and wiring.router is not None:
        app.include_router(wiring.router)
    return wiring
