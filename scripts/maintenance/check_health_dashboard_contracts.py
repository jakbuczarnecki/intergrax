#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.

"""AUDIT-IDEAL-21.2 / DIAG-FOUNDATION-2 — health dashboard contracts."""

from __future__ import annotations

import os
import secrets
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for path in (REPO_ROOT, REPO_ROOT / "agents", REPO_ROOT / "applications"):
    path_text = str(path)
    if path_text not in sys.path:
        sys.path.insert(0, path_text)

# ruff: noqa: E402

from intergrax.applications._shared.diagnostic_read_wiring import resolve_host_diagnostic_read_service
from intergrax.applications._shared.harness_host_runtime import (
    HarnessHostRuntime,
    build_harness_host_runtime,
)
from intergrax.applications._shared.health_dashboard_wiring import (
    resolve_health_dashboard_wiring_from_runtime,
)
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.contracts.execution_mode import ExecutionMode


def _build_product_runtime_for_gate(temp_dir: Path) -> HarnessHostRuntime:
    from intergrax.applications._shared.harness_registry_authority import RegistryAssemblyMode
    from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
    from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
    from intergrax.runtime.registry.agent_registry import AgentRegistry

    from echo.echo_agent import EchoAgent

    # A product host fails closed without these composition inputs. The gate emits no
    # telemetry and issues no cursor that outlives the process, so a closed loopback
    # port and an ephemeral secret satisfy the contracts.
    os.environ.setdefault("INTERGRAX_DIAGNOSTIC_PROBLEM_LIST_CURSOR_SECRET", secrets.token_hex(32))
    # The strict product composition refuses to start without a critical-action signing secret. The gate uses a
    # random process-local one (never logged, never written to disk); an operator value wins.
    os.environ.setdefault("INTERGRAX_CRITICAL_ACTION_SIGNING_KEY", "dash-gate-" + secrets.token_urlsafe(32))

    environment = ApplicationEnvironmentProfile.product_defaults(profile_id="health.dashboard.gate")
    environment.execution_mode = ExecutionMode.BALANCED
    environment.observability_profile = environment.observability_profile.model_copy(
        update={
            "otel_enabled": False,
            "otlp_export_endpoint": "http://127.0.0.1:0/v1/logs",
        },
    )
    if environment.sandbox is not None:
        sandbox_root = temp_dir / "sandbox"
        sandbox_root.mkdir(parents=True, exist_ok=True)
        environment = environment.model_copy(
            update={"sandbox": environment.sandbox.model_copy(update={"root": sandbox_root})},
        )
    manifest = ApplicationManifest.lab(
        app_id="health_dashboard_gate",
        name="Health Dashboard Gate Host",
        route_prefix="/v1/health_dashboard_gate",
        env_prefix="HEALTH_DASHBOARD_GATE_",
        agents=[AgentBinding.mount(EchoAgent, contract_id="echo", capabilities=["echo.basic"])],
        environment=environment,
    )
    registry = AgentRegistry()
    registry.register(EchoAgent())
    return build_harness_host_runtime(
        manifest,
        environment,
        registry=registry,
        registry_assembly_mode=RegistryAssemblyMode.MANIFEST_DEVELOPMENT,
        document_store=InMemoryDocumentStore(),
        tenant_id="health-dashboard-gate-tenant",
        trace_db_path=temp_dir / "trace.db",
        runtime_events_db_path=temp_dir / "events.db",
    )


def main() -> int:
    # Cleanup errors are ignored: Windows keeps SQLite files locked until process exit.
    with tempfile.TemporaryDirectory(prefix="health-dashboard-gate-", ignore_cleanup_errors=True) as temp_dir:
        runtime = _build_product_runtime_for_gate(Path(temp_dir))
        try:
            return _check_health_dashboard(runtime)
        finally:
            runtime.close()


def _check_health_dashboard(runtime: HarnessHostRuntime) -> int:
    try:
        resolve_host_diagnostic_read_service(runtime)
    except ValueError as exc:
        print(f"product host diagnostic read side unavailable: {exc}", file=sys.stderr)
        return 1
    wiring = resolve_health_dashboard_wiring_from_runtime(
        runtime,
        diagnostic_read_side_ready=True,
    )
    if not wiring.enabled:
        print("product host must enable health dashboard contracts", file=sys.stderr)
        return 1
    contract = wiring.contract
    if contract is None:
        print("health dashboard contract missing", file=sys.stderr)
        return 1
    if contract.governance.tenant_isolation_verified is not True:
        print("governance health must verify tenant isolation on product hosts", file=sys.stderr)
        return 1
    auditability = contract.auditability
    if not auditability.auditability_ready:
        print("product host auditability must be ready when diagnostics are attached", file=sys.stderr)
        return 1
    if not auditability.diagnostics_attached:
        print("product host health must reflect attached diagnostic wiring", file=sys.stderr)
        return 1
    print("OK: health dashboard contracts (quality/governance/cost/auditability)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
