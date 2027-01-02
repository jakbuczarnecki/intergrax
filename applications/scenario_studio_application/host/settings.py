# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

from intergrax.applications._shared.settings_loader import (
    ApplicationSettingsEnvHost,
    EnvReader,
)
from intergrax.applications.contracts.settings import IntergraxApplicationSettingsBase


@dataclass(frozen=True, kw_only=True)
class ScenarioStudioApplicationSettings(ApplicationSettingsEnvHost, IntergraxApplicationSettingsBase):
    """Environment for scenario_studio_application (``SCENARIO_STUDIO_*``)."""

    env_prefix: ClassVar[str] = "SCENARIO_STUDIO_"
    route_prefix: str = "/v1/scenario_studio"
    #: The one tenant this host serves; required to start and by the local operator commands.
    host_tenant_id: str = ""
    backend_port: int = 8097
    include_mcp: bool = True
    #: Integration slug of the identity provider that verifies bearer tokens; required to start.
    identity_provider: str | None = None
    #: Audience a bearer token must name; required with ``identity_provider``. The platform adapter
    #: asks the provider whether the token is valid, not whether it was issued for this application.
    token_audience: str | None = None
    #: Exact browser origins; empty means no cross-origin access. ``*`` is refused.
    cors_allow_origins: frozenset[str] = field(default_factory=frozenset)
    #: Directory of the durable local stores; unset leaves every stored operation unbound.
    data_dir: str | None = None
    #: Directory of generated trees; unset leaves engineering, safety and sandbox unbound.
    workspace_root: str | None = None
    #: Principal that engineering jobs are assigned to and run as.
    job_worker_principal_id: str | None = None
    #: JSON ``SandboxBudgets``; unset leaves safety judgement and sandbox runs unconfigured.
    sandbox_budgets: str | None = None
    #: Authority level of safety judgement and sandbox runs: ``L1`` or ``L2``.
    sandbox_authority_level: str = "L2"
    #: Source checkout whose commit a sandbox run is measured against.
    measurement_repo_root: str | None = None
    #: ``microsoft-defender``; unset leaves uploaded sources quarantined.
    malware_scanner: str | None = None
    #: Directory of the built web client; unset means ``web/dist``. No build there: no web client.
    web_dist_dir: str | None = None
    #: Workspaces whose diagnosis schedules the host runs; empty runs no schedule.
    schedule_workspaces: frozenset[str] = field(default_factory=frozenset)
    #: Seconds between two cycles of the worker.
    worker_interval_seconds: int = 5
    #: File or directory of TEST admission decisions the operator wrote; set, the LAB hosting is composed.
    test_admission_decisions: str | None = None

    def require_host_tenant(self) -> str:
        """The host tenant; there is no default and a blank one is refused."""
        tenant_id = self.host_tenant_id.strip()
        if not tenant_id:
            raise RuntimeError("scenario_studio_application serves one tenant: set SCENARIO_STUDIO_HOST_TENANT_ID")
        return tenant_id

    @classmethod
    def _load_app_env(cls, env: EnvReader) -> dict[str, object]:
        return {
            "host_tenant_id": (env.optional_str("HOST_TENANT_ID") or "").strip(),
            "identity_provider": env.optional_str("IDENTITY_PROVIDER"),
            "token_audience": env.optional_str("TOKEN_AUDIENCE"),
            "cors_allow_origins": env.csv_set("CORS_ALLOW_ORIGINS"),
            "data_dir": env.optional_str("DATA_DIR"),
            "workspace_root": env.optional_str("WORKSPACE_ROOT"),
            "job_worker_principal_id": env.optional_str("JOB_WORKER_PRINCIPAL_ID"),
            "sandbox_budgets": env.optional_str("SANDBOX_BUDGETS"),
            "sandbox_authority_level": env.optional_str("SANDBOX_AUTHORITY_LEVEL") or "L2",
            "measurement_repo_root": env.optional_str("MEASUREMENT_REPO_ROOT"),
            "malware_scanner": env.optional_str("MALWARE_SCANNER"),
            "web_dist_dir": env.optional_str("WEB_DIST_DIR"),
            "schedule_workspaces": env.csv_set("SCHEDULE_WORKSPACES"),
            "worker_interval_seconds": env.int("WORKER_INTERVAL_SECONDS", default=5),
            "test_admission_decisions": env.optional_str("TEST_ADMISSION_DECISIONS"),
        }
