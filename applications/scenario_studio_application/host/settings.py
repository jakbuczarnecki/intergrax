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
    backend_port: int = 8097
    include_mcp: bool = True
    #: Integration slug of the identity provider that verifies bearer tokens; required to start.
    identity_provider: str | None = None
    #: Exact browser origins; empty means no cross-origin access. ``*`` is refused.
    cors_allow_origins: frozenset[str] = field(default_factory=frozenset)
    #: Directory of generated trees; unset leaves engineering, safety and sandbox unbound.
    workspace_root: str | None = None
    #: Principal that engineering jobs are assigned to and run as.
    job_worker_principal_id: str | None = None

    @classmethod
    def _load_app_env(cls, env: EnvReader) -> dict[str, object]:
        return {
            "identity_provider": env.optional_str("IDENTITY_PROVIDER"),
            "cors_allow_origins": env.csv_set("CORS_ALLOW_ORIGINS"),
            "workspace_root": env.optional_str("WORKSPACE_ROOT"),
            "job_worker_principal_id": env.optional_str("JOB_WORKER_PRINCIPAL_ID"),
        }
