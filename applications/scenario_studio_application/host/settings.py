# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from dataclasses import dataclass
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

    @classmethod
    def _load_app_env(cls, env: EnvReader) -> dict[str, object]:
        return {}
