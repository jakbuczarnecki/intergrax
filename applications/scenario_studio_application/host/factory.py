# © Artur Czarnecki. All rights reserved.

"""LAB host: platform harness runtime and ``ApiConfig -> create_app``.

No agent or harness run route is mounted and the host holds no SFX semantics. Doors added later
call ``scenario_factory.services``; API v1 needs a real JWT verifier, never a no-op one.
"""

from __future__ import annotations

from fastapi import FastAPI
from intergrax.applications._shared.harness_host_runtime import build_harness_host_runtime
from intergrax.applications._shared.startup_resource_release import releases_resources_on_startup_failure
from intergrax.applications._shared.workspace_cleanup_wiring import apply_lifespans, build_factory_lifespans
from intergrax.contracts.api_environment import ApiEnvironment
from intergrax.fastapi_core.app_factory import create_app
from intergrax.fastapi_core.config import ApiConfig

from scenario_studio_application.host.settings import ScenarioStudioApplicationSettings
from scenario_studio_application.manifest import build_scenario_studio_manifest


@releases_resources_on_startup_failure
def create_scenario_studio_application(
    *,
    settings: ScenarioStudioApplicationSettings | None = None,
) -> FastAPI:
    """Build the host; any environment other than DEV (LAB) is refused."""
    settings = settings or ScenarioStudioApplicationSettings.from_env()
    if settings.environment is not ApiEnvironment.DEV:
        raise RuntimeError("scenario_studio_application runs in LAB only")
    manifest = build_scenario_studio_manifest()
    environment = manifest.environment
    if environment is None:
        raise RuntimeError("the scenario_studio manifest declares no environment")
    runtime = build_harness_host_runtime(
        manifest,
        environment,
        settings=settings,
        use_in_memory_trace=True,
    )
    app = create_app(ApiConfig(environment=settings.environment))
    app.title = manifest.name
    apply_lifespans(app, *build_factory_lifespans(runtime))
    return app
