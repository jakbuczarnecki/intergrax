# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from intergrax.applications._shared.harness_registry_authority import HarnessHostRegistryAuthorityError
from intergrax.applications._shared.production_execution_continuation_store import (
    open_production_execution_continuation_state_store,
)
from intergrax.applications._shared.production_host_composition import (
    StrictProductionAsgiPlaceholder,
    bootstrap_production_registry_projection,
)
from intergrax.applications._shared.production_process_composition import (
    ProductionProcessComposition,
    create_reference_production_process_composition,
)
from intergrax.applications._shared.reference_production_governance_wiring import (
    wire_governed_reference_production_launcher,
)
from intergrax.applications._shared.reference_runtime_materialization import (
    prepare_reference_runtime_materialization,
)
from intergrax.applications._shared.registry_projection_input_bundle import (
    reference_admission_mutation_id,
)

from research_application.host.environment_profile import (
    ResearchHostConfigurationError,
    build_research_environment_profile,
)
from research_application.host.factory import create_research_backend_app
from research_application.host.reference_lifecycle_input import build_research_reference_lifecycle_input
from research_application.host.settings import ResearchBackendSettings
from research_application.manifest import RESEARCH_APPLICATION_MANIFEST

load_dotenv()

_STRICT_RUN_MESSAGE = (
    "Research STRICT production requires explicit lifecycle deploy/activate before serving. "
    "Use run_reference_production() or wire ReferenceProductionLifecycleLauncher with "
    "build_research_reference_lifecycle_input(), then create_research_process_app("
    "process_composition=...) with the same composition."
)


def create_research_process_app(
    *,
    process_composition: ProductionProcessComposition,
) -> FastAPI:
    """Build the Research STRICT production host from an activated process composition."""
    manifest = RESEARCH_APPLICATION_MANIFEST
    settings = ResearchBackendSettings.from_env()
    env = build_research_environment_profile(settings)
    return create_research_backend_app(
        settings=settings,
        registry_projection=bootstrap_production_registry_projection(
            application_id=manifest.app_id,
            application_environment_id=env.profile_id,
            stores=process_composition.agent_platform_runtime.stores,
        ),
        process_composition=process_composition,
    )


def create_app(
    *,
    process_composition: ProductionProcessComposition | None = None,
) -> FastAPI:
    """Uvicorn factory entrypoint; requires an activated process composition."""
    if process_composition is None:
        raise HarnessHostRegistryAuthorityError(_STRICT_RUN_MESSAGE)
    return create_research_process_app(process_composition=process_composition)


app = StrictProductionAsgiPlaceholder(application_package="research_application")


def run_reference_production() -> None:
    """Explicit reference path: lifecycle deploy/activate then serve on one composition."""
    import uvicorn

    settings = ResearchBackendSettings.from_env()
    if not settings.continuation_state_file:
        raise ResearchHostConfigurationError("Research reference production requires RESEARCH_CONTINUATION_STATE_FILE.")
    continuation_store = open_production_execution_continuation_state_store(
        Path(settings.continuation_state_file),
        missing_file_policy="empty",
    )
    composition = create_reference_production_process_composition(
        execution_continuation_state_store=continuation_store,
    )
    projection_input, activation_request = build_research_reference_lifecycle_input()
    env = build_research_environment_profile(settings)
    launcher, governance = wire_governed_reference_production_launcher(composition, env)
    prepare_reference_runtime_materialization(
        composition.agent_platform_runtime.stores,
        projection_input,
        artifact_locator=activation_request.artifact_locator,
    )
    launcher.deploy_and_activate(
        projection_input,
        activation_request,
        principal=governance.principal,
        admission_mutation_id=reference_admission_mutation_id(projection_input.runtime_revision.runtime_revision_id),
    )
    host = os.environ.get("RESEARCH_BACKEND_HOST", "127.0.0.1")
    port = int(os.environ.get("RESEARCH_BACKEND_PORT", "8010"))
    try:
        uvicorn.run(
            create_research_process_app(process_composition=composition),
            host=host,
            port=port,
            reload=False,
        )
    finally:
        continuation_store.close()


def run() -> None:
    import sys

    if os.environ.get("RESEARCH_REFERENCE_PRODUCTION", "").strip().lower() in {"1", "true", "yes"}:
        run_reference_production()
        return
    print(_STRICT_RUN_MESSAGE, file=sys.stderr)
    raise SystemExit(1)


if __name__ == "__main__":
    run()
