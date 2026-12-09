# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import asyncio
import os
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from intergrax.applications._shared.harness_registry_authority import HarnessHostRegistryAuthorityError
from intergrax.applications._shared.hosted_asgi_exit_status import raise_on_failed_hosted_run
from intergrax.applications._shared.hosted_asgi_serving import run_hosted_asgi_application
from intergrax.applications._shared.memory_builtin_qualification import (
    qualify_builtin_sqlite_memory_providers,
)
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
from intergrax.applications._shared.reference_host_capability_composition import (
    build_reference_host_application_composition,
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
from intergrax.memory.contracts.provider_admission_evidence import (
    MemoryProviderAdmissionEvidenceContext,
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


def _qualify_reference_memory_providers() -> MemoryProviderAdmissionEvidenceContext:
    """Run the real built-in SQLite memory proofs; failed proofs stay fail-closed."""
    with tempfile.TemporaryDirectory(prefix="research-memory-qualification-", ignore_cleanup_errors=True) as root:
        result = asyncio.run(
            qualify_builtin_sqlite_memory_providers(
                Path(root),
                qualification_run_id=f"research-reference-{uuid.uuid4().hex}",
                reference_time_iso=datetime.now(UTC).isoformat(),
            ),
        )
    return result.admission_evidence


def run_reference_production() -> None:
    """Explicit reference path: lifecycle deploy/activate then serve on one composition."""
    settings = ResearchBackendSettings.from_env()
    if not settings.continuation_state_file:
        raise ResearchHostConfigurationError("Research reference production requires RESEARCH_CONTINUATION_STATE_FILE.")
    continuation_store = open_production_execution_continuation_state_store(
        Path(settings.continuation_state_file),
        missing_file_policy="empty",
    )
    env = build_research_environment_profile(settings)
    composition = create_reference_production_process_composition(
        application_composition=build_reference_host_application_composition(
            env,
            application_id=RESEARCH_APPLICATION_MANIFEST.app_id,
        ),
        execution_continuation_state_store=continuation_store,
        memory_admission_evidence=_qualify_reference_memory_providers(),
    )
    projection_input, activation_request = build_research_reference_lifecycle_input(
        memory_admission_evidence=composition.memory_admission_evidence,
    )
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
        result = run_hosted_asgi_application(
            application_id="research",
            app_factory=lambda: create_research_process_app(process_composition=composition),
            bind_host=host,
            bind_port=port,
        )
    finally:
        continuation_store.close()
    raise_on_failed_hosted_run(result)


def run() -> None:
    import sys

    if os.environ.get("RESEARCH_REFERENCE_PRODUCTION", "").strip().lower() in {"1", "true", "yes"}:
        run_reference_production()
        return
    print(_STRICT_RUN_MESSAGE, file=sys.stderr)
    raise SystemExit(1)


if __name__ == "__main__":
    run()
