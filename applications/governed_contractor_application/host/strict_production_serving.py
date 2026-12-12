# © Artur Czarnecki. All rights reserved.

"""Sanctioned Governed Contractor strict production ASGI entry (PROD-Q-R1-R7-D4)."""

from __future__ import annotations

from collections.abc import Callable

from fastapi import FastAPI
from intergrax.applications._shared.process_lifecycle_resource_cleanup import (
    cleanup_errors_from_close_failure,
    raise_primary_with_cleanup_errors,
)
from intergrax.applications._shared.startup_resource_release import releases_resources_on_startup_failure
from intergrax.applications._shared.strict_production_asgi_lifespan import (
    attach_strict_production_serving_lifespan,
)
from intergrax.applications._shared.strict_production_serving_launcher import (
    StrictProductionServingSession,
)

from governed_contractor_application.host.governed_contractor_host_runtime_composition import (
    GovernedContractorHostRuntimeComposition,
)
from governed_contractor_application.host.main import create_governed_contractor_process_app
from governed_contractor_application.host.settings import GovernedContractorBackendSettings


def _close_launcher_session_after_strict_production_asgi_startup_failure(
    session: StrictProductionServingSession,
    startup_exc: BaseException,
) -> None:
    if session._closed or session.lifecycle._process_closed:
        return
    try:
        session.close()
    except BaseException as cleanup_exc:
        cleanup_errors = cleanup_errors_from_close_failure(cleanup_exc)
        raise_primary_with_cleanup_errors(
            startup_exc,
            cleanup_errors,
            message=(
                "governed contractor strict production ASGI app initialization failed; "
                "errors while closing strict production serving session"
            ),
        )


@releases_resources_on_startup_failure
def create_governed_contractor_strict_production_asgi_app(
    session: StrictProductionServingSession,
    *,
    settings: GovernedContractorBackendSettings | None = None,
    host_runtime: GovernedContractorHostRuntimeComposition | None = None,
) -> FastAPI:
    """
    Build a traffic-ready GCA ASGI app from an opened strict production serving session.

    The session must already satisfy reconciliation, handoff binding, and admission wiring.
    """
    if not session.readiness.ready_for_traffic:
        raise ValueError(
            "strict production serving session is not ready for traffic; "
            "open via open_strict_production_serving_session first",
        )
    try:
        app = create_governed_contractor_process_app(
            process_composition=session.composition,
            production_governance=session.lifecycle.governance,
            settings=settings,
            host_runtime=host_runtime,
        )
    except BaseException as startup_exc:
        _close_launcher_session_after_strict_production_asgi_startup_failure(
            session,
            startup_exc,
        )
        raise
    try:
        return attach_strict_production_serving_lifespan(app, session)
    except BaseException as startup_exc:
        _close_launcher_session_after_strict_production_asgi_startup_failure(
            session,
            startup_exc,
        )
        raise


def build_governed_contractor_strict_production_uvicorn_factory(
    session: StrictProductionServingSession,
    *,
    settings: GovernedContractorBackendSettings | None = None,
    host_runtime: GovernedContractorHostRuntimeComposition | None = None,
) -> Callable[[], FastAPI]:
    """Uvicorn ``--factory`` entry that closes over one opened strict production session."""

    def _factory() -> FastAPI:
        return create_governed_contractor_strict_production_asgi_app(
            session,
            settings=settings,
            host_runtime=host_runtime,
        )

    return _factory


__all__ = [
    "build_governed_contractor_strict_production_uvicorn_factory",
    "create_governed_contractor_strict_production_asgi_app",
]
