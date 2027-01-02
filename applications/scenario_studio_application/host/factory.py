# © Artur Czarnecki. All rights reserved.

"""LAB host: platform harness runtime, ``ApiConfig -> create_app`` and the SFX doors.

API v1 and MCP are generated from the operation catalog and call ``scenario_factory.services``;
the host holds no SFX semantics. No agent or harness run route is mounted.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from pathlib import Path

from agents.scenario_factory.services.operations import build_service_layer
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from intergrax.applications._shared.harness_host_runtime import build_harness_host_runtime
from intergrax.applications._shared.startup_resource_release import (
    register_startup_failure_release,
    releases_resources_on_startup_failure,
)
from intergrax.applications._shared.workspace_cleanup_wiring import apply_lifespans, build_factory_lifespans
from intergrax.contracts.api_environment import ApiEnvironment
from intergrax.fastapi_core.app_factory import create_app
from intergrax.fastapi_core.auth.providers.jwt.provider import JwtAuthProvider
from intergrax.fastapi_core.config import ApiConfig
from intergrax.integrations.contracts.identity_provider import IdentityProviderBackend

from scenario_studio_application.host.composition import (
    StudioResources,
    compose_ports,
    with_deployments,
    with_rediagnosis_starter,
)
from scenario_studio_application.host.identity import IdentityProviderJwtVerifier, build_harness_auth
from scenario_studio_application.host.language_model import NOT_CONFIGURED, resolve_discovery_model
from scenario_studio_application.host.malware import MICROSOFT_DEFENDER, build_malware_scanner
from scenario_studio_application.host.mcp_address import McpMountPathMiddleware
from scenario_studio_application.host.resources import build_host_resources
from scenario_studio_application.host.settings import ScenarioStudioApplicationSettings
from scenario_studio_application.host.spa_mount import DEFAULT_WEB_DIST_DIR, mount_studio_spa
from scenario_studio_application.manifest import build_scenario_studio_manifest
from scenario_studio_application.operation.config import checked_settings
from scenario_studio_application.operation.health import register_readiness
from scenario_studio_application.operation.host_worker import compose_host_worker, host_readiness
from scenario_studio_application.operation.store_access import open_data_dir
from scenario_studio_application.operation.worker import ScenarioHosting, SupervisedLoop
from scenario_studio_application.serving.api_v1 import register_sfx_routes

_LOGGER = logging.getLogger(__name__)


def _closing(close: Callable[[], None] | None) -> Callable[[FastAPI], AbstractAsyncContextManager[None]]:
    """Close the resources this host built itself; resources passed in belong to the caller."""

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            if close is not None:
                close()

    return lifespan


def _both(close: Callable[[], None], release: Callable[[], None] | None) -> Callable[[], None]:
    def closing() -> None:
        try:
            close()
        finally:
            if release is not None:
                release()

    return closing


def _running(loop: SupervisedLoop) -> Callable[[FastAPI], AbstractAsyncContextManager[None]]:
    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        loop.start()
        try:
            yield
        finally:
            if not await asyncio.to_thread(loop.stop):
                _LOGGER.error("scenario studio worker did not stop in time; its job keeps its lease")

    return lifespan


@releases_resources_on_startup_failure
def create_scenario_studio_application(
    *,
    settings: ScenarioStudioApplicationSettings | None = None,
    resources: StudioResources | None = None,
    identity_provider: IdentityProviderBackend | None = None,
    hosting: ScenarioHosting | None = None,
) -> FastAPI:
    """Build the host of one tenant; a configuration it cannot serve safely is refused.

    Refused: a non-DEV (LAB) environment, ``*`` CORS, no identity provider, no host tenant, and an
    API key that names another tenant or several.
    """
    # Settings of the environment are checked as a whole; a settings object is the caller's statement.
    settings = settings or checked_settings()
    if settings.environment is not ApiEnvironment.DEV:
        raise RuntimeError("scenario_studio_application runs in LAB only")
    if any("*" in origin for origin in settings.cors_allow_origins):
        raise RuntimeError("SCENARIO_STUDIO_CORS_ALLOW_ORIGINS takes exact origins, never a wildcard")
    tenant_id = settings.require_host_tenant()
    malware_scanner = build_malware_scanner(settings.malware_scanner)
    if malware_scanner is None:
        _LOGGER.warning(
            "scenario studio not configured: malware scanner: SCENARIO_STUDIO_MALWARE_SCANNER is not set "
            "(%s); every uploaded source stays quarantined",
            MICROSOFT_DEFENDER,
        )
    manifest = build_scenario_studio_manifest()
    environment = manifest.environment
    if environment is None:
        raise RuntimeError("the scenario_studio manifest declares no environment")
    discovery_model = resolve_discovery_model(environment, tenant_id=tenant_id)
    if discovery_model is None:
        _LOGGER.warning("scenario studio not configured: %s", NOT_CONFIGURED)
    runtime = build_harness_host_runtime(
        manifest,
        environment,
        settings=settings,
        # Binds tool wiring and the execution gate. ``tenant_id`` would also bind memory and RAG,
        # which this host does not serve; its one model use, discovery, resolves its own adapter.
        execution_tenant_id=tenant_id,
        sandbox_session_tenant_id=tenant_id,
        use_in_memory_trace=True,
    )
    harness_auth = build_harness_auth(
        environment,
        identity_provider_slug=settings.identity_provider,
        token_audience=settings.token_audience,
        identity_provider=identity_provider,
    )
    assert harness_auth.identity_provider is not None
    # The host's only API key takes its tenant from INTERGRAX_HARNESS_TENANT_ID; a list is another tenant too.
    if harness_auth.api_key_principal_tenant_id not in (None, tenant_id):
        raise RuntimeError(
            "scenario_studio_application serves one tenant: INTERGRAX_HARNESS_TENANT_ID, the tenant of the "
            "API key, must be unset or equal SCENARIO_STUDIO_HOST_TENANT_ID"
        )
    app = create_app(
        ApiConfig(
            environment=settings.environment,
            cors_allow_origins=settings.cors_allow_origins,
            auth_provider=JwtAuthProvider(IdentityProviderJwtVerifier(harness_auth.identity_provider)),
        )
    )
    app.title = manifest.name
    if settings.cors_allow_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=sorted(settings.cors_allow_origins),
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["Authorization", "Content-Type", "X-Api-Key"],
        )
    close_resources: Callable[[], None] | None = None
    if resources is None:
        release = None
        if settings.data_dir is not None:
            # Before any store is opened: no start during a backup, restore or upgrade.
            release = open_data_dir(settings.data_dir)
            register_startup_failure_release(release)
        built = build_host_resources(settings, environment)
        resources = built.resources
        register_startup_failure_release(built.close)
        close_resources = _both(built.close, release)
        for gap in built.unbound:
            _LOGGER.warning("scenario studio not configured: %s", gap)
        if settings.data_dir is not None:
            _LOGGER.info(
                "scenario studio approvals: a member approves only after the local command "
                "python -m scenario_studio_application.host.approval_rights "
                "--tenant T --workspace W --principal P"
            )
    ports = compose_ports(
        resources,
        workspace_root=settings.workspace_root,
        job_worker_principal_id=settings.job_worker_principal_id,
        sandbox_budgets=settings.sandbox_budgets,
        sandbox_authority_level=settings.sandbox_authority_level,
        measurement_repo_root=settings.measurement_repo_root,
        malware_scanner=malware_scanner,
        discovery_model=discovery_model,
        host_tenant_id=tenant_id,
    )
    worker_state, loop = compose_host_worker(settings, resources, ports, hosting, tenant_id=tenant_id)
    ports = with_rediagnosis_starter(ports, worker_state.starter)
    ports = with_deployments(ports, worker_state.deployments)
    layer = build_service_layer(ports)
    register_sfx_routes(app, layer, harness_auth, host_tenant_id=tenant_id)
    app.state.scenario_studio_worker = worker_state
    register_readiness(
        app,
        host_readiness(
            settings,
            resources,
            ports,
            environment.integration_profile,
            model_bound=discovery_model is not None,
            scanner_bound=malware_scanner is not None,
            worker=worker_state,
            loop=loop,
        ),
    )
    mount_studio_spa(
        app,
        Path(settings.web_dist_dir) if settings.web_dist_dir else DEFAULT_WEB_DIST_DIR,
        reserved_paths=(settings.mcp_mount_path,),
    )
    # Entered first, so the repositories close last: after everything that uses them has stopped.
    lifespans = [_closing(close_resources), *build_factory_lifespans(runtime)]
    if loop is not None:
        # Entered after the repositories, so the loop has stopped before they close.
        lifespans.append(_running(loop))
    if not settings.include_mcp:
        apply_lifespans(app, *lifespans)
        return app

    from intergrax.applications._shared.mcp_host_mount import couple_mcp_fastmcp_on_harness_host

    from scenario_studio_application.mcp.server import build_sfx_mcp_server

    mcp = build_sfx_mcp_server(
        layer=layer,
        harness_auth=harness_auth,
        host_tenant_id=tenant_id,
        host_execution=runtime.execution,
        registry=runtime.registry,
    )
    host = couple_mcp_fastmcp_on_harness_host(
        app,
        mcp,
        runtime=runtime,
        env=environment,
        mount_path=settings.mcp_mount_path,
        extra_lifespans=list(lifespans),
    )
    host.add_middleware(McpMountPathMiddleware, mount_path=settings.mcp_mount_path)
    return host
