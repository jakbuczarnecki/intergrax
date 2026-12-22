# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from intergrax.fastapi_core.auth.provider import AuthProvider
from intergrax.fastapi_core.auth.providers.api_key.provider import ApiKeyAuthProvider
from intergrax.fastapi_core.auth.providers.compose.provider import CompositeAuthProvider
from intergrax.fastapi_core.auth.providers.no_auth import NoAuthProvider
from intergrax.fastapi_core.budget.noop_policy import NoOpBudgetPolicy
from intergrax.fastapi_core.budget.policy import BudgetPolicy
from intergrax.fastapi_core.config import ApiConfig, ApiEnvironment
from intergrax.fastapi_core.errors.handlers import global_exception_handler
from intergrax.fastapi_core.errors.untrusted_task_state import register_untrusted_task_state_handler
from intergrax.fastapi_core.execution.adapters.adapter import ExecutionAdapter
from intergrax.fastapi_core.execution.adapters.default_adapter import DefaultExecutionAdapter
from intergrax.fastapi_core.middleware.request_context import RequestContextMiddleware
from intergrax.fastapi_core.rate_limit.dependency import NoOpRateLimitPolicy
from intergrax.fastapi_core.rate_limit.policy import RateLimitPolicy
from intergrax.fastapi_core.routers.health import health_router
from intergrax.fastapi_core.runs.default_service import DefaultRunService
from intergrax.fastapi_core.runs.router import runs_router
from intergrax.fastapi_core.runs.service import RunService
from intergrax.fastapi_core.runs.store_base import RunStore
from intergrax.fastapi_core.runs.store_memory import InMemoryRunStore


def build_execution_adapter_shutdown_lifespan(
    shutdown_adapter: ExecutionAdapter,
):
    """Lifespan that shuts down a factory-owned execution adapter exactly once."""

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            shutdown_adapter.shutdown(wait=False)

    return _lifespan


def create_app(config: ApiConfig) -> FastAPI:
    """
    Application factory for Intergrax FastAPI Core.

    Notes:
    - Must remain side-effect free (no implicit global initialization).
    - All dependencies are wired explicitly (DI style).
    """
    config.validate()

    is_prod: bool = config.environment == ApiEnvironment.PROD

    run_store = config.run_store if config.run_store is not None else InMemoryRunStore()

    shutdown_adapter: ExecutionAdapter | None = None
    if config.run_service is not None:
        run_service = config.run_service
    else:
        execution_adapter = (
            config.execution_adapter if config.execution_adapter is not None else DefaultExecutionAdapter()
        )
        run_service = DefaultRunService(
            run_store,
            execution_adapter,
        )
        shutdown_adapter = config.execution_adapter if config.execution_adapter is not None else execution_adapter

    lifespan = build_execution_adapter_shutdown_lifespan(shutdown_adapter) if shutdown_adapter is not None else None

    app = FastAPI(
        title="Intergrax Service",
        version="0.1.0",
        docs_url=None if is_prod else "/docs",
        redoc_url=None if is_prod else "/redoc",
        openapi_url=None if is_prod else "/openapi.json",
        lifespan=lifespan,
    )

    # --- Core middleware & handlers ---
    app.add_middleware(RequestContextMiddleware)
    app.add_exception_handler(Exception, global_exception_handler)
    register_untrusted_task_state_handler(app)

    # --- Routers ---
    app.include_router(health_router)
    app.include_router(runs_router)

    # --- Rate limiting ---
    if config.rate_limit_policy is not None:
        rate_limit_policy = config.rate_limit_policy
    else:
        rate_limit_policy = NoOpRateLimitPolicy()
    app.dependency_overrides[RateLimitPolicy] = lambda: rate_limit_policy

    # --- Budget policy ---
    if config.budget_policy is not None:
        budget_policy = config.budget_policy
    else:
        budget_policy = NoOpBudgetPolicy()

    app.dependency_overrides[BudgetPolicy] = lambda: budget_policy

    app.dependency_overrides[RunStore] = lambda: run_store
    app.dependency_overrides[RunService] = lambda: run_service

    # --- Auth provider wiring ---
    auth_providers: list[AuthProvider] = []

    # Explicit override (advanced / tests / enterprise)
    if config.auth_provider is not None:
        auth_providers.append(config.auth_provider)

    # API key auth (now implemented)
    if config.api_key_config is not None:
        auth_providers.append(ApiKeyAuthProvider(config.api_key_config))

    if not auth_providers:
        auth_provider = NoAuthProvider()
    elif len(auth_providers) == 1:
        auth_provider = auth_providers[0]
    else:
        auth_provider = CompositeAuthProvider(auth_providers)

    app.state.auth_provider = auth_provider
    app.dependency_overrides[AuthProvider] = lambda: auth_provider

    return app
