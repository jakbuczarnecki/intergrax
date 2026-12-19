# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Tier-3 application plugin wiring."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI

from intergrax.applications._shared.fastapi_lifespan import LifespanFn, apply_lifespans
from intergrax.contracts.host_orchestration_application_wiring_target import (
    HostOrchestrationPluginBootstrapTarget,
)
from intergrax.runtime.plugins.bootstrap import PluginBootstrapResult, bootstrap_runtime_plugins
from intergrax.runtime.plugins.contract import RuntimePlugin

__all__ = [
    "PluginBootstrapResult",
    "attach_plugin_shutdown",
    "bootstrap_application_plugins",
]


def bootstrap_application_plugins(
    plugins: list[RuntimePlugin],
    *,
    orchestration_host: HostOrchestrationPluginBootstrapTarget,
) -> PluginBootstrapResult:
    """Wire runtime plugins against a composed orchestration host."""
    return bootstrap_runtime_plugins(
        plugins,
        event_bus=orchestration_host.event_bus,
    )


def make_plugin_shutdown_lifespan(callbacks: list[Callable[[], None]]) -> LifespanFn:
    """Lifespan that runs plugin shutdown callbacks on application teardown."""

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            # One failing callback must not keep the later ones (and their owned threads) from running.
            errors: list[BaseException] = []
            for callback in callbacks:
                try:
                    callback()
                except BaseException as exc:
                    errors.append(exc)
            if len(errors) == 1:
                raise errors[0]
            if errors:
                from intergrax.applications._shared.process_lifecycle_resource_cleanup import (
                    raise_grouped_exceptions,
                )

                raise_grouped_exceptions("errors while running plugin shutdown callbacks", errors)

    return _lifespan


def attach_plugin_shutdown(app: FastAPI, callbacks: list[Callable[[], None]]) -> None:
    """Register plugin shutdown hooks on a FastAPI app."""
    if not callbacks:
        return
    apply_lifespans(app, make_plugin_shutdown_lifespan(callbacks))
