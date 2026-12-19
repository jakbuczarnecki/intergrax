# © Artur Czarnecki. All rights reserved.

"""Shared governed hosted serving for Tier-3 FastAPI applications (ARCH-FREEZE FRZ-PRD-05).

One generic ``HostedApplicationRuntime`` adapter plus profile builder so an application serves
through ``run_hosted_application`` (lifecycle, startup failure release, shutdown budget) instead of
a direct ``uvicorn.run``. Bind host and port are supplied by the application; the application owns
its loopback default.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import Protocol, runtime_checkable

import uvicorn
from fastapi import FastAPI

from intergrax.applications._shared.queue_active_work import (
    QUEUE_ACTIVE_WORK_SOURCES_STATE_KEY,
    DeferredAppActiveWorkController,
)
from intergrax.hosting import (
    HostedApplicationComponentHealth,
    HostedApplicationComponentState,
    HostedApplicationContext,
    HostedApplicationSupervisorResult,
    run_hosted_application,
)
from intergrax.hosting.contracts.components import HostedApplicationComponentRegistration
from intergrax.hosting.contracts.hooks import HostedApplicationHook, HostedApplicationHooks
from intergrax.hosting.contracts.policies import (
    InstancePolicy,
    LifecyclePolicy,
    RestartPolicy,
    ShutdownPolicy,
)
from intergrax.hosting.contracts.profile import HostedApplicationProfile
from intergrax.hosting.engine.ports import HostedApplicationRuntime
from intergrax.hosting.errors import HostedApplicationRuntimeError
from intergrax.utils.attribute_access import optional

_STARTUP_POLL_INTERVAL_SECONDS = 0.01
_LOGGER = logging.getLogger(__name__)

HOSTED_RESOURCE_RELEASERS_STATE_KEY = "hosted_resource_releasers"
"""``app.state`` key of extra release callables a built app registers for its own resources."""


@runtime_checkable
class HostedServer(Protocol):
    started: bool
    should_exit: bool

    async def serve(self) -> None: ...


ServerFactory = Callable[[FastAPI, str, int], HostedServer]


class _HostedServerProcessExit(HostedApplicationRuntimeError):
    """Normalized process-exit request raised by the embedded server."""


class _HostedUvicornServer(uvicorn.Server):
    """Uvicorn server that does not install process signal handlers."""

    @contextmanager
    def capture_signals(self) -> Iterator[None]:
        yield


def _default_server_factory(app: FastAPI, bind_host: str, bind_port: int) -> HostedServer:
    config = uvicorn.Config(app=app, host=bind_host, port=bind_port, reload=False, workers=1)
    return _HostedUvicornServer(config)


async def _serve_hosted_server(server: HostedServer) -> None:
    try:
        await server.serve()
    except SystemExit as exc:
        raise _HostedServerProcessExit("hosted server requested process exit") from exc


def register_hosted_resource_releaser(app: FastAPI, releaser: Callable[[], None]) -> None:
    """Register a callable the hosted runtime runs when this app instance is torn down.

    Every restart attempt builds a new app, so clients an app opens (queue, ledger, stores) are
    released when the attempt ends instead of leaking until process exit.
    """
    existing = tuple(optional(app.state, HOSTED_RESOURCE_RELEASERS_STATE_KEY, ()))
    # Literal attribute name equals HOSTED_RESOURCE_RELEASERS_STATE_KEY.
    app.state.hosted_resource_releasers = (*existing, releaser)


def release_hosted_app_resources(app: FastAPI) -> None:
    """Release the resources one built app instance owns; never raises, runs each release once."""
    state = app.state
    if optional(state, "_hosted_resources_released", False):
        return
    state._hosted_resources_released = True  # noqa: SLF001
    releasers: list[Callable[[], object]] = list(
        reversed(tuple(optional(state, HOSTED_RESOURCE_RELEASERS_STATE_KEY, ()))),
    )
    # Queue sources own the queue adapter and worker clients of the attempt (``shutdown`` is idempotent).
    for source in reversed(tuple(optional(state, QUEUE_ACTIVE_WORK_SOURCES_STATE_KEY, ()))):
        shutdown = optional(source, "shutdown", None)
        if callable(shutdown):
            releasers.append(lambda shutdown=shutdown: shutdown(False))
    for release in releasers:
        try:
            release()
        except Exception:  # noqa: BLE001 - release is best effort and must not mask the attempt outcome
            _LOGGER.warning("hosted application resource release failed", exc_info=True)


class HostedAsgiBoundary:
    """Required component proving before_ready hook completion for one application id."""

    def __init__(self, application_id: str) -> None:
        self._application_id = application_id
        self._state = HostedApplicationComponentState.CREATED
        self._started = False
        self._before_ready_verified = False
        self._last_transition_at: datetime | None = None

    @property
    def component_id(self) -> str:
        return f"{self._application_id}_hosting_boundary"

    def _validate(self, context: HostedApplicationContext) -> None:
        if context.application_id != self._application_id:
            raise RuntimeError("hosting boundary received unexpected application id")

    async def start(self, context: HostedApplicationContext) -> None:
        self._validate(context)
        if self._started:
            raise RuntimeError("hosting boundary already started")
        self._started = True
        self._before_ready_verified = False
        self._state = HostedApplicationComponentState.STARTING
        self._last_transition_at = context.clock.now()

    async def mark_before_ready(self, context: HostedApplicationContext) -> None:
        self._validate(context)
        if not self._started:
            raise RuntimeError("hosting boundary is not started")
        self._before_ready_verified = True
        self._state = HostedApplicationComponentState.READY
        self._last_transition_at = context.clock.now()

    async def health(self, context: HostedApplicationContext) -> HostedApplicationComponentHealth:
        ready = self._state is HostedApplicationComponentState.READY and self._before_ready_verified
        if self._state is HostedApplicationComponentState.CREATED:
            state, code, message = self._state, "not_started", "hosted boundary not started"
        elif self._state is HostedApplicationComponentState.STOPPED:
            state, code, message = self._state, "stopped", "hosted boundary stopped"
        elif ready:
            state, code, message = self._state, "hosted_boundary_ready", "before_ready hook completed"
        else:
            state = HostedApplicationComponentState.STARTING
            code, message = "waiting_before_ready", "waiting for before_ready hook"
        return HostedApplicationComponentHealth(
            component_id=self.component_id,
            enabled=True,
            required=True,
            state=state,
            healthy=self._state is not HostedApplicationComponentState.CREATED,
            ready=ready,
            detail_code=code,
            safe_message=message,
            last_transition_at=self._last_transition_at,
            last_check_at=context.clock.now(),
        )

    async def stop(self, context: HostedApplicationContext) -> None:
        self._validate(context)
        self._started = False
        self._before_ready_verified = False
        self._state = HostedApplicationComponentState.STOPPED
        self._last_transition_at = context.clock.now()


class HostedAsgiRuntime:
    """HostedApplicationRuntime wrapping one FastAPI app and an async Uvicorn serve task."""

    def __init__(
        self,
        *,
        application_id: str,
        app_factory: Callable[[], FastAPI],
        bind_host: str,
        bind_port: int,
        server_factory: ServerFactory | None = None,
    ) -> None:
        self._application_id = application_id
        self._app_factory = app_factory
        self._bind_host = bind_host
        self._bind_port = bind_port
        self._server_factory = server_factory or _default_server_factory
        self._app: FastAPI | None = None
        self._server: HostedServer | None = None
        self._serve_task: asyncio.Task[None] | None = None
        self._start_called = False
        self._started = False

    async def _release_app(self, app: FastAPI | None) -> None:
        if app is not None:
            await asyncio.to_thread(release_hosted_app_resources, app)

    def _clear_references(self) -> None:
        self._app = None
        self._server = None
        self._serve_task = None
        self._started = False

    async def start(self, context: HostedApplicationContext) -> None:
        if self._start_called:
            raise HostedApplicationRuntimeError(f"{self._application_id} hosted runtime already started")
        self._start_called = True
        app = self._app_factory()
        try:
            server = self._server_factory(app, self._bind_host, self._bind_port)
        except BaseException:
            await self._release_app(app)
            raise
        self._app = app
        self._server = server
        serve_task = asyncio.create_task(
            _serve_hosted_server(server),
            name=f"{self._application_id}-hosted-uvicorn-serve",
        )
        self._serve_task = serve_task
        timeout_seconds = context.profile.lifecycle.default_blocking_hook_timeout_seconds
        try:
            async with asyncio.timeout(timeout_seconds):
                while not server.started:
                    if serve_task.done():
                        await self._release_app(app)
                        self._raise_premature_startup_failure(serve_task)
                    await asyncio.sleep(_STARTUP_POLL_INTERVAL_SECONDS)
        except TimeoutError as exc:
            server.should_exit = True
            if not serve_task.done():
                serve_task.cancel()
            await asyncio.gather(serve_task, return_exceptions=True)
            await self._release_app(app)
            self._clear_references()
            raise HostedApplicationRuntimeError(f"{self._application_id} hosted server startup timed out") from exc
        self._started = True

    def _raise_premature_startup_failure(self, serve_task: asyncio.Task[None]) -> None:
        message = f"{self._application_id} hosted server failed before startup"
        try:
            exception = serve_task.exception()
        except asyncio.CancelledError as exc:
            self._clear_references()
            raise HostedApplicationRuntimeError(message) from exc
        self._clear_references()
        if exception is None:
            raise HostedApplicationRuntimeError(f"{self._application_id} hosted server exited before startup")
        cause: BaseException = exception
        if isinstance(exception, _HostedServerProcessExit) and exception.__cause__ is not None:
            cause = exception.__cause__
        raise HostedApplicationRuntimeError(message) from cause

    async def ready(self, context: HostedApplicationContext) -> bool:
        del context
        return (
            self._started
            and self._server is not None
            and self._serve_task is not None
            and not self._serve_task.done()
            and self._server.started
        )

    async def stop(self, context: HostedApplicationContext) -> None:
        del context
        if self._app is None and self._serve_task is None:
            return
        try:
            if self._server is not None:
                self._server.should_exit = True
            if self._serve_task is not None:
                await self._serve_task
        finally:
            await self._release_app(self._app)
            self._clear_references()


def build_hosted_asgi_profile(
    *,
    application_id: str,
    app_factory: Callable[[], FastAPI],
    bind_host: str,
    bind_port: int,
    server_factory: ServerFactory | None = None,
) -> HostedApplicationProfile:
    """Build the hosted profile for one FastAPI application."""
    factory_id = f"{application_id}_application.hosting.runtime_factory.v1"

    def runtime_factory(context: HostedApplicationContext) -> HostedApplicationRuntime:
        del context
        return HostedAsgiRuntime(
            application_id=application_id,
            app_factory=app_factory,
            bind_host=bind_host,
            bind_port=bind_port,
            server_factory=server_factory,
        )

    boundary = HostedAsgiBoundary(application_id)
    return HostedApplicationProfile(
        application_id=application_id,
        application_factory=runtime_factory,
        application_factory_id=factory_id,
        metadata={"product_id": application_id, "product_tier": "tier3", "runtime_kind": "fastapi_uvicorn"},
        hooks=HostedApplicationHooks(
            before_ready=(
                HostedApplicationHook(
                    hook_id=f"{application_id}_hosted_before_ready_boundary",
                    handler=boundary.mark_before_ready,
                    handler_id=f"{application_id}_application.hosting.before_ready_boundary.v1",
                    priority=0,
                    source_id=application_id,
                ),
            ),
        ),
        components=(
            HostedApplicationComponentRegistration(
                component=boundary,
                component_id=boundary.component_id,
                component_type_id=f"{application_id}_application.hosting.boundary_component.v1",
                enabled=True,
                required=True,
                dependencies=(),
            ),
        ),
        lifecycle=LifecyclePolicy.standard(),
        shutdown=ShutdownPolicy.standard(),
        restart=RestartPolicy.on_failure(max_attempts=3),
        instance=InstancePolicy.standard(),
    )


def run_hosted_asgi_application(
    *,
    application_id: str,
    app_factory: Callable[[], FastAPI],
    bind_host: str,
    bind_port: int,
    server_factory: ServerFactory | None = None,
) -> HostedApplicationSupervisorResult:
    """Serve one FastAPI application through the platform foreground hosted runner."""
    built: dict[str, FastAPI] = {}

    def capturing_app_factory() -> FastAPI:
        app = app_factory()
        built["app"] = app
        return app

    profile = build_hosted_asgi_profile(
        application_id=application_id,
        app_factory=capturing_app_factory,
        bind_host=bind_host,
        bind_port=bind_port,
        server_factory=server_factory,
    )
    # Queue active work registered on the built app (``app.state.queue_active_work_sources``) is
    # stopped, drained and cancelled by the hosted shutdown executor (WL-K1-A-07).
    return run_hosted_application(
        profile,
        active_work_controller_factory=lambda: DeferredAppActiveWorkController(lambda: built.get("app")),
    )
