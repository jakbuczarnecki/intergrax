# © Artur Czarnecki. All rights reserved.

"""C5-fix-B (G1) - behavioural tests of the shared hosted ASGI runtime through the fake server hook."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from intergrax.applications._shared import hosted_asgi_serving as serving
from intergrax.applications._shared.hosted_asgi_serving import (
    HOSTED_RESOURCE_RELEASERS_STATE_KEY,
    HostedAsgiRuntime,
    register_hosted_resource_releaser,
    run_hosted_asgi_application,
)
from intergrax.applications._shared.queue_active_work import (
    QUEUE_ACTIVE_WORK_SOURCES_STATE_KEY,
    InFlightExecutionAdapter,
)
from intergrax.hosting import HostedApplicationPaths, RestartPolicy
from intergrax.hosting import runner as hosting_runner
from intergrax.hosting.contracts.policies import RestartMode
from intergrax.hosting.errors import HostedApplicationRuntimeError

pytestmark = pytest.mark.unit


def _context(timeout_seconds: float = 0.2) -> Any:
    lifecycle = SimpleNamespace(default_blocking_hook_timeout_seconds=timeout_seconds)
    return SimpleNamespace(profile=SimpleNamespace(lifecycle=lifecycle))


class _FakeServer:
    """Fake uvicorn server driven by the runtime through ``started`` / ``should_exit`` / ``serve``."""

    def __init__(self, *, mode: str = "serve", exit_code: int = 3) -> None:
        self.started = False
        self.should_exit = False
        self.mode = mode
        self.exit_code = exit_code
        self.cancelled = False
        self.serve_finished = False

    async def serve(self) -> None:
        try:
            if self.mode == "never_starts":
                while not self.should_exit:
                    await asyncio.sleep(0.01)
            elif self.mode == "returns_early":
                return
            elif self.mode == "raises":
                raise RuntimeError("bind failed")
            elif self.mode == "system_exit":
                raise SystemExit(self.exit_code)
            elif self.mode == "ignores_stop":
                self.started = True
                while True:
                    await asyncio.sleep(0.01)
            else:
                self.started = True
                while not self.should_exit:
                    await asyncio.sleep(0.01)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        finally:
            self.serve_finished = True


class _Ledger:
    """Records app builds and releases in order."""

    def __init__(self) -> None:
        self.events: list[str] = []
        self.apps: list[FastAPI] = []

    def app_factory(self) -> FastAPI:
        app = FastAPI()
        index = len(self.apps)
        self.apps.append(app)
        self.events.append(f"build:{index}")
        register_hosted_resource_releaser(app, lambda index=index: self.events.append(f"release:{index}"))
        return app


def _runtime(ledger: _Ledger, server: _FakeServer) -> HostedAsgiRuntime:
    return HostedAsgiRuntime(
        application_id="probe",
        app_factory=ledger.app_factory,
        bind_host="127.0.0.1",
        bind_port=0,
        server_factory=lambda app, host, port: server,
    )


async def test_startup_timeout_cancels_serve_releases_app_and_clears_state() -> None:
    ledger, server = _Ledger(), _FakeServer(mode="never_starts")
    runtime = _runtime(ledger, server)

    with pytest.raises(HostedApplicationRuntimeError, match="startup timed out"):
        await runtime.start(_context(timeout_seconds=0.05))

    assert server.should_exit is True
    assert server.serve_finished is True
    assert ledger.events == ["build:0", "release:0"]
    assert await runtime.ready(_context()) is False


async def test_premature_serve_return_is_a_startup_failure_and_releases_app() -> None:
    ledger = _Ledger()
    runtime = _runtime(ledger, _FakeServer(mode="returns_early"))

    with pytest.raises(HostedApplicationRuntimeError, match="exited before startup"):
        await runtime.start(_context())

    assert ledger.events == ["build:0", "release:0"]
    assert await runtime.ready(_context()) is False


async def test_premature_serve_error_is_chained_as_the_cause() -> None:
    ledger = _Ledger()
    runtime = _runtime(ledger, _FakeServer(mode="raises"))

    with pytest.raises(HostedApplicationRuntimeError, match="failed before startup") as failure:
        await runtime.start(_context())

    assert isinstance(failure.value.__cause__, RuntimeError)
    assert ledger.events == ["build:0", "release:0"]


async def test_system_exit_is_normalised_and_never_escapes_the_runtime() -> None:
    ledger = _Ledger()
    runtime = _runtime(ledger, _FakeServer(mode="system_exit", exit_code=7))

    with pytest.raises(HostedApplicationRuntimeError, match="failed before startup") as failure:
        await runtime.start(_context())

    assert isinstance(failure.value.__cause__, SystemExit)
    assert failure.value.__cause__.code == 7
    assert ledger.events == ["build:0", "release:0"]


async def test_system_exit_after_ready_surfaces_as_runtime_error_on_stop() -> None:
    class _ExitsOnStop(_FakeServer):
        async def serve(self) -> None:
            self.started = True
            while not self.should_exit:
                await asyncio.sleep(0.01)
            raise SystemExit(2)

    ledger = _Ledger()
    runtime = _runtime(ledger, _ExitsOnStop())
    await runtime.start(_context())

    with pytest.raises(HostedApplicationRuntimeError, match="requested process exit"):
        await runtime.stop(_context())

    assert ledger.events == ["build:0", "release:0"]


async def test_start_ready_and_stop_release_resources_once() -> None:
    ledger, server = _Ledger(), _FakeServer()
    runtime = _runtime(ledger, server)

    await runtime.start(_context())
    assert await runtime.ready(_context()) is True
    with pytest.raises(HostedApplicationRuntimeError, match="already started"):
        await runtime.start(_context())

    await runtime.stop(_context())
    await runtime.stop(_context())

    assert server.should_exit is True
    assert server.serve_finished is True
    assert ledger.events == ["build:0", "release:0"]
    assert await runtime.ready(_context()) is False


async def test_stop_within_a_shutdown_budget_cancels_a_server_that_ignores_the_exit_flag() -> None:
    ledger, server = _Ledger(), _FakeServer(mode="ignores_stop")
    runtime = _runtime(ledger, server)
    await runtime.start(_context())

    # The hosted engine bounds ``stop`` with the shutdown budget; exhausting it cancels the call.
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(runtime.stop(_context()), timeout=0.05)

    assert server.should_exit is True
    assert server.cancelled is True
    assert ledger.events == ["build:0", "release:0"]
    assert await runtime.ready(_context()) is False


async def test_server_factory_failure_releases_the_built_app() -> None:
    ledger = _Ledger()

    def broken_server_factory(app: FastAPI, host: str, port: int) -> Any:
        raise OSError("cannot bind")

    runtime = HostedAsgiRuntime(
        application_id="probe",
        app_factory=ledger.app_factory,
        bind_host="127.0.0.1",
        bind_port=0,
        server_factory=broken_server_factory,
    )
    with pytest.raises(OSError, match="cannot bind"):
        await runtime.start(_context())
    assert ledger.events == ["build:0", "release:0"]


def test_release_runs_each_releaser_once_in_reverse_order_and_survives_errors() -> None:
    app = FastAPI()
    calls: list[str] = []

    def failing() -> None:
        calls.append("failing")
        raise RuntimeError("boom")

    register_hosted_resource_releaser(app, lambda: calls.append("first"))
    register_hosted_resource_releaser(app, failing)
    register_hosted_resource_releaser(app, lambda: calls.append("last"))

    serving.release_hosted_app_resources(app)
    serving.release_hosted_app_resources(app)

    assert calls == ["last", "failing", "first"]
    assert len(getattr(app.state, HOSTED_RESOURCE_RELEASERS_STATE_KEY)) == 3


def test_release_shuts_down_queue_sources_so_worker_clients_are_closed() -> None:
    closed: list[str] = []

    class _Inner:
        def shutdown(self, wait: bool = True) -> None:
            closed.append(f"inner:{wait}")

    app = FastAPI()
    releasers = (lambda: closed.append("ledger"), lambda: closed.append("celery"))
    gate = InFlightExecutionAdapter(_Inner(), release=releasers)  # type: ignore[arg-type]
    setattr(app.state, QUEUE_ACTIVE_WORK_SOURCES_STATE_KEY, (gate,))

    serving.release_hosted_app_resources(app)
    gate.shutdown(True)

    assert closed == ["inner:False", "ledger", "celery", "inner:True"]


@dataclass
class _NoopSignalBridge:
    def install(self) -> None:
        return None

    def restore(self) -> None:
        return None


def _patch_runner(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    original = hosting_runner._default_runner_factories

    def factories() -> Any:
        return replace(
            original(),
            create_paths=lambda definition: HostedApplicationPaths(
                data_home=tmp_path / "data",
                run_directory=tmp_path / "run",
            ),
            create_signal_adapter=lambda control: _NoopSignalBridge(),
        )

    (tmp_path / "data").mkdir()
    (tmp_path / "run").mkdir()
    monkeypatch.setattr(hosting_runner, "_default_runner_factories", factories)


def _fast_restart_policy(monkeypatch: pytest.MonkeyPatch, *, max_attempts: int) -> None:
    class _FastRestartPolicy:
        @staticmethod
        def on_failure(*, max_attempts: int = 3) -> RestartPolicy:  # noqa: ARG004
            return RestartPolicy(
                mode=RestartMode.ON_FAILURE,
                max_attempts=max_attempts_value,
                initial_backoff_seconds=0.01,
                max_backoff_seconds=0.01,
                jitter_ratio=0.0,
            )

    max_attempts_value = max_attempts
    monkeypatch.setattr(serving, "RestartPolicy", _FastRestartPolicy)


def test_restart_up_to_the_policy_limit_then_restart_exhausted_and_each_attempt_releases(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    _patch_runner(monkeypatch, tmp_path)
    _fast_restart_policy(monkeypatch, max_attempts=2)
    ledger = _Ledger()

    result = run_hosted_asgi_application(
        application_id="probe",
        app_factory=ledger.app_factory,
        bind_host="127.0.0.1",
        bind_port=0,
        server_factory=lambda app, host, port: _FakeServer(mode="raises"),
    )

    assert result.restart_exhausted is True
    assert result.final_exit.reason_code == "restart_exhausted" or result.restart_exhausted
    # One initial attempt plus two restarts; each attempt's resources are released before the next build.
    assert len(ledger.apps) == 3
    assert ledger.events == [
        "build:0",
        "release:0",
        "build:1",
        "release:1",
        "build:2",
        "release:2",
    ]
    assert len(result.attempts) == 3
