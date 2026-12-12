# © Artur Czarnecki. All rights reserved.

"""ECS-X-PRODV-R1 LKW-2: a running Slack turn is active work for the hosted shutdown (fake backend, no Slack)."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi import FastAPI
from intergrax.applications._shared.queue_active_work import DeferredAppActiveWorkController
from intergrax.background_tasks.active_work import ActiveWorkSource
from intergrax.integrations.contracts.base import HealthStatus
from intergrax.integrations.contracts.conversation_channel import (
    ConversationDeliveryReceipt,
    ConversationEventHandler,
    OutboundConversationMessage,
)
from intergrax.integrations.providers.conversation_channel.slack.integration import (
    SlackConversationChannelIntegration,
)

from local_workspace_application.host.lifecycle import LocalWorkspaceHostLifecycle
from local_workspace_application.slack_companion import companion as companion_module
from local_workspace_application.slack_companion.companion import SlackCompanion, wire_slack_companion
from local_workspace_application.tests.lkw_test_composition import lkw_strict_host, lkw_test_settings  # noqa: F401

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("lkw_strict_host")]


class _FakeBackend:
    def __init__(self) -> None:
        self.handler: ConversationEventHandler | None = None

    async def start(self, handler: ConversationEventHandler) -> None:
        self.handler = handler

    async def stop(self) -> None:
        self.handler = None

    async def send(self, message: OutboundConversationMessage) -> ConversationDeliveryReceipt:
        return ConversationDeliveryReceipt(message_id="m1", address=message.address, delivered_at=datetime.now(UTC))

    def health(self) -> HealthStatus:
        return HealthStatus(slug="slack", healthy=True, detail="fake-ok")


class _FakeWorkflow:
    def __init__(self) -> None:
        self.gate = asyncio.Event()
        self.entered = asyncio.Event()
        self.handled: list[object] = []
        self.fail = False

    async def handle(self, event: object) -> None:
        self.handled.append(event)
        self.entered.set()
        await self.gate.wait()
        if self.fail:
            raise RuntimeError("turn failed")


def _companion() -> tuple[SlackCompanion, _FakeBackend, _FakeWorkflow]:
    backend = _FakeBackend()
    workflow = _FakeWorkflow()
    companion = SlackCompanion(
        integration=SlackConversationChannelIntegration.from_backend(backend, enabled=True),
        workflow=workflow,  # type: ignore[arg-type]
    )
    return companion, backend, workflow


def test_companion_is_an_active_work_source() -> None:
    companion, _backend, _workflow = _companion()
    assert isinstance(companion, ActiveWorkSource)
    assert companion.in_flight_count() == 0
    assert companion.wait_idle(0.01) is True


def test_running_turn_counts_and_the_drain_waits_for_it() -> None:
    async def scenario() -> None:
        companion, backend, workflow = _companion()
        await companion.start()
        assert backend.handler is not None
        turn = asyncio.create_task(backend.handler(object()))
        await workflow.entered.wait()
        assert companion.in_flight_count() == 1
        app = type("A", (), {"state": type("S", (), {"queue_active_work_sources": (companion,)})()})()
        controller = DeferredAppActiveWorkController(lambda: app, cancel_grace_seconds=0.2)
        assert controller.active_work_count() == 1
        await controller.stop_intake()
        idle = asyncio.create_task(controller.wait_for_idle())
        await asyncio.sleep(0.2)
        assert not idle.done()  # the drain really waits for the running turn
        workflow.gate.set()
        await asyncio.wait_for(idle, 5)
        await turn
        assert controller.active_work_count() == 0

    asyncio.run(scenario())


def test_failing_and_cancelled_turns_release_the_count() -> None:
    async def scenario() -> None:
        companion, backend, workflow = _companion()
        await companion.start()
        assert backend.handler is not None
        workflow.fail = True
        turn = asyncio.create_task(backend.handler(object()))
        await workflow.entered.wait()
        assert companion.in_flight_count() == 1
        workflow.gate.set()
        with pytest.raises(RuntimeError):
            await turn
        assert companion.in_flight_count() == 0

        workflow.gate.clear()
        workflow.entered.clear()
        workflow.fail = False
        cancelled = asyncio.create_task(backend.handler(object()))
        await workflow.entered.wait()
        assert companion.in_flight_count() == 1
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        assert companion.in_flight_count() == 0
        assert companion.wait_idle(0.01) is True

    asyncio.run(scenario())


def test_message_during_the_drain_does_not_start_a_turn_and_start_reopens_intake() -> None:
    async def scenario() -> None:
        companion, backend, workflow = _companion()
        await companion.start()
        assert backend.handler is not None
        companion.stop_intake()
        await backend.handler("late-event")
        assert workflow.handled == []
        assert companion.in_flight_count() == 0
        await companion.stop()
        await companion.start()
        workflow.gate.set()
        assert backend.handler is not None
        await backend.handler("after-restart")
        assert workflow.handled == ["after-restart"]

    asyncio.run(scenario())


def test_deadline_expiry_still_ends_the_shutdown() -> None:
    async def scenario() -> None:
        companion, backend, workflow = _companion()
        await companion.start()
        assert backend.handler is not None
        turn = asyncio.create_task(backend.handler(object()))
        await workflow.entered.wait()
        app = type("A", (), {"state": type("S", (), {"queue_active_work_sources": (companion,)})()})()
        controller = DeferredAppActiveWorkController(lambda: app, cancel_grace_seconds=0.1)
        await controller.stop_intake()
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(controller.wait_for_idle(), 0.2)  # the executor's phase deadline
        await controller.cancel_active_work()  # bounded by the grace period, returns with the turn still running
        assert controller.active_work_count() == 1
        await companion.stop()  # the lifespan proceeds; nothing waits for the stuck turn
        turn.cancel()
        with pytest.raises(asyncio.CancelledError):
            await turn
        assert companion.in_flight_count() == 0

    asyncio.run(scenario())


def _app_with_sources() -> Any:
    app = FastAPI()
    app.state.queue_active_work_sources = ("sync-worker-stand-in",)
    app.state.lkw_host_lifecycle = LocalWorkspaceHostLifecycle()
    return app


def test_wired_companion_is_registered_beside_the_sync_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(companion_module, "_build_conversation_interaction_application_service", lambda **_k: None)
    app = _app_with_sources()
    before = tuple(getattr(app.state, "queue_active_work_sources", ()))
    enabled = lkw_test_settings(
        include_mcp=False,
        include_scheduler=False,
        slack_companion_enabled=True,
        slack_approved_team_id="T1",
        slack_approved_user_id="U1",
        slack_tenant_id="tenant",
        slack_active_workspace_id="ws",
        slack_ask_base_url="http://127.0.0.1:8020",
    )
    companion = wire_slack_companion(
        app,
        settings=enabled,
        host_lifecycle=app.state.lkw_host_lifecycle,
        integration_factory=lambda: SlackConversationChannelIntegration.from_backend(_FakeBackend(), enabled=True),
    )
    assert companion is not None
    assert tuple(app.state.queue_active_work_sources) == (*before, companion)


def test_without_a_companion_the_sources_do_not_change() -> None:
    app = _app_with_sources()
    before = tuple(getattr(app.state, "queue_active_work_sources", ()))
    assert (
        wire_slack_companion(
            app, settings=lkw_test_settings(slack_companion_enabled=False), host_lifecycle=app.state.lkw_host_lifecycle
        )
        is None
    )
    assert tuple(getattr(app.state, "queue_active_work_sources", ())) == before
    assert not hasattr(app.state, "lkw_slack_companion")
