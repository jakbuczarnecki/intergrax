# © Artur Czarnecki. All rights reserved.

"""C5-fix-B (F3) - the shared httpx seam refuses egress for effect-free handlers, in every outbound path."""

from __future__ import annotations

import asyncio
import concurrent.futures
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from intergrax.contracts.background_egress_guard import (
    BackgroundEgressRefusedError,
    assert_outbound_egress_permitted,
    refuse_outbound_egress,
)
from intergrax.utils.egress_http_clients import (
    build_egress_async_client,
    build_egress_client,
    submit_in_context,
)

pytestmark = pytest.mark.unit

_URL = "https://hooks.example.test/notify"


class _Counter:
    def __init__(self) -> None:
        self.requests = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests += 1
        return httpx.Response(200, json={"ok": True})


def test_sync_client_refuses_before_any_request_under_the_guard() -> None:
    wire = _Counter()
    with build_egress_client(transport=httpx.MockTransport(wire.handler)) as client:
        assert client.get(_URL).status_code == 200
        with refuse_outbound_egress(), pytest.raises(BackgroundEgressRefusedError):
            client.get(_URL)
    assert wire.requests == 1


async def test_async_client_refuses_before_any_request_under_the_guard() -> None:
    wire = _Counter()
    async with build_egress_async_client(transport=httpx.MockTransport(wire.handler)) as client:
        assert (await client.get(_URL)).status_code == 200
        with refuse_outbound_egress(), pytest.raises(BackgroundEgressRefusedError):
            await client.get(_URL)
    assert wire.requests == 1


def test_caller_event_hooks_are_kept_after_the_guard() -> None:
    seen: list[str] = []
    wire = _Counter()
    with build_egress_client(
        transport=httpx.MockTransport(wire.handler),
        event_hooks={"request": [lambda request: seen.append(str(request.url))]},
    ) as client:
        client.get(_URL)
        with refuse_outbound_egress(), pytest.raises(BackgroundEgressRefusedError):
            client.get(_URL)
    assert seen == [_URL]


def test_a_plain_executor_loses_the_refusal_but_submit_in_context_keeps_it() -> None:
    def attempt() -> str:
        try:
            assert_outbound_egress_permitted(_URL)
        except BackgroundEgressRefusedError:
            return "refused"
        return "permitted"

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool, refuse_outbound_egress():
        assert pool.submit(attempt).result() == "permitted"
        assert submit_in_context(pool, attempt).result() == "refused"
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        assert submit_in_context(pool, attempt).result() == "permitted"


def test_sync_to_async_bridges_carry_the_refusal_into_their_worker_thread() -> None:
    from intergrax.runtime.task.nexus_worker_execution import _run_coro_sync

    async def attempt() -> str:
        try:
            assert_outbound_egress_permitted(_URL)
        except BackgroundEgressRefusedError:
            return "refused"
        return "permitted"

    async def inside_a_loop() -> str:
        with refuse_outbound_egress():
            return _run_coro_sync(attempt())

    assert asyncio.run(inside_a_loop()) == "refused"


async def test_webhook_delivery_is_refused_for_an_effect_free_handler() -> None:
    from intergrax.runtime.notifications.deliveries.http_webhook_delivery import HttpWebhookDelivery

    with refuse_outbound_egress(), pytest.raises(BackgroundEgressRefusedError):
        await HttpWebhookDelivery().deliver(destination=_URL, payload={"a": 1})


async def test_otlp_http_transport_is_refused_for_an_effect_free_handler() -> None:
    from intergrax.runtime.observability.otlp_http_transport import OtlpHttpTransport

    config: Any = SimpleNamespace(headers={}, endpoint=_URL, timeout_seconds=1.0)
    with refuse_outbound_egress(), pytest.raises(BackgroundEgressRefusedError):
        await OtlpHttpTransport().send({"resourceLogs": []}, config=config)  # type: ignore[arg-type]


async def test_websearch_fetcher_is_refused_for_an_effect_free_handler() -> None:
    from intergrax.websearch.fetcher.http_fetcher import fetch_page

    with refuse_outbound_egress(), pytest.raises(BackgroundEgressRefusedError):
        await fetch_page(_URL)


def test_jira_default_client_is_guarded() -> None:
    from intergrax.integrations.providers.issue_tracker.jira.opens import _create_http_client

    config: Any = SimpleNamespace(
        timeout_seconds=1.0,
        api_base_url="https://jira.example.test",
        email="a@example.test",
        api_token="token",  # noqa: S106
    )
    client = _create_http_client(config)
    try:
        with refuse_outbound_egress(), pytest.raises(BackgroundEgressRefusedError):
            client.get("/rest/api/3/myself")
    finally:
        client.close()


async def test_slack_attachment_download_is_refused_for_an_effect_free_handler() -> None:
    from intergrax.integrations.providers.conversation_channel.slack import backend as slack_backend

    wire = _Counter()
    backend = object.__new__(slack_backend.SlackConversationChannelBackend)  # type: ignore[attr-defined]
    backend._config = SimpleNamespace(api_timeout_seconds=1.0)
    backend._attachment_transport = httpx.MockTransport(wire.handler)
    with refuse_outbound_egress(), pytest.raises(BackgroundEgressRefusedError):
        await backend._download_private_file(
            url=_URL,
            bot_token="xoxb-test",  # noqa: S106
            max_bytes=10,
            declared_size=None,
        )
    assert wire.requests == 0
