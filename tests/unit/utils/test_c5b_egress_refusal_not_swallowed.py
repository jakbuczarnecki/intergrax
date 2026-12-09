# © Artur Czarnecki. All rights reserved.

"""R1 - an egress refusal is never swallowed by a probe/vendor boundary and never falls through to the network."""

from __future__ import annotations

import httpx
import pytest
from intergrax.contracts.background_egress_guard import BackgroundEgressRefusedError, refuse_outbound_egress

pytestmark = pytest.mark.unit


def test_docling_health_probe_refusal_propagates_and_head_fallback_never_reaches_the_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from intergrax.integrations.providers.document_parser.docling.config import DoclingIntegrationConfig
    from intergrax.integrations.providers.document_parser.docling.opens import check_docling_server_health

    wire: list[str] = []

    def record(url: str, **_: object) -> httpx.Response:
        wire.append(url)
        return httpx.Response(200, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", record)
    monkeypatch.setattr(httpx, "head", record)
    config = DoclingIntegrationConfig(mode="server", server_url="http://docling.example.test", server_path="/parse")

    with refuse_outbound_egress(), pytest.raises(BackgroundEgressRefusedError):
        check_docling_server_health(config)

    assert wire == []


def test_guardrail_http_scan_refusal_propagates_instead_of_becoming_an_engine_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from intergrax.integrations.providers.llm_guardrail import _vendor_opens

    wire: list[str] = []
    monkeypatch.setattr(httpx, "post", lambda url, **_: wire.append(url))

    with refuse_outbound_egress(), pytest.raises(BackgroundEgressRefusedError):
        _vendor_opens.http_guardrail_scan(
            slug="generic",
            text="hello",
            mode="input",
            env_prefix="R1_GUARDRAIL",
            default_path="/scan",
            endpoint_url="https://guardrail.example.test",
        )

    assert wire == []


def test_pushgateway_push_refusal_propagates_and_never_opens_the_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import urllib.request

    from intergrax.llm_adapters.tracking import prometheus_push

    opened: list[object] = []
    monkeypatch.setattr(prometheus_push, "render_prometheus_text", lambda: "metric 1\n")
    monkeypatch.setattr(urllib.request, "urlopen", lambda *args, **kwargs: opened.append(args))

    with refuse_outbound_egress(), pytest.raises(BackgroundEgressRefusedError):
        prometheus_push.push_llm_metrics_to_gateway(url="http://pushgateway.example.test")

    assert opened == []
