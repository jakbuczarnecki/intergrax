# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""``logs.search`` runs over the log search contract; no provider client reaches the tool."""

from __future__ import annotations

import ast
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from intergrax.integrations.contracts.observability_backend import (
    LogSearchBackend,
    MetricQueryResult,
    ObservabilityBackend,
)
from intergrax.integrations.providers.observability_backend.elasticsearch.bundle import (
    create_elasticsearch_observability_backend,
)
from intergrax.integrations.providers.observability_backend.opensearch.bundle import (
    create_opensearch_observability_backend,
)
from intergrax.tools.providers import observability as observability_tools
from intergrax.tools.providers.observability.contracts import LogsSearchInput
from intergrax.tools.providers.observability.service import logs_search
from intergrax.tools.registry.wiring import ObservabilityRoleBackends, ToolWiringContext

pytestmark = pytest.mark.unit

_HITS = {
    "hits": {
        "total": {"value": 12},
        "hits": [
            {
                "_id": "newer",
                "_source": {
                    "ts": "ignored",
                    "@timestamp": "2026-05-30T11:00:00Z",
                    "message": "second failure",
                    "service": {"name": "api", "ports": [80, 443]},
                },
            },
            {"_id": "older", "_source": {"timestamp": "2026-05-30T10:00:00Z", "log": "first failure"}},
            {"_id": "beyond-limit", "_source": {"message": "not returned"}},
        ],
    }
}


@dataclass
class FakeResponse:
    payload: object
    status_code: int = 200

    def json(self) -> object:
        return self.payload

    def raise_for_status(self) -> None:
        return None


@dataclass
class FakeHttpTransport:
    calls: list[tuple[str, object]] = field(default_factory=list)

    def get(self, url: str, *, params: object | None = None) -> FakeResponse:
        raise AssertionError("log search must not GET")

    def post(self, url: str, *, json: object | None = None, params: object | None = None) -> FakeResponse:
        self.calls.append((url, json))
        return FakeResponse(_HITS)

    def put(self, url: str, *, json: object | None = None) -> FakeResponse:
        raise AssertionError("log search must not PUT")

    def head(self, url: str, *, json: object | None = None) -> FakeResponse:
        raise AssertionError("log search must not HEAD")


def _elasticsearch(transport: FakeHttpTransport) -> LogSearchBackend:
    return create_elasticsearch_observability_backend(
        http_client=transport, base_url="http://search.invalid:9200", index="logs-*", timestamp_field="@timestamp"
    )


def _opensearch(transport: FakeHttpTransport) -> LogSearchBackend:
    return create_opensearch_observability_backend(
        http_client=transport, base_url="http://search.invalid:9200", index="logs-*", timestamp_field="@timestamp"
    )


@pytest.mark.parametrize("factory", [_elasticsearch, _opensearch], ids=["elasticsearch", "opensearch"])
def test_logs_search_over_provider_request_path(
    factory: Callable[[FakeHttpTransport], LogSearchBackend],
) -> None:
    transport = FakeHttpTransport()
    ctx = ToolWiringContext(observability_role_backends=ObservabilityRoleBackends(logs=factory(transport)))

    out = logs_search(ctx, LogsSearchInput(query="level:error", limit=2))

    assert transport.calls == [
        (
            "/logs-*/_search",
            {
                "size": 2,
                "query": {"query_string": {"query": "level:error"}},
                "sort": [{"@timestamp": {"order": "desc"}}],
            },
        )
    ]
    assert out.total == 12
    assert [(hit.id, hit.message, hit.timestamp) for hit in out.hits] == [
        ("newer", "second failure", "2026-05-30T11:00:00Z"),
        ("older", "first failure", "2026-05-30T10:00:00Z"),
    ]
    assert out.hits[0].source["service.name"] == "api"
    assert out.hits[0].source["service.ports"] == ["80", "443"]
    assert out.context_text == "second failure\nfirst failure"


class MetricsOnlyBackend:
    def query_instant(self, query: str, *, eval_time: float | None = None) -> MetricQueryResult:
        raise AssertionError("not a log search")

    def query_range(self, query: str, *, start: float, end: float, step: str = "15s") -> MetricQueryResult:
        raise AssertionError("not a log search")

    def query_traces(self, *, limit: int = 20, name: str | None = None) -> None:
        raise AssertionError("not a log search")


def test_backend_without_log_search_is_refused() -> None:
    backend = MetricsOnlyBackend()
    assert isinstance(backend, ObservabilityBackend)
    ctx = ToolWiringContext(observability_role_backends=ObservabilityRoleBackends(logs=backend))

    with pytest.raises(RuntimeError, match="observability_backend_does_not_support_log_search"):
        logs_search(ctx, LogsSearchInput(query="timeout"))


def _provider_reaches(source: str) -> list[str]:
    found = [name for name in ("rest_client", "_http_client") if name in source]
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(node, ast.Attribute)
            and node.attr.startswith("_")
            and not node.attr.startswith("__")
            and not (isinstance(node.value, ast.Name) and node.value.id in {"self", "cls"})
        ):
            found.append(f"private attribute {node.attr}")
    return found


def test_observability_tool_modules_reach_no_provider_client() -> None:
    modules = sorted(Path(observability_tools.__file__).parent.glob("*.py"))
    assert "service.py" in {path.name for path in modules}

    found = {path.name: reaches for path in modules if (reaches := _provider_reaches(path.read_text("utf-8")))}

    assert found == {}


def test_seeded_provider_reach_is_detected() -> None:
    seeded = "def search(backend):\n    return backend.rest_client._http_client\n"

    assert _provider_reaches(seeded) == ["rest_client", "_http_client", "private attribute _http_client"]
