# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

import pytest
from intergrax.integrations.contracts.observability_backend import (
    LogRecord,
    LogSearchRequest,
    LogSearchResult,
    MetricPoint,
    MetricQueryResult,
    MetricSeries,
)
from intergrax.tools.providers.observability.contracts import (
    LogsSearchInput,
    LogsTailInput,
    MetricsQueryInstantInput,
    MetricsQueryRangeInput,
)
from intergrax.tools.providers.observability.service import (
    logs_search,
    logs_tail,
    metrics_query_instant,
    metrics_query_range,
)
from intergrax.tools.registry.bootstrap import register_default_tools, reset_default_tools_bootstrap
from intergrax.tools.registry.catalog import clear_tool_catalog, get_bundle, list_catalog_tool_ids
from intergrax.tools.registry.factory import build_registry_from_profile
from intergrax.tools.registry.profile import ToolProfile
from intergrax.tools.registry.wiring import ObservabilityRoleBackends, ToolWiringContext

pytestmark = pytest.mark.unit


class FakePrometheusBackend:
    def query_instant(self, query: str, *, eval_time: float | None = None) -> MetricQueryResult:
        return MetricQueryResult(
            result_type="vector",
            series=[
                MetricSeries(
                    metric={"__name__": "up", "job": "api"},
                    points=[MetricPoint(timestamp=1710000000.0, value=1.0)],
                )
            ],
        )

    def query_range(
        self,
        query: str,
        *,
        start: float,
        end: float,
        step: str = "15s",
    ) -> MetricQueryResult:
        return MetricQueryResult(
            result_type="matrix",
            series=[
                MetricSeries(
                    metric={"__name__": "requests_total"},
                    points=[
                        MetricPoint(timestamp=start, value=1.0),
                        MetricPoint(timestamp=end, value=2.0),
                    ],
                )
            ],
        )


class FakeLogSearchOnlyBackend:
    """Implements the log search capability and nothing else; belongs to no provider."""

    def __init__(self, result: LogSearchResult) -> None:
        self.result = result
        self.requests: list[LogSearchRequest] = []

    def search_logs(self, request: LogSearchRequest) -> LogSearchResult:
        self.requests.append(request)
        return self.result


@pytest.fixture(autouse=True)
def _clean_catalog() -> None:
    clear_tool_catalog()
    reset_default_tools_bootstrap()
    yield
    clear_tool_catalog()
    reset_default_tools_bootstrap()


def test_metrics_query_instant() -> None:
    ctx = ToolWiringContext(observability_backend=FakePrometheusBackend())
    out = metrics_query_instant(ctx, MetricsQueryInstantInput(query='up{job="api"}'))
    assert out.result_type == "vector"
    assert len(out.series) == 1
    assert out.series[0].metric["job"] == "api"
    assert out.series[0].points[0].value == 1.0


def test_metrics_query_range() -> None:
    ctx = ToolWiringContext(observability_backend=FakePrometheusBackend())
    out = metrics_query_range(
        ctx,
        MetricsQueryRangeInput(query="rate(requests_total[5m])", start=1710000000.0, end=1710003600.0),
    )
    assert out.result_type == "matrix"
    assert len(out.series[0].points) == 2


@pytest.mark.gate
def test_logs_search() -> None:
    backend = FakeLogSearchOnlyBackend(
        LogSearchResult(
            records=[
                LogRecord(
                    record_id="log-1",
                    message="Connection timeout",
                    timestamp="2026-05-30T10:00:00Z",
                    attributes={"service": "api"},
                )
            ],
            total=7,
        )
    )
    ctx = ToolWiringContext(observability_role_backends=ObservabilityRoleBackends(logs=backend))

    out = logs_search(ctx, LogsSearchInput(query="timeout", limit=10))

    assert backend.requests == [LogSearchRequest(query="timeout", limit=10)]
    assert out.total == 7
    assert [(hit.id, hit.message, hit.timestamp, hit.source) for hit in out.hits] == [
        ("log-1", "Connection timeout", "2026-05-30T10:00:00Z", {"service": "api"})
    ]
    assert out.context_text == "Connection timeout"


@pytest.mark.gate
def test_logs_tail() -> None:
    backend = FakeLogSearchOnlyBackend(
        LogSearchResult(records=[LogRecord(record_id="log-2", message="Tail line")], total=1)
    )
    ctx = ToolWiringContext(observability_role_backends=ObservabilityRoleBackends(logs=backend))

    out = logs_tail(ctx, LogsTailInput(limit=5))

    assert backend.requests == [LogSearchRequest(query="*", limit=5)]
    assert out.total == 1
    assert out.hits[0].message == "Tail line"


def test_observability_backend_not_configured() -> None:
    with pytest.raises(RuntimeError, match="observability_backend_not_configured"):
        metrics_query_instant(ToolWiringContext(), MetricsQueryInstantInput(query="up"))


@pytest.mark.gate
def test_logs_and_errors_refuse_without_role_backend() -> None:
    # A default observability_backend must not stand in for the logs/errors role backends.
    from intergrax.tools.providers.observability.contracts import ErrorsCaptureInput
    from intergrax.tools.providers.observability.service import errors_capture

    ctx = ToolWiringContext(observability_backend=FakePrometheusBackend())
    with pytest.raises(RuntimeError, match="observability_role_backend_not_configured:logs"):
        logs_search(ctx, LogsSearchInput(query="timeout", limit=10))
    with pytest.raises(RuntimeError, match="observability_role_backend_not_configured:errors"):
        errors_capture(ctx, ErrorsCaptureInput(message="x", level="error"))


def test_observability_tools_registered_in_catalog() -> None:
    register_default_tools()
    ids = list_catalog_tool_ids()
    assert "metrics.query_instant" in ids
    assert "metrics.query_range" in ids
    assert "logs.search" in ids
    assert "logs.tail" in ids
    assert "errors.capture" in ids
    assert "observability.query_traces" in ids
    assert get_bundle("observability").tool_ids == (
        "metrics.query_instant",
        "metrics.query_range",
        "logs.search",
        "logs.tail",
        "observability.query_traces",
        "errors.capture",
    )


@pytest.mark.gate
def test_errors_capture_tool() -> None:
    class _SentryLike:
        def capture_message(self, message: str, *, level: str) -> str:
            return "evt-99"

    from intergrax.tools.providers.observability.contracts import ErrorsCaptureInput
    from intergrax.tools.providers.observability.service import errors_capture

    ctx = ToolWiringContext(observability_role_backends=ObservabilityRoleBackends(errors=_SentryLike()))
    out = errors_capture(ctx, ErrorsCaptureInput(message="agent loop failed", level="error"))
    assert out.event_id == "evt-99"


def test_build_registry_enables_observability_bundle() -> None:
    register_default_tools()
    ctx = ToolWiringContext(observability_backend=FakePrometheusBackend())
    registry = build_registry_from_profile(ToolProfile(enabled_bundles=["observability"]), ctx=ctx)
    assert registry.has("metrics.query_instant")
    assert registry.has("logs.search")
