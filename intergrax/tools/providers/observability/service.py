# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from intergrax.integrations.contracts.observability_backend import LogSearchBackend, LogSearchRequest
from intergrax.tools.providers.observability.contracts import (
    ErrorsCaptureInput,
    ErrorsCaptureOutput,
    LogHitOutput,
    LogsSearchInput,
    LogsSearchOutput,
    LogsTailInput,
    LogsTailOutput,
    MetricPointOutput,
    MetricSeriesOutput,
    MetricsQueryInstantInput,
    MetricsQueryInstantOutput,
    MetricsQueryRangeInput,
    MetricsQueryRangeOutput,
    TraceRecordOutput,
    TracesQueryInput,
    TracesQueryOutput,
)
from intergrax.tools.registry.wiring import ToolWiringContext
from intergrax.utils import attribute_access

METRICS_QUERY_INSTANT_TOOL_ID = "metrics.query_instant"
METRICS_QUERY_RANGE_TOOL_ID = "metrics.query_range"
LOGS_SEARCH_TOOL_ID = "logs.search"
LOGS_TAIL_TOOL_ID = "logs.tail"
TRACES_QUERY_TOOL_ID = "observability.query_traces"
ERRORS_CAPTURE_TOOL_ID = "errors.capture"


def metrics_query_instant(
    ctx: ToolWiringContext,
    params: MetricsQueryInstantInput,
) -> MetricsQueryInstantOutput:
    from intergrax.tools.providers.observability.resolve import resolve_observability_backend

    backend = resolve_observability_backend(ctx, role="default")

    result = backend.query_instant(params.query, eval_time=params.eval_time)
    series = [
        MetricSeriesOutput(
            metric=dict(item.metric or {}),
            points=[MetricPointOutput(timestamp=point.timestamp, value=point.value) for point in item.points],
        )
        for item in result.series
    ]
    return MetricsQueryInstantOutput(result_type=result.result_type, series=series)


def metrics_query_range(ctx: ToolWiringContext, params: MetricsQueryRangeInput) -> MetricsQueryRangeOutput:
    from intergrax.tools.providers.observability.resolve import resolve_observability_backend

    backend = resolve_observability_backend(ctx, role="default")
    result = backend.query_range(
        params.query,
        start=params.start,
        end=params.end,
        step=params.step,
    )
    series = [
        MetricSeriesOutput(
            metric=dict(item.metric or {}),
            points=[MetricPointOutput(timestamp=point.timestamp, value=point.value) for point in item.points],
        )
        for item in result.series
    ]
    return MetricsQueryRangeOutput(result_type=result.result_type, series=series)


def logs_search(ctx: ToolWiringContext, params: LogsSearchInput) -> LogsSearchOutput:
    from intergrax.tools.providers.observability.resolve import resolve_observability_backend

    backend = resolve_observability_backend(ctx, role="logs")

    if not isinstance(backend, LogSearchBackend):
        raise RuntimeError("observability_backend_does_not_support_log_search")

    result = backend.search_logs(LogSearchRequest(query=params.query, limit=params.limit))
    hits = [
        LogHitOutput(
            id=record.record_id,
            message=record.message,
            timestamp=record.timestamp,
            source=dict(record.attributes),
        )
        for record in result.records
    ]
    context_text = "\n".join(hit.message for hit in hits if hit.message).strip()
    return LogsSearchOutput(hits=hits, total=result.total, context_text=context_text)


def logs_tail(ctx: ToolWiringContext, params: LogsTailInput) -> LogsTailOutput:
    search_out = logs_search(ctx, LogsSearchInput(query=params.query or "*", limit=params.limit))
    return LogsTailOutput(
        hits=search_out.hits,
        total=search_out.total,
        context_text=search_out.context_text,
    )


def traces_query(ctx: ToolWiringContext, params: TracesQueryInput) -> TracesQueryOutput:
    from intergrax.tools.providers.observability.resolve import resolve_observability_backend

    backend = resolve_observability_backend(ctx, role="traces")

    query_fn = attribute_access.optional(backend, "query_traces", None)
    if query_fn is None:
        raise RuntimeError("observability_backend_does_not_support_trace_query")

    result = query_fn(limit=params.limit, name=params.name)
    traces = [
        TraceRecordOutput(
            trace_id=record.trace_id,
            name=record.name,
            timestamp=record.timestamp,
            metadata=dict(record.metadata or {}),
        )
        for record in result.traces
    ]
    return TracesQueryOutput(traces=traces, total=len(traces))


def errors_capture(ctx: ToolWiringContext, params: ErrorsCaptureInput) -> ErrorsCaptureOutput:
    from intergrax.tools.providers.observability.resolve import resolve_observability_backend

    backend = resolve_observability_backend(ctx, role="errors")

    capture_message = attribute_access.optional(backend, "capture_message", None)
    if capture_message is None:
        raise RuntimeError("observability_backend_does_not_support_error_capture")

    event_id = str(capture_message(params.message, level=params.level))
    return ErrorsCaptureOutput(event_id=event_id, provider="observability")
