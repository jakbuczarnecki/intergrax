# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class MetricsQueryInstantInput(BaseModel):
    query: str = Field(..., min_length=1, description="Instant query in the query language of the configured backend.")
    eval_time: float | None = Field(default=None, description="Optional evaluation timestamp (epoch seconds).")


class MetricPointOutput(BaseModel):
    timestamp: float
    value: float


class MetricSeriesOutput(BaseModel):
    metric: dict[str, str] = Field(default_factory=dict)
    points: list[MetricPointOutput] = Field(default_factory=list)


class MetricsQueryInstantOutput(BaseModel):
    result_type: str = ""
    series: list[MetricSeriesOutput] = Field(default_factory=list)


class MetricsQueryRangeInput(BaseModel):
    query: str = Field(..., min_length=1, description="Range query in the query language of the configured backend.")
    start: float = Field(..., description="Range start timestamp (epoch seconds).")
    end: float = Field(..., description="Range end timestamp (epoch seconds).")
    step: str = Field(default="15s", min_length=1, description="Query resolution step.")


class MetricsQueryRangeOutput(BaseModel):
    result_type: str = ""
    series: list[MetricSeriesOutput] = Field(default_factory=list)


class LogsSearchInput(BaseModel):
    query: str = Field(
        ..., min_length=1, description="Log search query in the query language of the configured log backend."
    )
    limit: int = Field(default=20, ge=1, le=100)


class LogHitOutput(BaseModel):
    id: str = ""
    message: str = ""
    timestamp: str | None = None
    source: dict[str, Any] = Field(default_factory=dict)


class LogsSearchOutput(BaseModel):
    hits: list[LogHitOutput] = Field(default_factory=list)
    total: int = 0
    context_text: str = ""


class LogsTailInput(BaseModel):
    limit: int = Field(default=20, ge=1, le=100)
    query: str = Field(default="*", description="Optional filter in the query language of the configured log backend.")


class LogsTailOutput(BaseModel):
    hits: list[LogHitOutput] = Field(default_factory=list)
    total: int = 0
    context_text: str = ""


class TracesQueryInput(BaseModel):
    limit: int = Field(default=20, ge=1, le=100)
    name: str | None = Field(default=None, description="Optional trace name filter.")


class TraceRecordOutput(BaseModel):
    trace_id: str = ""
    name: str = ""
    timestamp: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class TracesQueryOutput(BaseModel):
    traces: list[TraceRecordOutput] = Field(default_factory=list)
    total: int = 0


class ErrorsCaptureInput(BaseModel):
    message: str = Field(..., min_length=1, description="Error or diagnostic message to report.")
    level: str = Field(default="error", description="Severity: debug, info, warning, error, fatal.")
    tags: dict[str, str] = Field(default_factory=dict, description="Optional tags (tenant_id, run_id, …).")


class ErrorsCaptureOutput(BaseModel):
    event_id: str = ""
    provider: str = ""
