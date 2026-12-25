# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Observability backend integration contract (§7.1.2, Phase M.6)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field, field_validator

from intergrax.contracts.application_observability_attributes import (
    ObservabilityAttributeValue,
    coerce_observability_attribute_mapping,
)


class MetricPoint(BaseModel):
    timestamp: float
    value: float


class MetricSeries(BaseModel):
    metric: dict[str, str] = Field(default_factory=dict)
    points: Sequence[MetricPoint] = Field(default_factory=list)


class MetricQueryResult(BaseModel):
    result_type: str
    series: Sequence[MetricSeries] = Field(default_factory=list)


class TraceRecord(BaseModel):
    trace_id: str = ""
    name: str = ""
    timestamp: str | None = None
    metadata: dict[str, ObservabilityAttributeValue] = Field(default_factory=dict)

    @field_validator("metadata", mode="before")
    @classmethod
    def _coerce_metadata(cls, value: object) -> dict[str, ObservabilityAttributeValue]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise TypeError("TraceRecord.metadata must be a mapping")
        return coerce_observability_attribute_mapping(value)


class TraceQueryResult(BaseModel):
    traces: Sequence[TraceRecord] = Field(default_factory=list)


@runtime_checkable
class ObservabilityBackend(Protocol):
    """
    Backend-agnostic metrics query facade.

    Implementations: prometheus, elasticsearch, otel, …
    """

    def query_instant(self, query: str, *, eval_time: float | None = None) -> MetricQueryResult:
        """Run an instant query, written in the query language of the backend itself."""
        ...

    def query_range(
        self,
        query: str,
        *,
        start: float,
        end: float,
        step: str = "15s",
    ) -> MetricQueryResult:
        """Run a range query, written in the query language of the backend itself."""
        ...

    def query_traces(
        self,
        *,
        limit: int = 20,
        name: str | None = None,
    ) -> TraceQueryResult:
        """Query recent traces/spans from the backend (Langfuse, OTEL, etc.)."""
        ...
