# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""JSON response models for debug API (Phase D.2)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from intergrax.contracts.persisted_run_trace import PersistedRun, RunSummary


class RunSummaryItem(BaseModel):
    run_id: str
    tenant_id: str
    user_id: str
    session_id: str
    started_at_utc: str
    duration_ms: int
    event_count: int

    @classmethod
    def from_summary(cls, summary: RunSummary) -> RunSummaryItem:
        return cls(
            run_id=summary.run_id,
            tenant_id=summary.tenant_id,
            user_id=summary.user_id,
            session_id=summary.session_id,
            started_at_utc=summary.started_at_utc,
            duration_ms=summary.duration_ms,
            event_count=summary.event_count,
        )


class RunListResponse(BaseModel):
    tenant_id: str
    count: int
    runs: list[RunSummaryItem]


class RunStatsResponse(BaseModel):
    duration_ms: int
    cost: float | None = None
    total_tokens: int | None = None
    llm_usage: dict[str, Any] = Field(default_factory=dict)


class RunErrorResponse(BaseModel):
    error_type: str
    message: str


class RunDetailResponse(BaseModel):
    run_id: str
    tenant_id: str
    user_id: str
    session_id: str
    started_at_utc: str
    stats: RunStatsResponse
    event_count: int
    error: RunErrorResponse | None = None

    @classmethod
    def from_persisted(cls, persisted: PersistedRun) -> RunDetailResponse:
        meta = persisted.metadata
        error = None
        if meta.error is not None:
            error = RunErrorResponse(
                error_type=meta.error.error_type,
                message=meta.error.message,
            )
        return cls(
            run_id=meta.run_id,
            tenant_id=meta.tenant_id,
            user_id=meta.user_id,
            session_id=meta.session_id,
            started_at_utc=meta.started_at_utc,
            stats=RunStatsResponse(
                duration_ms=meta.stats.duration_ms,
                cost=_coerce_optional_float((meta.stats.llm_usage or {}).get("cost")),
                total_tokens=_coerce_optional_int((meta.stats.llm_usage or {}).get("total_tokens")),
                llm_usage=dict(meta.stats.llm_usage or {}),
            ),
            event_count=len(persisted.events),
            error=error,
        )


def _coerce_optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _coerce_optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


class TraceResponse(BaseModel):
    run_id: str
    tenant_id: str
    trace_events: list[dict[str, Any]]
    runtime_events: list[dict[str, Any]] | None = None


class RunMetricsResponse(BaseModel):
    run_id: str
    tenant_id: str
    agent_id: str | None = None
    duration_ms: int
    event_count: int
    cost: float | None = None
    total_tokens: int | None = None
    llm_usage: dict[str, Any] = Field(default_factory=dict)
    trace_summary: dict[str, int] = Field(default_factory=dict)

    @classmethod
    def from_export(cls, export) -> RunMetricsResponse:
        return cls(
            run_id=export.run_id,
            tenant_id=export.tenant_id,
            agent_id=export.agent_id,
            duration_ms=export.duration_ms,
            event_count=export.event_count,
            cost=export.cost,
            total_tokens=export.total_tokens,
            llm_usage=dict(export.llm_usage),
            trace_summary=dict(export.trace_summary),
        )


class DeliveryReceiptItem(BaseModel):
    delivery_id: str
    destination: str
    task_id: str
    channel: str
    status: str
    attempts: int
    delivered_at_utc: str
    last_error: str | None = None
    payload_summary: dict[str, str] = Field(default_factory=dict)


class DeliveryReceiptListResponse(BaseModel):
    count: int
    receipts: list[DeliveryReceiptItem]


class ExperimentListResponse(BaseModel):
    count: int
    experiments: list[dict[str, Any]]


class ExperimentDeletedResponse(BaseModel):
    experiment_id: str
    deleted: bool = True


class RuntimeEventItem(BaseModel):
    event_id: str
    event_type: str
    task_id: str
    run_id: str
    tenant_id: str | None = None
    phase: str
    severity: str
    timestamp: str
    payload: dict[str, Any] = Field(default_factory=dict)


class RuntimeEventListResponse(BaseModel):
    task_id: str
    tenant_id: str
    count: int
    events: list[RuntimeEventItem]


class CheckpointItem(BaseModel):
    checkpoint_id: str
    task_id: str
    tenant_id: str
    resume_token: str
    task_state: str
    progress_message: str = ""
    notify_channel: str | None = None
    created_at_utc: str = ""
    has_runtime_checkpoint: bool = False


class CheckpointListResponse(BaseModel):
    task_id: str
    tenant_id: str
    count: int
    checkpoints: list[CheckpointItem]


class PartialResultItem(BaseModel):
    checkpoint_id: str
    progress_message: str
    task_state: str
    created_at_utc: str
    uaep_step_index: int | None = None
    uaep_step_id: str | None = None
    last_step_summary: str | None = None
    partial_payload: dict[str, Any] = Field(default_factory=dict)


class TaskProgressResponse(BaseModel):
    task_id: str
    tenant_id: str
    task_state: str
    progress_message: str = ""
    resume_token: str | None = None
    checkpoint_id: str | None = None
    notify_channel: str | None = None
    human_request_expires_at: str | None = None
    task_snapshot_valid: bool = True
    task_snapshot_error: str | None = None
    is_paused: bool = False
    checkpoint_count: int = 0
    progress_event_count: int = 0
    partial_results: list[PartialResultItem] = Field(default_factory=list)
    latest_partial_result: PartialResultItem | None = None


class SubmitHumanResponseRequest(BaseModel):
    response: str = Field(description="Human verdict text: approve, reject, escalate, …")
    resume_token: str | None = Field(
        default=None,
        description="Optional resume token; defaults to latest checkpoint",
    )
    user_id: str | None = Field(default=None, description="Operator id for audit")


class HumanResponseResult(BaseModel):
    task_id: str
    run_id: str | None = None
    state: str
    answer: str = ""
    resume_token: str | None = None
    checkpoint_id: str | None = None

    checkpoint_id: str | None = None


# Re-export for debug API consumers (canonical model lives in runtime.interactions).
from intergrax.runtime.interactions.models import InteractionIntakeResponse  # noqa: E402 F401
