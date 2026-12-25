# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Versioned public API schemas (v1) for Legal Agent HTTP layer."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

API_VERSION: Literal["1"] = "1"


class AttachmentRefV1(BaseModel):
    """Maps to :class:`~intergrax.llm.messages.AttachmentRef`."""

    id: str
    type: str
    uri: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class LegalChatRequestV1(BaseModel):
    """
    Product chat request — maps to :class:`~intergrax.runtime.execution.agent_runtime_io.RuntimeRequest`.

    Identity: resolution depends on serving ``identity_source``. With ``body_or_context``, body may fill
    missing values from ``RequestContext``. With ``context_only``, only ``RequestContext`` (auth) defines
    tenant and user; mismatched body fields are rejected.
    """

    message: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    workspace_id: str | None = None
    tenant_id: str | None = Field(
        default=None,
        description="With body_or_context serving policy: fills identity when auth context is empty. "
        "With context_only: must match RequestContext or be omitted.",
    )
    user_id: str | None = Field(
        default=None,
        description="With body_or_context serving policy: fills identity when auth context is empty. "
        "With context_only: must match RequestContext or be omitted.",
    )
    agent_id: str | None = Field(
        default=None,
        description="Registered Tier-2 agent id; defaults to server configured default.",
    )
    attachments: list[AttachmentRefV1] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    instructions: str | None = None
    history_compression: str | None = Field(
        default=None,
        description="Enum name e.g. TRUNCATE_OLDEST; default runtime default applies when omitted.",
    )
    max_output_tokens: int | None = None
    include_trace: bool = Field(
        default=False,
        description="If true, include trace_events (may be large; trust gateway in prod).",
    )


class LegalChatResponseV1(BaseModel):
    """Stable JSON shape returned to API clients (subset of runtime answer)."""

    api_version: Literal["1"] = "1"
    request_id: str = Field(description="Correlation id from X-Request-ID / RequestContext.")
    run_id: str | None = None
    stop_reason: str
    answer: str
    route: dict[str, Any]
    stats: dict[str, Any]
    citations: list[dict[str, Any]] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    llm_usage: dict[str, Any] | None = None
    trace_events: list[dict[str, Any]] | None = None
