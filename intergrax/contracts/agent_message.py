# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Typed agent-to-agent message (IIS-W4-04); sibling of ``agent_handoff``.

A message is data between admitted participants of one execution. It carries no
authority: it grants no permission and requests no tool execution. Validation and
routing belong to Nexus coordination; persistence belongs to the context owner.
"""

from __future__ import annotations

import json
from enum import StrEnum
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator, model_validator

from intergrax.contracts.accepted_goal import GoalRevisionRef
from intergrax.contracts.execution_identity import validate_execution_id

AGENT_MESSAGE_MAX_CONTENT = 16_000
_MAX_ID = 256


class AgentMessageKind(StrEnum):
    QUESTION = "question"
    ANSWER = "answer"
    CRITIQUE = "critique"
    HANDOFF_REFERENCE = "handoff_reference"


class AgentMessageRefusal(StrEnum):
    FOREIGN_TENANT = "foreign_tenant"
    FOREIGN_EXECUTION = "foreign_execution"
    FOREIGN_SENDER = "foreign_sender"
    FOREIGN_RECIPIENT = "foreign_recipient"
    FOREIGN_REVISION = "foreign_revision"
    STALE_REVISION = "stale_revision"
    DUPLICATE = "duplicate"
    REPLAYED = "replayed"
    OUT_OF_ORDER = "out_of_order"
    UNKNOWN_CAUSE = "unknown_cause"
    ANSWER_WITHOUT_QUESTION = "answer_without_question"
    UNKNOWN_HANDOFF = "unknown_handoff"
    PERMISSION_BEARING_CONTENT = "permission_bearing_content"
    TOOL_REQUEST_CONTENT = "tool_request_content"


def mint_agent_message_id() -> str:
    return f"msg_{uuid4().hex}"


class AgentMessage(BaseModel):
    """One message. ``causation_id`` names the message or graph node that caused it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    message_id: str = Field(default_factory=mint_agent_message_id, min_length=1, max_length=_MAX_ID)
    kind: AgentMessageKind
    sender_agent_id: str = Field(min_length=1, max_length=_MAX_ID)
    recipient_agent_id: str = Field(min_length=1, max_length=_MAX_ID)
    tenant_id: str = Field(min_length=1, max_length=_MAX_ID)
    execution_id: str
    correlation_id: str = Field(min_length=1, max_length=_MAX_ID)
    causation_id: str = Field(min_length=1, max_length=_MAX_ID)
    revision: GoalRevisionRef
    position: int = Field(ge=1)
    content: dict[str, JsonValue] = Field(default_factory=dict)
    handoff_id: str = Field(default="", max_length=_MAX_ID)
    schema_version: str = "agent_message.v1"

    @field_validator("execution_id")
    @classmethod
    def _canonical_execution_id(cls, value: str) -> str:
        return validate_execution_id(value)

    @field_validator("content")
    @classmethod
    def _bounded_content(cls, value: dict[str, JsonValue]) -> dict[str, JsonValue]:
        if len(json.dumps(value)) > AGENT_MESSAGE_MAX_CONTENT:
            raise ValueError("agent message content exceeds the size bound")
        return value

    @model_validator(mode="after")
    def _handoff_id_matches_kind(self) -> AgentMessage:
        if (self.kind is AgentMessageKind.HANDOFF_REFERENCE) != bool(self.handoff_id):
            raise ValueError("handoff_id is required for handoff_reference and forbidden otherwise")
        return self


__all__ = [
    "AGENT_MESSAGE_MAX_CONTENT",
    "AgentMessage",
    "AgentMessageKind",
    "AgentMessageRefusal",
    "mint_agent_message_id",
]
