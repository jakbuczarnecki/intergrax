# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from enum import Enum
from typing import Annotated

from pydantic import BaseModel, Field, SkipValidation

from intergrax.contracts.agent_decision import AgentDecision, HumanRequest
from intergrax.contracts.declarative_hitl import DeclarativeHitlPendingApproval
from intergrax.contracts.execution_interrupt import ExecutionInterrupt
from intergrax.contracts.structured_json_value import JsonObject


class AgentExecutionStatus(str, Enum):  # noqa: UP042
    COMPLETED = "completed"
    FAILED = "failed"
    PARTIAL = "partial"
    NEEDS_INPUT = "needs_input"


class AgentExecutionResult(BaseModel):
    """
    Structured agent output at the Agent→Nexus boundary (canonical architecture §14).
    """

    agent_id: str
    run_id: str
    status: AgentExecutionStatus
    summary: str = ""
    artifacts: list[Annotated[JsonObject, SkipValidation]] = Field(default_factory=list)
    structured_data: Annotated[JsonObject, SkipValidation] = Field(default_factory=dict)
    evidence: list[Annotated[JsonObject, SkipValidation]] = Field(default_factory=list)
    confidence: float | None = None
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    used_tools: list[str] = Field(default_factory=list)
    cost: float | None = None
    duration_seconds: float | None = None
    next_recommendations: list[str] = Field(default_factory=list)
    agent_decision: AgentDecision | None = None
    human_request: HumanRequest | None = None
    execution_interrupt: ExecutionInterrupt | None = None
    policy_rule_id: str | None = None
    declarative_hitl_pending: DeclarativeHitlPendingApproval | None = None
