# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Execution-layer checkpoint contract (§42.9.2, Phase G.1)."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from intergrax.contracts.execution_identity import (
    AttemptId,
    RunId,
    validate_attempt_id,
    validate_run_id,
)
from intergrax.runtime.long_running.execution_tree_checkpoint import ExecutionTreeSnapshot
from intergrax.runtime.long_running.topology_recovery_snapshot import TopologyRecoverySnapshot

UAEP_STEP_CURSOR_KEY = "uaep_step_cursor"
PLAN_SNAPSHOT_KEY = "plan_snapshot.v1"
CANONICAL_RUNTIME_CHECKPOINT_SCHEMA_VERSION = "runtime_checkpoint.v2"


class GraphNodeCheckpoint(BaseModel):
    node_id: str
    status: str
    agent_id: str | None = None


class UaepStepCursor(BaseModel):
    values: dict[str, bool] = Field(default_factory=dict)


class UaepStepOutput(BaseModel):
    step_id: str
    summary: str


class PendingDecision(BaseModel):
    type: str
    agent_id: str
    payload: dict[str, object] = Field(default_factory=dict)


class RuntimeCheckpoint(BaseModel):
    """Canonical persisted checkpoint identity carrier (TRACE-1A, UE-9C)."""

    schema_version: str = "runtime_checkpoint.v2"
    run_id: RunId
    attempt_id: AttemptId
    execution_tree: ExecutionTreeSnapshot
    plan_id: str | None = None
    graph_id: str | None = None
    graph_node_id: str | None = None
    agent_id: str | None = None
    uaep_step_index: int = 0
    uaep_step_id: str | None = None
    uaep_step_completed: bool = False
    uaep_step_cursor: UaepStepCursor | None = None
    paused_phase: str | None = None
    plan_snapshot: dict[str, object] | None = None
    graph_snapshot: dict[str, object] | None = None
    node_states: dict[str, str] = Field(default_factory=dict)
    prior_node_outputs: dict[str, dict[str, str]] = Field(default_factory=dict)
    pending_decisions: list[PendingDecision] = Field(default_factory=list)
    pending_human_request: dict[str, object] | None = None
    last_step_output: UaepStepOutput | None = None
    topology_recovery: TopologyRecoverySnapshot | None = None
    # Versioned accepted-goal record (IIS-W2-05); ``None`` means no goal. See ``goal_checkpoint``.
    goal_state: dict[str, object] | None = None
    # Accepted plan revision (IIS-W2-05); ``None`` means the writer recorded none.
    plan_revision: int | None = None
    # Node id -> completed execution a plan revision invalidated ("" when the tree holds none).
    invalidated_nodes: dict[str, str] = Field(default_factory=dict)

    @field_validator("run_id", mode="before")
    @classmethod
    def _validate_run_id(cls, value: object) -> RunId:
        return validate_run_id(value)

    @field_validator("attempt_id", mode="before")
    @classmethod
    def _validate_attempt_id(cls, value: object) -> AttemptId:
        return validate_attempt_id(value)

    def validate_canonical(self) -> None:
        if self.schema_version != CANONICAL_RUNTIME_CHECKPOINT_SCHEMA_VERSION:
            raise ValueError(f"unsupported runtime checkpoint schema_version: {self.schema_version!r}")
        self.execution_tree.validate_for_task(
            task_id=self.execution_tree.task_id,
            run_id=self.run_id,
        )
        if self.execution_tree.attempt_id != self.attempt_id:
            raise ValueError(
                "runtime checkpoint attempt_id mismatch with execution tree: "
                f"{self.attempt_id!r} != {self.execution_tree.attempt_id!r}"
            )


def _resolve_task_contract_forward_refs() -> None:
    from intergrax.runtime.task import task_contract

    task_contract.TaskOrchestrationState.model_rebuild(
        _types_namespace={"RuntimeCheckpoint": RuntimeCheckpoint},
    )


_resolve_task_contract_forward_refs()
