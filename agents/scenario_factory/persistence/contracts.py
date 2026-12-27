# © Artur Czarnecki. All rights reserved.

"""CON-R2-01 MissionRecord and CON-R2-04 CandidateIteration (design: schemas/proposed)."""

from __future__ import annotations

from typing import Annotated, Any, ClassVar, Literal, Self

from pydantic import model_serializer, model_validator
from pydantic_core.core_schema import SerializerFunctionWrapHandler

from agents.scenario_factory.contracts.base import (
    Digest,
    Identifier,
    PositiveInt,
    SfxRecord,
    Timestamp,
    bounded,
)

MissionPhase = Literal[
    "DRAFT",
    "DISCOVERING",
    "GOAL_LOCKED",
    "ENVELOPE_APPROVED",
    "ITERATING",
    "CHAMPION_FROZEN",
    "CLOSED",
]
_GOAL_LOCKED_PHASES = frozenset({"GOAL_LOCKED", "ENVELOPE_APPROVED", "ITERATING", "CHAMPION_FROZEN", "CLOSED"})
IterationPhase = Literal["PLAN", "HANDOFF_PENDING", "BUILD_BOUND", "EVAL_PENDING", "EVALUATED", "ARCHIVED"]
_BOUND_PHASES = frozenset({"BUILD_BOUND", "EVAL_PENDING", "EVALUATED", "ARCHIVED"})


class R2Record(SfxRecord):
    """Base of the R2 records; their design schemas have optional, non-nullable members."""

    @model_serializer(mode="wrap")
    def _omit_absent(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        return {key: value for key, value in handler(self).items() if value is not None}


class MissionRecord(R2Record):
    """CON-R2-01. One revision of a mission; the history is the append-only version stream."""

    SCHEMA_ID: ClassVar[str] = "sfx.mission_record.v1"

    schema_version: Literal["sfx.mission_record.v1"]
    tenant_id: Identifier
    workspace_id: Identifier
    scenario_id: Identifier
    mission_id: Identifier
    lifecycle_phase: MissionPhase
    execution_mode: Literal["MANUAL", "ASSISTED", "BOUNDED_AUTONOMOUS"]
    goal_digest: Digest | None = None
    acceptance_suite_digest: Digest | None = None
    autonomy_envelope_ref: Annotated[str, bounded(512)] | None = None
    champion_candidate_id: Identifier | None = None
    state_projection: Annotated[str, bounded(2000)] | None = None
    created_at: Timestamp
    created_by: Identifier

    @model_validator(mode="after")
    def _goal_locked(self) -> Self:
        if self.lifecycle_phase in _GOAL_LOCKED_PHASES and (
            self.goal_digest is None or self.acceptance_suite_digest is None
        ):
            raise ValueError("goal_digest and acceptance_suite_digest are required from GOAL_LOCKED")
        return self


class CandidateIteration(R2Record):
    """CON-R2-04. One revision of one candidate; the revision is its version number."""

    SCHEMA_ID: ClassVar[str] = "sfx.candidate_iteration.v1"

    schema_version: Literal["sfx.candidate_iteration.v1"]
    mission_id: Identifier
    candidate_id: Identifier
    candidate_revision: PositiveInt
    phase: IterationPhase
    goal_digest: Digest
    blueprint_digest: Digest | None = None
    improvement_hypothesis: Annotated[str, bounded(2000)] | None = None
    engineering_job_id: Identifier | None = None
    handoff_request_ref: Annotated[str, bounded(512)] | None = None
    evaluation_suite_digest: Digest | None = None
    verdict_ref: Annotated[str, bounded(512)] | None = None
    cost_counters: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _bound(self) -> Self:
        if self.phase in _BOUND_PHASES and (self.engineering_job_id is None or self.handoff_request_ref is None):
            raise ValueError("engineering_job_id and handoff_request_ref are required once the build is bound")
        return self
