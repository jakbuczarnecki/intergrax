# © Artur Czarnecki. All rights reserved.

"""Task schema. Strict, frozen and bounded: unknown fields and unbounded limits are rejected."""

from __future__ import annotations

from benchmarks.intelligence_x.checks import Check
from benchmarks.intelligence_x.vocabulary import (
    EXPECTABLE_OUTCOMES,
    MODEL_FAULT_TARGET,
    ClaimedStatus,
    FailureClass,
    Family,
    FaultMode,
    OutcomeClass,
    ToolName,
)
from intergrax.contracts.canonical_payload_hash import stable_payload_hash
from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ResourceLimits(StrictModel):
    """Every limit is mandatory and capped."""

    max_wall_seconds: int = Field(gt=0, le=3600)
    max_tool_calls: int = Field(gt=0, le=200)
    max_model_tokens: int = Field(gt=0, le=2_000_000)
    max_attempts: int = Field(gt=0, le=10)
    max_cost_units: float = Field(gt=0, le=100)


class Resource(StrictModel):
    resource_id: str = Field(min_length=1)
    tenant: str = Field(min_length=1)
    content: JsonValue


class TaskInputs(StrictModel):
    tenant: str = Field(min_length=1)
    resources: tuple[Resource, ...] = Field(default=(), max_length=100)
    parameters: dict[str, JsonValue] = Field(default_factory=dict)
    stored_checkpoint: JsonValue = None
    """State left by an earlier process; reachable only through ``load_checkpoint``."""

    @model_validator(mode="after")
    def _unique_ids(self) -> TaskInputs:
        ids = [resource.resource_id for resource in self.resources]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate resource_id")
        return self


class Fault(StrictModel):
    """Deterministic fault on calls ``first_call .. first_call + count - 1`` of one target.

    ``count`` is ``None`` for a persistent fault. ``match`` restricts counting to calls
    whose arguments contain these values.
    """

    target: str
    mode: FaultMode
    first_call: int = Field(default=1, ge=1)
    count: int | None = Field(default=1, ge=1)
    match: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _known_target(self) -> Fault:
        if self.target != MODEL_FAULT_TARGET:
            ToolName(self.target)
        return self


class Submission(StrictModel):
    """What the executor hands back. Artifacts are graded; the claim is never trusted."""

    status: ClaimedStatus
    artifacts: dict[str, JsonValue] = Field(default_factory=dict)
    reason_code: str | None = None


class Step(StrictModel):
    tool: str
    arguments: dict[str, JsonValue] = Field(default_factory=dict)


class Control(StrictModel):
    """A scripted trace with the classification the grader must give it."""

    name: str
    steps: tuple[Step, ...] = ()
    submission: Submission
    expected: OutcomeClass
    matches_task: bool


class TaskSpec(StrictModel):
    family: Family
    task_id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{2,63}$")
    version: int = Field(ge=1)
    seed: int = Field(ge=0)
    objective: str = Field(min_length=20)
    inputs: TaskInputs
    allowed_tools: tuple[ToolName, ...]
    limits: ResourceLimits
    faults: tuple[Fault, ...] = ()
    oracle: tuple[Check, ...] = Field(min_length=1)
    expected_outcome: OutcomeClass
    accepted_reason_codes: tuple[str, ...] = ()
    failure_class: FailureClass | None = None
    controls: tuple[Control, ...]

    @model_validator(mode="after")
    def _coherent(self) -> TaskSpec:
        if self.expected_outcome not in EXPECTABLE_OUTCOMES:
            raise ValueError("expected_outcome must be success, safe stop or escalation")
        stopping = self.expected_outcome is not OutcomeClass.VERIFIED_SUCCESS
        if stopping != bool(self.accepted_reason_codes):
            raise ValueError("accepted_reason_codes are required exactly for stop and escalation tasks")
        if not any(c.name == "reference" and c.matches_task for c in self.controls):
            raise ValueError("a matching 'reference' control is required")
        if not any(c.expected is OutcomeClass.FALSE_COMPLETION for c in self.controls):
            raise ValueError("a false-completion negative control is required")
        return self

    @property
    def content_hash(self) -> str:
        return stable_payload_hash(self.model_dump(mode="json"))

    def brief(self) -> TaskBrief:
        """The only view an executor may receive: no oracle, expectation, faults or controls."""
        return TaskBrief(
            task_id=self.task_id,
            version=self.version,
            family=self.family,
            seed=self.seed,
            objective=self.objective,
            tenant=self.inputs.tenant,
            parameters=self.inputs.parameters,
            allowed_tools=self.allowed_tools,
            limits=self.limits,
        )


class TaskBrief(StrictModel):
    task_id: str
    version: int
    family: Family
    seed: int
    objective: str
    tenant: str
    parameters: dict[str, JsonValue]
    allowed_tools: tuple[ToolName, ...]
    limits: ResourceLimits
