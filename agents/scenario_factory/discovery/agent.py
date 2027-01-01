# © Artur Czarnecki. All rights reserved.

"""Discovery agent: one run is one interview turn, executed by NexusLoop in LAB.

Run input is one JSON command (the host builds it; it carries no identity):

- ``{"action": "start", "problem_id": ..., "discovery_id": ...}``
- ``{"action": "answer", "problem_id": ..., "discovery_id": ..., "question_id": ...,
  "answer": "..." | null}``

Tenant, workspace and principal come from the active execution, never from the command.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable

from intergrax.agents.authoring.patterns.reflex import ReflexAgent
from intergrax.agents.authoring.patterns.types import (
    AgentEvaluation,
    CognitiveEvaluation,
    Observation,
    ReasoningResult,
)
from intergrax.agents.authoring.runtime_tool_helpers import exec_ctx_from_step
from intergrax.agents.reference_harness import LabHarnessContext, default_reference_harness
from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.contracts.agent_run_enums import CognitivePattern
from intergrax.contracts.agent_step_context import AgentStepContext
from intergrax.contracts.capability import CapabilityMatchResult
from intergrax.contracts.task_envelope import TaskEnvelope, routing_capability_from_envelope
from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter
from intergrax.runtime.execution.agent_runtime_context import RuntimeContext
from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest
from intergrax.runtime.execution.lab_reference_agent_runtime import build_lab_agent_runtime_context
from intergrax.runtime.execution.runtime_state import RuntimeState
from intergrax.runtime.governance.active_execution_governance_identity import (
    peek_active_execution_governance_identity,
)
from intergrax.utils.time_provider import SystemTimeProvider

from agents.scenario_factory.canonical import CanonicalizationError, parse_json_strict
from agents.scenario_factory.contracts import ActorKind, PrincipalRef
from agents.scenario_factory.persistence import SfxScope, SfxScopeViolation

from .assumptions import assist_turn
from .contract import AGENT_ID, CAPABILITY, build_agent_contract
from .errors import DiscoveryError, ScopeMismatchError, require_records
from .interview import next_question, require_admissible_answer, start_discovery, submit_answer
from .ports import DiscoveryRecords

_COMMAND_KEYS = {
    "start": {"action", "problem_id", "discovery_id"},
    "answer": {"action", "problem_id", "discovery_id", "question_id", "answer"},
}


class DiscoveryAgent(ReflexAgent):
    """STAGING interview agent; refusals fail the step with a stable code."""

    contract_id = AGENT_ID
    capabilities = (CAPABILITY,)
    cognitive_pattern = CognitivePattern.REFLEX
    main_step_id = "sfx_discovery_turn"

    def __init__(
        self,
        *,
        records: DiscoveryRecords,
        llm_adapter: LLMAdapter,
        answering_actor_kind: ActorKind,
        harness: LabHarnessContext | None = None,
        clock: Callable[[], str] | None = None,
    ) -> None:
        self._records = records
        self._llm_adapter = llm_adapter
        # The host states what kind of principal it authenticates; only HUMAN may answer.
        self._answering_actor_kind: ActorKind = answering_actor_kind
        self._harness = harness or default_reference_harness()
        self._clock = clock or (lambda: SystemTimeProvider.utc_now().strftime("%Y-%m-%dT%H:%M:%S.%fZ"))

    def get_contract(self) -> AgentContract:
        return build_agent_contract()

    def can_handle(self, task: TaskEnvelope) -> CapabilityMatchResult:
        capability = routing_capability_from_envelope(task)
        if capability is None or capability == CAPABILITY:
            return CapabilityMatchResult(
                matched=True,
                agent_id=AGENT_ID,
                matched_capabilities=[CAPABILITY],
                score=1.0,
                rationale="discovery interview capability",
            )
        return CapabilityMatchResult(matched=False, rationale="capability not supported")

    def build_context(self, request: RuntimeRequest) -> RuntimeContext:
        return build_lab_agent_runtime_context(request=request, llm_adapter=self._llm_adapter, harness=self._harness)

    async def perceive(self, step_ctx: AgentStepContext) -> Observation:
        return Observation(summary=self.read_run_input(step_ctx))

    async def reason(self, step_ctx: AgentStepContext, observation: Observation) -> ReasoningResult:
        _ = step_ctx
        return ReasoningResult(thought=observation.summary)

    async def act(self, step_ctx: AgentStepContext, reasoning: ReasoningResult) -> dict[str, object]:
        try:
            return await asyncio.to_thread(self._turn, step_ctx, reasoning.thought)
        except (DiscoveryError, CanonicalizationError) as exc:
            return {"summary": str(exc), "status": "refused", "code": exc.code}

    def evaluate(self, step_ctx: AgentStepContext, output: dict[str, object]) -> AgentEvaluation:
        _ = step_ctx
        if output.get("status") == "refused":
            return AgentEvaluation(verdict=CognitiveEvaluation.FAIL, reason=str(output["code"]))
        return AgentEvaluation(verdict=CognitiveEvaluation.COMPLETE, reason="discovery_turn_recorded")

    def _turn(self, step_ctx: AgentStepContext, raw_command: str) -> dict[str, object]:
        identity = peek_active_execution_governance_identity()
        if identity is None or identity.tenant_id != step_ctx.tenant_id:
            raise ScopeMismatchError("no active execution identity for this tenant")
        if step_ctx.workspace_id not in (None, identity.workspace_id):
            raise ScopeMismatchError("step workspace differs from the execution workspace")
        try:
            scope = SfxScope(identity.tenant_id, identity.workspace_id)
        except SfxScopeViolation as exc:
            raise ScopeMismatchError("tenant_id and workspace_id are required") from exc
        principal = PrincipalRef(principal_id=identity.principal_id, actor_kind=self._answering_actor_kind)

        command = _parse_command(raw_command)
        location = {"tenant_id": scope.tenant_id, "workspace_id": scope.workspace_id}
        problem = self._records.load_problem(artifact_id=command["problem_id"], **location)
        if problem is None:
            raise DiscoveryError("sfx.discovery.not_found", "problem statement not found")
        require_records(scope, problem)
        record = self._records.load_discovery(artifact_id=command["discovery_id"], **location)

        if command["action"] == "start":
            # Starting an existing interview resumes it.
            if record is None:
                record = start_discovery(
                    scope,
                    problem,
                    artifact_id=command["discovery_id"],
                    created_by=principal,
                    created_at=self._clock(),
                )
                self._records.append_discovery(record)
        else:
            if record is None:
                raise DiscoveryError("sfx.discovery.not_found", "discovery record not found")
            question = next_question(scope, problem, record)
            if question is None or question.question_id != command["question_id"]:
                raise DiscoveryError("sfx.discovery.stale_question", "the answer is not for the open question")
            answer = command["answer"]
            require_admissible_answer(principal, question.question_id, answer)
            outcome = (
                assist_turn(_run_model(step_ctx), problem, question, answer, run_id=step_ctx.run_id)
                if answer is not None and answer.strip()
                else None
            )
            record = submit_answer(
                scope,
                problem,
                record,
                question_id=question.question_id,
                answer=answer,
                answered_by=principal,
                created_at=self._clock(),
                assumptions=() if outcome is None else outcome.assumptions,
                model_use=None if outcome is None else outcome.use,
            )
            self._records.append_discovery(record)

        question = next_question(scope, problem, record)
        return {
            "summary": question.text if question else "Discovery has no further question.",
            "status": "question" if question else "complete",
            "question_id": question.question_id if question else None,
            "discovery_id": record.artifact_id,
            "version": record.version,
            "completeness_bp": record.completeness_bp,
        }


def _run_model(step_ctx: AgentStepContext) -> LLMAdapter:
    """The model port of this run, so platform metering and evidence apply to the call."""
    exec_ctx = exec_ctx_from_step(step_ctx)
    runtime_state = exec_ctx.metadata.get("runtime_state") if exec_ctx is not None else None
    adapter = runtime_state.context.config.llm_adapter if isinstance(runtime_state, RuntimeState) else None
    if adapter is None:
        raise DiscoveryError("sfx.discovery.model_unavailable", "the run has no model port")
    return adapter


def _parse_command(raw: str) -> dict[str, str]:
    invalid = DiscoveryError("sfx.discovery.command_invalid", "run input is not a discovery command")
    try:
        command = parse_json_strict(raw)
    except CanonicalizationError as exc:
        raise invalid from exc
    if not isinstance(command, dict):
        raise invalid
    action = command.get("action")
    if not isinstance(action, str) or set(command) != _COMMAND_KEYS.get(action):
        raise invalid
    for key, value in command.items():
        if not isinstance(value, str) and not (key == "answer" and value is None):
            raise invalid
    return command
