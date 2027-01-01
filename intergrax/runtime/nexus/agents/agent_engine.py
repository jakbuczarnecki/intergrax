# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

from typing import Any

from intergrax.agents.authoring.acp_run import run_acp_session
from intergrax.agents.authoring.base import IntergraxAgent
from intergrax.agents.persistence.checkpoint_store import AgentCheckpointStore
from intergrax.agents.uaep_protocol import supports_uaep
from intergrax.contracts.agent_decision import AgentDecision, AgentDecisionType
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.agent_run import AgentRunResult
from intergrax.contracts.execution_identity import (
    peek_active_execution_id,
    peek_active_execution_identity,
)
from intergrax.contracts.middleware_hook_action import HookAction
from intergrax.contracts.runtime_policy import PolicyAction, PolicyDecision
from intergrax.contracts.tier2_agent import Tier2Agent
from intergrax.contracts.validation import ValidationResult
from intergrax.runtime.events.event_bus import RuntimeEventBus
from intergrax.runtime.execution.agent_runtime_io import RuntimeAnswer, RuntimeRequest
from intergrax.runtime.interrupts.handler import GovernanceResolution
from intergrax.runtime.middleware.pipeline import MiddlewarePipeline
from intergrax.runtime.nexus.agents.runtime_answer_mapping import runtime_answer_to_agent_result
from intergrax.runtime.nexus.agents.runtime_request_bridge import (
    acp_session_enabled,
    agent_run_result_to_runtime_answer,
    runtime_request_to_agent_run,
)
from intergrax.runtime.nexus.artifacts.citation import cite_produced_artifacts
from intergrax.runtime.nexus.artifacts.execution_lineage import collect_writing_executions
from intergrax.runtime.nexus.artifacts.store_base import ArtifactStore
from intergrax.runtime.nexus.posture_contract import declared_production_mode
from intergrax.runtime.nexus.uaep import UAEPBlockedError, UAEPExecutor
from intergrax.runtime.policy.policy_engine import PolicyEngine, coerce_policy_engine
from intergrax.runtime.policy.runtime_policy_engine import RuntimePolicyEngine
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead
from intergrax.runtime.sandbox.manager import SandboxSessionManager
from intergrax.runtime.task_memory.persistence_contract import TaskMemoryPersistence
from intergrax.runtime.workspace.manager import ShadowWorkspaceManager

_DEFAULT_UAEP = UAEPExecutor()
_HOOK_BLOCK_RULE_ID = "runtime.middleware_hook_block"


def _blocked_execution_result(agent_id: str, run_id: str, blocked: UAEPBlockedError) -> AgentExecutionResult:
    """A hook ``BLOCK`` is a denial and is recorded as one, so no retry, role exchange or replan repeats it."""
    execution = AgentExecutionResult(
        agent_id=agent_id,
        run_id=run_id,
        status=AgentExecutionStatus.FAILED,
        summary="",
        errors=[str(blocked)],
    )
    if blocked.hook_action is HookAction.BLOCK:
        decision = AgentDecision(type=AgentDecisionType.FAIL, reason=str(blocked))
        denial = GovernanceResolution(
            policy_decision=PolicyDecision(
                action=PolicyAction.DENY,
                reason=str(blocked),
                policy_rule_id=_HOOK_BLOCK_RULE_ID,
            ),
            agent_decision=decision,
        )
        execution.agent_decision = decision
        execution.structured_data = {"governance": denial.model_dump()}
    return execution


class AgentEngine:
    """
    Tier-2 → Tier-1 bridge (§42.19, §42.44).

    Resolves agents and executes via typed ACP session or UAEP bridge.
    Legacy pipeline fallback removed — ACP-only execution (ACP-CLOSE-LEG-5).
    """

    def __init__(
        self,
        agents: dict[str, Tier2Agent] | AgentRegistryRead,
        *,
        event_bus: RuntimeEventBus | None = None,
        middleware: MiddlewarePipeline | None = None,
        uaep_executor: UAEPExecutor | None = None,
        policy_engine: PolicyEngine | RuntimePolicyEngine | None = None,
        shadow_manager: ShadowWorkspaceManager | None = None,
        sandbox_manager: SandboxSessionManager | None = None,
        task_memory_store: TaskMemoryPersistence | None = None,
        production_mode: bool = False,
        agent_checkpoint_store: AgentCheckpointStore | None = None,
        artifact_store: ArtifactStore | None = None,
    ) -> None:
        # With a store, a result cites the tool artifacts its own execution wrote.
        self._artifact_store = artifact_store
        if isinstance(agents, dict):
            self._registry = None
            self._agents = agents
        else:
            self._registry = agents
            self._agents = None
        self._production_mode = production_mode
        self._agent_checkpoint_store = agent_checkpoint_store
        executor_posture = declared_production_mode(uaep_executor)
        if uaep_executor is not None and production_mode and executor_posture is not True:
            raise ValueError(
                "production_mode requires a UAEP executor built with production_mode=True.",
            )
        self._uaep = uaep_executor or UAEPExecutor(
            middleware=middleware,
            event_bus=event_bus,
            policy_engine=coerce_policy_engine(policy_engine),
            shadow_manager=shadow_manager,
            sandbox_manager=sandbox_manager,
            task_memory_store=task_memory_store,
            production_mode=production_mode,
        )

    @property
    def production_mode(self) -> bool:
        """The posture the engine was built with (the UAEP executor it uses is checked separately)."""
        return self._production_mode

    @property
    def registry(self) -> AgentRegistryRead | None:
        return self._registry

    @property
    def uaep_executor(self) -> UAEPExecutor:
        return self._uaep

    @property
    def shadow_manager(self) -> ShadowWorkspaceManager:
        return self._uaep.shadow_manager

    @property
    def sandbox_manager(self) -> SandboxSessionManager:
        return self._uaep.sandbox_manager

    async def run(self, request: RuntimeRequest) -> RuntimeAnswer:
        agent = self._resolve_agent(request)
        return await self._execute_agent_impl(
            agent,
            request,
            self._uaep,
            registry=self._registry,
            agent_checkpoint_store=self._agent_checkpoint_store,
        )

    async def run_with_result(self, request: RuntimeRequest) -> AgentExecutionResult:
        agent = self._resolve_agent(request)
        contract = self._resolve_agent_contract(agent)
        run_id = request.run_id
        try:
            with collect_writing_executions() as writing_executions:
                answer, validation, governance, structured_data = await self._execute_agent_impl(
                    agent,
                    request,
                    self._uaep,
                    registry=self._registry,
                    agent_checkpoint_store=self._agent_checkpoint_store,
                )
        except UAEPBlockedError as exc:
            return _blocked_execution_result(contract.id, run_id, exc)
        execution = runtime_answer_to_agent_result(
            answer,
            agent_id=contract.id,
            valid=validation.valid,
            validation_errors=validation.errors,
            governance=governance,
        )
        if structured_data:
            execution.structured_data.update(structured_data)
        identity = peek_active_execution_identity()
        if self._artifact_store is not None and identity is not None and str(identity[0]) == run_id:
            active_execution = peek_active_execution_id()
            if active_execution is not None:
                writing_executions.add(str(active_execution))
            cite_produced_artifacts(
                execution,
                self._artifact_store,
                tenant_id=str(request.tenant_id),
                task_id=str(request.task_id),
                run_id=run_id,
                attempt_id=str(identity[1]),
                execution_ids=frozenset(writing_executions),
            )
        return execution

    def _resolve_agent_contract(self, agent: Tier2Agent):
        author_contract = agent.get_contract()
        if self._registry is not None and self._registry.has(author_contract.id):
            return self._registry.get_contract(author_contract.id)
        return author_contract

    def _resolve_agent(self, request: RuntimeRequest) -> Tier2Agent:
        agent_id = request.agent_id
        if not agent_id:
            raise ValueError("request.agent_id must be provided.")
        if self._registry is not None:
            if not self._registry.is_routable(
                agent_id,
                production_mode=self._production_mode,
            ):
                raise ValueError(f"Agent '{agent_id}' is not routable in current mode.")
            return self._registry.get(agent_id)
        agent = self._agents.get(agent_id)
        if agent is None:
            raise ValueError(f"Agent '{agent_id}' is not registered.")
        return agent

    @staticmethod
    def _resolve_static_executor(
        uaep_executor: UAEPExecutor | None,
        event_bus: RuntimeEventBus | None,
    ) -> UAEPExecutor:
        if uaep_executor is not None:
            return uaep_executor
        if event_bus is not None:
            return UAEPExecutor(event_bus=event_bus)
        return _DEFAULT_UAEP

    @staticmethod
    async def run_agent(
        agent: Tier2Agent,
        request: RuntimeRequest,
        *,
        uaep_executor: UAEPExecutor | None = None,
        event_bus: RuntimeEventBus | None = None,
        registry: AgentRegistryRead | None = None,
    ) -> RuntimeAnswer:
        executor = AgentEngine._resolve_static_executor(uaep_executor, event_bus)
        answer, _validation, _governance, _structured = await AgentEngine._execute_agent_impl(
            agent,
            request,
            executor,
            registry=registry,
        )
        return answer

    @staticmethod
    async def run_agent_with_result(
        agent: Tier2Agent,
        request: RuntimeRequest,
        *,
        uaep_executor: UAEPExecutor | None = None,
        event_bus: RuntimeEventBus | None = None,
        registry: AgentRegistryRead | None = None,
    ) -> AgentExecutionResult:
        executor = AgentEngine._resolve_static_executor(uaep_executor, event_bus)
        contract = agent.get_contract()
        if registry is not None and registry.has(contract.id):
            contract = registry.get_contract(contract.id)
        run_id = request.run_id
        try:
            answer, validation, governance, structured_data = await AgentEngine._execute_agent_impl(
                agent,
                request,
                executor,
                registry=registry,
            )
        except UAEPBlockedError as exc:
            return _blocked_execution_result(contract.id, run_id, exc)
        execution = runtime_answer_to_agent_result(
            answer,
            agent_id=contract.id,
            valid=validation.valid,
            validation_errors=validation.errors,
            governance=governance,
        )
        if structured_data:
            execution.structured_data.update(structured_data)
        return execution

    @staticmethod
    async def _execute_agent_impl(
        agent: Tier2Agent,
        request: RuntimeRequest,
        uaep_executor: UAEPExecutor,
        *,
        registry: AgentRegistryRead | None = None,
        agent_checkpoint_store: AgentCheckpointStore | None = None,
    ) -> tuple[
        RuntimeAnswer,
        ValidationResult,
        GovernanceResolution | None,
        dict[str, Any],
    ]:
        if isinstance(agent, IntergraxAgent) and acp_session_enabled(request):
            contract = agent.get_contract()
            agent_run = runtime_request_to_agent_run(request, contract=contract)
            result = await run_acp_session(
                agent,
                agent_run,
                agent_checkpoint_store=agent_checkpoint_store,
            )
            if not isinstance(result, AgentRunResult):
                raise TypeError("IntergraxAgent.run must return AgentRunResult for ACP session")
            answer = agent_run_result_to_runtime_answer(result)
            validation = ValidationResult(
                valid=result.status.value == "succeeded",
                errors=[error.message for error in result.errors],
            )
            return answer, validation, None, dict(result.structured_data)

        if supports_uaep(agent):
            from intergrax.llm.messages import (
                STRUCTURED_MODEL_INPUT_REQUIRED_REASON,
                model_input_messages_from_metadata,
                requires_structured_model_input,
            )

            model_messages = model_input_messages_from_metadata(request.metadata)
            if requires_structured_model_input(model_messages):
                raise UAEPBlockedError(STRUCTURED_MODEL_INPUT_REQUIRED_REASON)
            author_contract = agent.get_contract()
            resolved_contract = author_contract
            if registry is not None and registry.has(author_contract.id):
                resolved_contract = registry.get_contract(author_contract.id)
            answer, validation, governance = await uaep_executor.execute(
                agent,
                request,
                contract=resolved_contract,
            )
            return answer, validation, governance, {}

        raise ValueError(
            f"{type(agent).__name__} is not executable: set acp.session.v1 metadata for "
            "IntergraxAgent ACP runs, implement UAEPAgent (get_steps/run_step), or migrate "
            "off legacy pipeline — use ACP on_next_step or UAEP test shim (ACP-CLOSE-LEG-5)."
        )
