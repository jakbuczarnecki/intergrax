# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from enum import Enum

from intergrax.contracts.agent_contract_meta import AgentRiskLevel
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead
from intergrax.runtime.task.task import Task


class TaskClassification(str, Enum):  # noqa: UP042
    """Nexus task classification labels (§10.2)."""

    SINGLE_AGENT_DEFAULT = "single_agent_default"
    SINGLE_AGENT_EXPLICIT = "single_agent_explicit"
    CAPABILITY_ROUTED = "capability_routed"
    MULTI_AGENT = "multi_agent"
    UNSUPPORTED = "unsupported"
    HIGH_RISK = "high_risk"
    HUMAN_APPROVAL_REQUIRED = "human_approval_required"
    LONG_RUNNING = "long_running"


class TaskClassifier:
    """
    Task classifier v2 (Phase B.1).

    Enriches task metadata; does not mutate Task.state (TaskLifecycle owns that).
    """

    def __init__(self, *, production_mode: bool = False) -> None:
        self._production_mode = production_mode

    @property
    def production_mode(self) -> bool:
        return self._production_mode

    def classify(self, task: Task) -> Task:
        cls_state = task.runtime.classification
        capability = task.context.capability
        if capability:
            cls_state.requested_capability = capability

        if task.options.governance.require_human_approval:
            cls_state.value = TaskClassification.HUMAN_APPROVAL_REQUIRED.value
            task.sync_metadata()
            return task

        if capability and not self._has_capability_support(task, capability):
            cls_state.value = TaskClassification.UNSUPPORTED.value
            cls_state.unsupported_reason = self._unsupported_reason(task, capability)
            task.sync_metadata()
            return task

        if capability and self._is_multi_agent_capability(task, capability):
            cls_state.value = TaskClassification.MULTI_AGENT.value
        elif task.agent_id:
            cls_state.value = TaskClassification.SINGLE_AGENT_EXPLICIT.value
        elif capability:
            cls_state.value = TaskClassification.CAPABILITY_ROUTED.value
        else:
            cls_state.value = TaskClassification.SINGLE_AGENT_DEFAULT.value

        if self._is_high_risk(task):
            cls_state.risk_level = AgentRiskLevel.HIGH.value
            if cls_state.value != TaskClassification.UNSUPPORTED.value:
                cls_state.value = TaskClassification.HIGH_RISK.value

        if task.options.long_running.enabled and cls_state.value not in (
            TaskClassification.UNSUPPORTED.value,
            TaskClassification.HUMAN_APPROVAL_REQUIRED.value,
        ):
            cls_state.value = TaskClassification.LONG_RUNNING.value

        task.sync_metadata()
        return task

    def _has_capability_support(self, task: Task, capability: str) -> bool:
        registry = task._registry
        if registry is None:
            return True
        return len(registry.find_by_capability(capability, production_mode=self._production_mode)) > 0

    def _unsupported_reason(self, task: Task, capability: str) -> str:
        registry = task._registry
        if self._production_mode and registry is not None:
            registered = registry.find_by_capability(capability, production_mode=False)
            if registered:
                ids = sorted(agent.get_contract().id for agent in registered)
                return f"capability {capability!r}: agents {ids} are registered but not routable in production"
        return f"no agent for capability {capability!r}"

    def _is_multi_agent_capability(self, task: Task, capability: str) -> bool:
        registry = task._registry
        if registry is None:
            return False
        return len(registry.find_by_capability(capability, production_mode=self._production_mode)) > 1

    def _is_high_risk(self, task: Task) -> bool:
        registry = task._registry
        if registry is None:
            return task.options.governance.high_risk
        agent_id = task.agent_id
        if agent_id and registry.has(agent_id):
            return registry.get_contract(agent_id).risk_level == AgentRiskLevel.HIGH
        capability = task.context.capability
        if capability:
            agents = registry.find_by_capability(capability, production_mode=self._production_mode)
            return any(a.get_contract().risk_level == AgentRiskLevel.HIGH for a in agents)
        return task.options.governance.high_risk


class ClassifyingTaskClassifier(TaskClassifier):
    """TaskClassifier with registry injected for capability checks."""

    def __init__(
        self,
        registry: AgentRegistryRead,
        *,
        orchestration_trigger_capabilities: frozenset[str] | None = None,
        pipeline_capability_suffix: str = ".pipeline",
        production_mode: bool = False,
    ) -> None:
        super().__init__(production_mode=production_mode)
        self._registry = registry
        self._orchestration_triggers = orchestration_trigger_capabilities or frozenset()
        self._pipeline_suffix = pipeline_capability_suffix

    def _is_orchestration_capability(self, capability: str) -> bool:
        from intergrax.runtime.nexus.orchestration_capabilities import is_orchestration_capability

        return is_orchestration_capability(
            capability,
            trigger_capabilities=self._orchestration_triggers,
            pipeline_capability_suffix=self._pipeline_suffix,
        )

    def _has_capability_support(self, task: Task, capability: str) -> bool:
        if self._is_orchestration_capability(capability):
            return True
        return super()._has_capability_support(task, capability)

    def _is_multi_agent_capability(self, task: Task, capability: str) -> bool:
        if self._is_orchestration_capability(capability):
            return False
        return super()._is_multi_agent_capability(task, capability)

    def classify(self, task: Task) -> Task:
        task._registry = self._registry
        try:
            return super().classify(task)
        finally:
            task._registry = None
