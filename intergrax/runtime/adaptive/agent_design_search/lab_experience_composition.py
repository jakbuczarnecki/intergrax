# © Artur Czarnecki. All rights reserved.

"""LAB composition root of the ADAS experience source (AHS-XP-03).

Every ADAS search built for production is composed here, so the experience it recalls comes from the
Memory-owned ``TrustedExperiencePort`` and from nothing else. The LAB procedural ``AdasExperienceMemory``
is not a default of any search built through this module.

Recall-only is the default. Publication of a sealed outcome stays disabled unless the caller supplies an
explicit ``LabPublicationConsent`` bound to the identity's tenant and workspace; the Memory port then still
applies its own publisher grants. W7D-7 consent is pending, so no caller in this repository supplies one.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.execution_budget_ledger_port import ExecutionBudgetLedgerPort
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.memory.contracts.trusted_experience import TrustedExperiencePort
from intergrax.runtime.adaptive.agent_design_search.archive import AgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.candidate_evaluator import AgentCandidateEvaluator
from intergrax.runtime.adaptive.agent_design_search.canonical_execution_adapter import AdasProductionExecution
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    W2AgentCandidateDraft,
    W2AgentDesignObjective,
)
from intergrax.runtime.adaptive.agent_design_search.experience_port_adapter import (
    DEFAULT_LAB_EXPERIENCE_CONFIDENCE,
    PortExperienceMemory,
    build_default_experience_memory,
)
from intergrax.runtime.adaptive.agent_design_search.experience_strategy import (
    ExperienceGuidedVariantStrategy,
    propose_w2_with_experience,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import AdasExperimentBridge
from intergrax.runtime.adaptive.agent_design_search.search_controller import (
    AdasAdmissionContext,
    AdasPublicationSettings,
    AgentDesignSearchController,
)
from intergrax.runtime.adaptive.agent_design_search.search_policy import AgentDesignSearchPolicy
from intergrax.runtime.adaptive.agent_design_search.static_gate import AgentStaticGate
from intergrax.runtime.adaptive.agent_design_search.strategies import RuleBasedW2VariantStrategy
from intergrax.runtime.adaptive.agent_design_search.trials import AdasReservingAccountingPort
from intergrax.runtime.adaptive.agent_design_search.w2_search import W2DesignSearchController
from intergrax.runtime.adaptive.agent_design_search.w2_store import InMemoryW2Store

__all__ = [
    "LabExperienceComposition",
    "LabPublicationConsent",
    "LabW2ExperienceStrategy",
    "compose_lab_experience",
    "compose_lab_search_controller",
    "compose_lab_w2_search_controller",
]


@dataclass(frozen=True, slots=True)
class LabPublicationConsent:
    """Explicit authorization to publish LAB experience for one tenant and workspace."""

    consent_ref: str
    tenant_id: str
    workspace_id: str

    def __post_init__(self) -> None:
        if not (self.consent_ref.strip() and self.tenant_id.strip() and self.workspace_id.strip()):
            raise ValueError("publication consent needs a reference, a tenant and a workspace")


class LabW2ExperienceStrategy:
    """W2 proposals guided by recall through the Memory port only."""

    def __init__(
        self,
        *,
        memory: PortExperienceMemory,
        identity: RequestIdentity,
        max_age: timedelta,
        clock: Callable[[], datetime],
    ) -> None:
        self.memory = memory
        self._identity = identity
        self._max_age = max_age
        self._clock = clock

    def propose(
        self,
        *,
        objective: W2AgentDesignObjective,
        search_run_id: str,
        baseline_merge_strategy: MergeStrategy,
        baseline_max_parallel_nodes: int | None,
    ) -> tuple[W2AgentCandidateDraft, ...]:
        return propose_w2_with_experience(
            memory=self.memory,
            identity=self._identity,
            objective=objective,
            search_run_id=search_run_id,
            baseline_merge_strategy=baseline_merge_strategy,
            baseline_max_parallel_nodes=baseline_max_parallel_nodes,
            reference_time=self._clock(),
            max_age=self._max_age,
            base=RuleBasedW2VariantStrategy(),
        )


@dataclass(frozen=True, slots=True)
class LabExperienceComposition:
    """The experience source of one composed search: Memory-port recall, optional publication."""

    recaller: PortExperienceMemory
    strategy: ExperienceGuidedVariantStrategy
    w2_strategy: LabW2ExperienceStrategy
    publication: AdasPublicationSettings | None


def _utc_now() -> datetime:
    return datetime.now(UTC)


def compose_lab_experience(
    *,
    port: TrustedExperiencePort,
    archive: AgentDesignArchive,
    identity: RequestIdentity,
    publication_consent: LabPublicationConsent | None = None,
    retention: timedelta = timedelta(days=90),
    max_age: timedelta = timedelta(days=30),
    confidence: float = DEFAULT_LAB_EXPERIENCE_CONFIDENCE,
    clock: Callable[[], datetime] = _utc_now,
) -> LabExperienceComposition:
    """Default experience source: recall through ``port``; publication only with an explicit consent."""
    recaller = build_default_experience_memory(port=port, archive=archive, confidence=confidence)
    publication: AdasPublicationSettings | None = None
    if publication_consent is not None:
        if publication_consent.tenant_id != identity.tenant_id:
            raise ValueError("publication consent does not match the identity tenant")
        publication = AdasPublicationSettings(publisher=recaller, identity=identity, retention=retention)
    return LabExperienceComposition(
        recaller=recaller,
        strategy=ExperienceGuidedVariantStrategy(memory=recaller, identity=identity, max_age=max_age, clock=clock),
        w2_strategy=LabW2ExperienceStrategy(memory=recaller, identity=identity, max_age=max_age, clock=clock),
        publication=publication,
    )


def compose_lab_search_controller(
    *,
    experience: LabExperienceComposition,
    archive: AgentDesignArchive,
    static_gate: AgentStaticGate,
    evaluator: AgentCandidateEvaluator,
    policy: AgentDesignSearchPolicy,
    task_input: str,
    baseline_merge_strategy: MergeStrategy,
    admission_context: AdasAdmissionContext,
    experiment_bridge: AdasExperimentBridge | None = None,
    production_execution: AdasProductionExecution | None = None,
    **options: Any,
) -> AgentDesignSearchController:
    """W1 search whose strategy and publication come only from ``experience``."""
    return AgentDesignSearchController(
        archive=archive,
        static_gate=static_gate,
        strategy=experience.strategy,
        experiment_bridge=experiment_bridge,
        production_execution=production_execution,
        evaluator=evaluator,
        policy=policy,
        task_input=task_input,
        baseline_merge_strategy=baseline_merge_strategy,
        admission_context=admission_context,
        publication=experience.publication,
        **options,
    )


def compose_lab_w2_search_controller(
    *,
    experience: LabExperienceComposition,
    archive: AgentDesignArchive,
    store: InMemoryW2Store,
    static_gate: AgentStaticGate,
    evaluator: AgentCandidateEvaluator,
    ledger: ExecutionBudgetLedgerPort,
    accounting: AdasReservingAccountingPort,
    task_input: str,
    admission_context: AdasAdmissionContext,
    experiment_bridge: AdasExperimentBridge | None = None,
    production_execution: AdasProductionExecution | None = None,
) -> W2DesignSearchController:
    """W2 search whose proposals are guided by Memory-port recall."""
    return W2DesignSearchController(
        archive=archive,
        store=store,
        static_gate=static_gate,
        strategy=experience.w2_strategy,
        experiment_bridge=experiment_bridge,
        production_execution=production_execution,
        evaluator=evaluator,
        ledger=ledger,
        accounting=accounting,
        task_input=task_input,
        admission_context=admission_context,
    )
