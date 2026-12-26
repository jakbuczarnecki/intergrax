# © Artur Czarnecki. All rights reserved.

"""LAB composition root of the ADAS experience source (AHS-XP-03).

Every ADAS search built for production is composed here, so the experience it recalls comes from the
Memory-owned ``TrustedExperiencePort`` and from nothing else. The LAB procedural ``AdasExperienceMemory``
is not a default of any search built through this module.

Recall-only is the default. Publication of a sealed outcome stays disabled unless the caller supplies an
explicit ``LabPublicationConsent`` that a Memory-owned consent registry resolves to a recorded, unrevoked
Operator consent (W7D-7: LAB only). The registry issues the publication grant; every publication re-checks
it against the objective's tenant and workspace and the LAB environment marker, and the Memory port still
applies its own publisher grants. No caller in this repository supplies a consent.

Every call into the Memory service (recall, publication, feedback) is wired in ``compose_lab_experience``.
The service must check publication provenance against the sealed ADAS archive; one with only the
structural verifier is refused. ``build_lab_experience_service`` builds such a service.

Memory authorizes every read and quality change by caller. The composition grants nothing: whoever
builds the service grants ``read`` to the searching identity (``identity.user_id``) and ``read`` and
``administer`` to ``feedback_caller_id``. A missing search grant gives a refused recall, recorded in the
usage journal; a missing feedback grant gives a stated ``feedback_failed`` follow-up failure.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.execution_budget_ledger_port import ExecutionBudgetLedgerPort
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.memory.contracts.experience_consent import ExperienceConsentRegistryPort, ExperienceEnvironment
from intergrax.memory.contracts.experience_quality import (
    AuthorizedExperienceQualityPort,
    ExperienceProvenanceVerifier,
)
from intergrax.memory.contracts.trusted_experience import ExperienceScope, TrustedExperiencePort
from intergrax.memory.experience_consent_registry import experience_environment_from_env
from intergrax.memory.experience_quality import CallerBoundExperienceQuality
from intergrax.memory.stores.sqlite_trusted_experience_store import SQLiteTrustedExperienceService
from intergrax.runtime.adaptive.agent_design_search.archive import AgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.candidate_evaluator import AgentCandidateEvaluator
from intergrax.runtime.adaptive.agent_design_search.canonical_execution_adapter import AdasProductionExecution
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AgentDesignObjective,
    W2AgentCandidateDraft,
    W2AgentDesignObjective,
)
from intergrax.runtime.adaptive.agent_design_search.data_lifecycle import (
    AdasDataLifecycleEventSink,
    AdasDataOperationAuthorizer,
)
from intergrax.runtime.adaptive.agent_design_search.experience_completion import ExperienceFollowUpResult
from intergrax.runtime.adaptive.agent_design_search.experience_effect import ExperienceSearchSetting
from intergrax.runtime.adaptive.agent_design_search.experience_feedback import (
    ArchiveSearchOutcomeReader,
    ExperienceFeedback,
)
from intergrax.runtime.adaptive.agent_design_search.experience_port_adapter import (
    DEFAULT_LAB_EXPERIENCE_CONFIDENCE,
    ArchiveExperienceProvenanceVerifier,
    PortExperienceMemory,
    build_default_experience_memory,
)
from intergrax.runtime.adaptive.agent_design_search.experience_strategy import (
    ExperienceGuidedVariantStrategy,
    propose_w2_with_experience,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import AdasExperimentBridge
from intergrax.runtime.adaptive.agent_design_search.hooks import AgentDesignContext
from intergrax.runtime.adaptive.agent_design_search.search_controller import (
    AdasAdmissionContext,
    AdasPublicationSettings,
    AgentDesignSearchController,
)
from intergrax.runtime.adaptive.agent_design_search.search_envelope import AdasArmCostBound
from intergrax.runtime.adaptive.agent_design_search.search_policy import AgentDesignSearchPolicy
from intergrax.runtime.adaptive.agent_design_search.sqlite_experience_usage_journal import (
    SQLiteExperienceUsageJournal,
)
from intergrax.runtime.adaptive.agent_design_search.static_gate import AgentStaticGate
from intergrax.runtime.adaptive.agent_design_search.strategies import RuleBasedW2VariantStrategy
from intergrax.runtime.adaptive.agent_design_search.trials import AdasReservingAccountingPort
from intergrax.runtime.adaptive.agent_design_search.w2_search import W2DesignSearchController
from intergrax.runtime.adaptive.agent_design_search.w2_settings import W2SearchSettings
from intergrax.runtime.adaptive.agent_design_search.w2_store import InMemoryW2Store
from intergrax.runtime.governance.control_plane_mutation_authorization import (
    ControlPlaneMutationAuthorizationBoundary,
)

__all__ = [
    "LabExperienceComposition",
    "LabExperienceFollowUp",
    "LabExperienceProvenanceRequired",
    "LabExperienceService",
    "LabPublicationConsent",
    "LabW2ExperienceStrategy",
    "build_lab_experience_service",
    "compose_lab_experience",
    "compose_lab_search_controller",
    "compose_lab_w2_search_controller",
]


@dataclass(frozen=True, slots=True)
class LabPublicationConsent:
    """Reference to a recorded Operator consent for one tenant and workspace; it authorizes nothing by itself."""

    consent_ref: str
    tenant_id: str
    workspace_id: str

    def __post_init__(self) -> None:
        if not (self.consent_ref.strip() and self.tenant_id.strip() and self.workspace_id.strip()):
            raise ValueError("publication consent needs a reference, a tenant and a workspace")


class LabExperienceService(TrustedExperiencePort, AuthorizedExperienceQualityPort, Protocol):
    """The Memory service a LAB composition needs: trusted experience and its quality controls."""

    @property
    def provenance_verifier(self) -> ExperienceProvenanceVerifier: ...


class LabExperienceProvenanceRequired(ValueError):
    """The Memory service does not check publication provenance against this archive."""


def build_lab_experience_service(
    db_path: str,
    *,
    archive: AgentDesignArchive,
    environment: Callable[[], ExperienceEnvironment] = experience_environment_from_env,
) -> SQLiteTrustedExperienceService:
    """The durable Memory service with provenance checked against the sealed evidence of ``archive``."""
    return SQLiteTrustedExperienceService(
        db_path,
        environment=environment,
        provenance_verifier=ArchiveExperienceProvenanceVerifier(archive=archive),
    )


def _require_archive_provenance(port: LabExperienceService, archive: AgentDesignArchive) -> None:
    verifier = port.provenance_verifier
    if not (isinstance(verifier, ArchiveExperienceProvenanceVerifier) and verifier.checks_against(archive)):
        raise LabExperienceProvenanceRequired(
            "the Memory service needs ArchiveExperienceProvenanceVerifier bound to the search archive"
        )


class LabExperienceFollowUp:
    """Records the experience setting of every search and applies feedback to what it used."""

    def __init__(
        self,
        *,
        journal: SQLiteExperienceUsageJournal,
        feedback: ExperienceFeedback,
        clock: Callable[[], datetime],
    ) -> None:
        self._journal = journal
        self._feedback = feedback
        self._clock = clock

    def after_search(
        self,
        *,
        objective: AgentDesignObjective | W2AgentDesignObjective,
        search_run_id: str,
        retrieval_enabled: bool,
    ) -> ExperienceFollowUpResult:
        failures: list[str] = []
        recorded = False
        try:
            self._journal.record_setting(
                ExperienceSearchSetting.for_objective(
                    objective,
                    search_run_id=search_run_id,
                    retrieval_enabled=retrieval_enabled,
                    recorded_at=self._clock(),
                )
            )
            recorded = True
        except Exception as exc:
            failures.append(f"setting_not_recorded:{type(exc).__name__}")
        report = None
        try:
            report = self._feedback.apply(
                tenant_id=objective.tenant_id,
                workspace_id=objective.workspace_id,
                search_run_id=search_run_id,
            )
        except Exception as exc:
            # Includes ExperienceWriteFailed; applying the same search again is safe.
            failures.append(f"feedback_failed:{type(exc).__name__}")
        return ExperienceFollowUpResult(recorded, report, tuple(failures))


class LabW2ExperienceStrategy:
    """W2 proposals guided by recall through the Memory port only."""

    def __init__(
        self,
        *,
        memory: PortExperienceMemory,
        identity: RequestIdentity,
        max_age: timedelta,
        clock: Callable[[], datetime],
        usage: SQLiteExperienceUsageJournal,
    ) -> None:
        self.usage = usage
        self.memory = memory
        self._identity = identity
        self._max_age = max_age
        self._clock = clock

    def without_experience(self) -> RuleBasedW2VariantStrategy:
        """The same proposals with no recall, for a protocol that records retrieval as off."""
        return RuleBasedW2VariantStrategy()

    def used_experience_ids(
        self, *, tenant_id: str, workspace_id: str, search_run_id: str, candidate_ids: tuple[str, ...]
    ) -> tuple[str, ...]:
        records = self.usage.for_search(tenant_id=tenant_id, workspace_id=workspace_id, search_run_id=search_run_id)
        by_candidate = {item.candidate_id: item.used_experience_ids for item in records}
        return tuple(
            dict.fromkeys(found for candidate_id in candidate_ids for found in by_candidate.get(candidate_id, ()))
        )

    def propose(
        self,
        *,
        objective: W2AgentDesignObjective,
        search_run_id: str,
        baseline_merge_strategy: MergeStrategy,
        baseline_max_parallel_nodes: int | None,
        context: AgentDesignContext,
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
            context=context,
            base=RuleBasedW2VariantStrategy(),
            usage=self.usage,
        )


@dataclass(frozen=True, slots=True)
class LabExperienceComposition:
    """The experience source of one composed search: Memory-port recall, optional publication."""

    recaller: PortExperienceMemory
    strategy: ExperienceGuidedVariantStrategy
    w2_strategy: LabW2ExperienceStrategy
    publication: AdasPublicationSettings | None
    journal: SQLiteExperienceUsageJournal
    follow_up: LabExperienceFollowUp


def _utc_now() -> datetime:
    return datetime.now(UTC)


def compose_lab_experience(
    *,
    port: LabExperienceService,
    archive: AgentDesignArchive,
    identity: RequestIdentity,
    feedback_caller_id: str,
    journal: SQLiteExperienceUsageJournal,
    publication_consent: LabPublicationConsent | None = None,
    consent_registry: ExperienceConsentRegistryPort | None = None,
    retention: timedelta = timedelta(days=90),
    max_age: timedelta = timedelta(days=30),
    confidence: float = DEFAULT_LAB_EXPERIENCE_CONFIDENCE,
    clock: Callable[[], datetime] = _utc_now,
) -> LabExperienceComposition:
    """Default experience source: recall through ``port``; publication only with a recorded, active consent."""
    _require_archive_provenance(port, archive)
    recaller = build_default_experience_memory(port=port, archive=archive, confidence=confidence)
    publication: AdasPublicationSettings | None = None
    if publication_consent is not None:
        if publication_consent.tenant_id != identity.tenant_id:
            raise ValueError("publication consent does not match the identity tenant")
        if consent_registry is None:
            raise ValueError("publication consent is resolved against a Memory consent registry")
        grant = consent_registry.authorize(
            publication_consent.consent_ref,
            ExperienceScope(publication_consent.tenant_id, publication_consent.workspace_id),
        )
        publication = AdasPublicationSettings(publisher=recaller, identity=identity, retention=retention, grant=grant)
    feedback = ExperienceFeedback(
        journal=journal,
        outcomes=ArchiveSearchOutcomeReader(archive),
        quality=CallerBoundExperienceQuality(port, caller_id=feedback_caller_id),
        clock=clock,
    )
    return LabExperienceComposition(
        recaller=recaller,
        strategy=ExperienceGuidedVariantStrategy(
            memory=recaller, identity=identity, max_age=max_age, clock=clock, usage=journal
        ),
        w2_strategy=LabW2ExperienceStrategy(
            memory=recaller, identity=identity, max_age=max_age, clock=clock, usage=journal
        ),
        publication=publication,
        journal=journal,
        follow_up=LabExperienceFollowUp(journal=journal, feedback=feedback, clock=clock),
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
    production_mode: bool = True,
    **options: Any,
) -> AgentDesignSearchController:
    """W1 search whose strategy and publication come only from ``experience``.

    ``production_mode`` is passed to the controller unchanged. This module states that searches built
    for production are composed here, so it does not assume LAB: with the default (True) an unset
    ``INTERGRAX_AGGREGATE_ACCOUNTING_DB`` or a volatile owner is refused; a LAB caller passes False.
    """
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
        experience=experience.follow_up,
        production_mode=production_mode,
        **options,
    )


def compose_lab_w2_search_controller(
    *,
    settings: W2SearchSettings,
    experience: LabExperienceComposition,
    archive: AgentDesignArchive,
    store: InMemoryW2Store,
    static_gate: AgentStaticGate,
    evaluator: AgentCandidateEvaluator,
    ledger: ExecutionBudgetLedgerPort,
    accounting: AdasReservingAccountingPort,
    task_input: str,
    admission_context: AdasAdmissionContext,
    cost_bound: AdasArmCostBound | None = None,
    experiment_bridge: AdasExperimentBridge | None = None,
    production_execution: AdasProductionExecution | None = None,
    control_plane: ControlPlaneMutationAuthorizationBoundary | None = None,
    events: AdasDataLifecycleEventSink | None = None,
) -> W2DesignSearchController:
    """W2 search whose proposals are guided by Memory-port recall.

    ``control_plane`` and ``events`` authorize and audit evidence export, as in
    ``compose_lab_adas_data_lifecycle``. With neither, the controller refuses every export.
    """
    export_authorizer: AdasDataOperationAuthorizer | None = None
    if control_plane is not None and events is not None:
        export_authorizer = AdasDataOperationAuthorizer(control_plane=control_plane, events=events)
    elif control_plane is not None or events is not None:
        raise ValueError("evidence export needs both the control-plane boundary and the event sink")
    return W2DesignSearchController(
        settings=settings,
        archive=archive,
        store=store,
        static_gate=static_gate,
        strategy=experience.w2_strategy,
        experiment_bridge=experiment_bridge,
        production_execution=production_execution,
        evaluator=evaluator,
        ledger=ledger,
        accounting=accounting,
        cost_bound=cost_bound,
        task_input=task_input,
        admission_context=admission_context,
        publication=experience.publication,
        experience=experience.follow_up,
        export_authorizer=export_authorizer,
    )
