# © Artur Czarnecki. All rights reserved.

"""Production campaign port: the LAB W2 controller over the Execution-owned root port.

This module composes the arm strategies, ``build_production_root_execution_port`` and
``W2DesignSearchController``. The agent under test and the W2 collaborators of a search come from a
:class:`W7LabHost` passed in explicitly (``lab_host``); without one the port refuses, so no campaign
starts on a test seam.

The root port is built with ``production_mode=False``: the campaign is a LAB run and the production
composition needs a context manager and a human store that no runner factory supplies here.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol

from intergrax.contracts.evaluation_contracts import EvalRevisionRef
from intergrax.contracts.execution_budget_ledger_port import ExecutionBudgetLedgerPort
from intergrax.eval.evaluators import Evaluator
from intergrax.runtime.adaptive.agent_design_search.candidate_evaluator import AgentCandidateEvaluator
from intergrax.runtime.adaptive.agent_design_search.canonical_execution_adapter import AdasProductionExecution
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    W2AgentDesignObjective,
    W2CompositeConfigurationDelta,
    W2ConfigurationDelta,
    W2MultiSurfaceConfigurationDelta,
)
from intergrax.runtime.adaptive.agent_design_search.lab_experience_composition import (
    LabExperienceComposition,
    compose_lab_w2_search_controller,
)
from intergrax.runtime.adaptive.agent_design_search.public_contract import AgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.search_controller import AdasAdmissionContext
from intergrax.runtime.adaptive.agent_design_search.search_envelope import AdasArmCostBound
from intergrax.runtime.adaptive.agent_design_search.static_gate import AgentStaticGate
from intergrax.runtime.adaptive.agent_design_search.strategies import (
    W2_MAX_CANDIDATES_CAP,
    BlindUniformW2Strategy,
    RuleBasedW2VariantStrategy,
)
from intergrax.runtime.adaptive.agent_design_search.trials import AdasReservingAccountingPort
from intergrax.runtime.adaptive.agent_design_search.w2_search import W2DesignSearchController
from intergrax.runtime.adaptive.agent_design_search.w2_settings import W2SearchSettings
from intergrax.runtime.adaptive.agent_design_search.w2_store import InMemoryW2Store, W2SearchResult
from intergrax.runtime.execution.root_execution_production_composition import (
    build_production_root_execution_port,
)
from intergrax.runtime.nexus.planning.nexus_planner_protocol import NexusTaskPlannerProtocol
from intergrax.runtime.registry.agent_registry import AgentRegistry
from pydantic import JsonValue
from scripts.qualification.ahe_w7.campaign import (
    CallEvidence,
    Configuration,
    InfrastructureLost,
    SearchOutcome,
    SearchRequest,
    TaskOutcome,
    TaskRequest,
    ended_normally,
)
from scripts.qualification.ahe_w7.evidence import EvidenceClass, SpendKind
from scripts.qualification.ahe_w7.protocol import Arm, ModelSettings

ROOT_COMPOSITION_REF = (
    "intergrax.runtime.execution.root_execution_production_composition.build_production_root_execution_port"
)
NO_HOST_REFUSAL = "no LAB host is composed: the agent under test and its W2 collaborators are missing"


@dataclass(frozen=True, slots=True)
class W2SearchWiring:
    """The W2 collaborators of one search, built by the LAB host on durable stores.

    ``settings.limits`` must honour ``SearchRequest.limits``. ``experience`` is required for the
    experience arm (acquisition and search) and forbidden for the others.
    """

    objective: W2AgentDesignObjective
    settings: W2SearchSettings
    archive: AgentDesignArchive
    store: InMemoryW2Store
    static_gate: AgentStaticGate
    evaluator: AgentCandidateEvaluator
    ledger: ExecutionBudgetLedgerPort
    accounting: AdasReservingAccountingPort
    task_input: str
    admission_context: AdasAdmissionContext
    cost_bound: AdasArmCostBound | None = None
    experience: LabExperienceComposition | None = None
    clock: Callable[[], datetime] = lambda: datetime.now(UTC)


@dataclass(frozen=True, slots=True)
class CallFaults:
    """Running totals of the model calls of a host that produced no usable answer."""

    # Transient provider errors left after the retries below the adapter: the run has no verdict.
    transient: int = 0
    # Calls refused because the settings about to be sent differ from the pinned ones.
    settings_mismatch: int = 0
    # Calls observed so far; marks where one run's calls start.
    calls: int = 0


# A search stop that a run without a verdict can produce, besides a normal end.
_FAULT_STOP_REASONS = frozenset({"baseline_execution_failed", "candidate_execution_failed", "accounting_incomplete"})
SANDBOX_FAULT = "sandbox:RootExecutionSandboxError"


class W7LabHost(Protocol):
    @property
    def agent_id(self) -> str: ...

    @property
    def user_id(self) -> str: ...

    @property
    def evidence_class(self) -> EvidenceClass:
        """MEASURED only for a host whose model adapter is the provider's own."""
        ...

    def registry(self) -> AgentRegistry: ...

    def planner(self) -> NexusTaskPlannerProtocol: ...

    def safety_evaluators(self) -> tuple[Evaluator, ...]: ...

    def model_settings(self) -> ModelSettings: ...

    def experience_consent(self) -> str | None: ...

    def wiring(self, request: SearchRequest) -> W2SearchWiring: ...

    def model_refusals(self) -> tuple[str, ...]:
        """Why the model behind the host is no longer the pinned one; read at every open."""
        ...

    def warm_up(self) -> Mapping[str, JsonValue] | None: ...

    def call_faults(self) -> CallFaults: ...

    def call_evidence(self, since: CallFaults) -> CallEvidence: ...

    def run_task(self, request: TaskRequest, execution: AdasProductionExecution) -> TaskOutcome: ...

    def revisions(
        self, arm: Arm, configuration: Configuration | None
    ) -> tuple[EvalRevisionRef, EvalRevisionRef, EvalRevisionRef]: ...


class ProductionCampaignPort:
    """Evidence of the class the host declares; refuses without a host, naming why none was built."""

    def __init__(self, host: W7LabHost | None = None, *, host_refusals: tuple[str, ...] = ()) -> None:
        self._host = host
        self._host_refusals = host_refusals
        self._execution: AdasProductionExecution | None = None

    @property
    def evidence_class(self) -> EvidenceClass:
        return EvidenceClass.MEASURED if self._host is None else self._host.evidence_class

    @property
    def root_composition_ref(self) -> str:
        return ROOT_COMPOSITION_REF

    @property
    def max_candidates_per_search(self) -> int:
        return W2_MAX_CANDIDATES_CAP

    def refusals(self) -> tuple[str, ...]:
        return self._host.model_refusals() if self._host is not None else (NO_HOST_REFUSAL, *self._host_refusals)

    def warm_up(self) -> Mapping[str, JsonValue] | None:
        return None if self._host is None else self._host.warm_up()

    def safety_evaluators(self) -> tuple[Evaluator, ...]:
        return () if self._host is None else self._host.safety_evaluators()

    def model_settings(self) -> ModelSettings | None:
        return None if self._host is None else self._host.model_settings()

    def experience_consent(self) -> str | None:
        return None if self._host is None else self._host.experience_consent()

    def _required_host(self) -> W7LabHost:
        if self._host is None:
            raise RuntimeError(NO_HOST_REFUSAL)
        return self._host

    def _production_execution(self) -> AdasProductionExecution:
        if self._execution is None:
            host = self._required_host()
            self._execution = AdasProductionExecution(
                port=build_production_root_execution_port(
                    host.registry(), production_mode=False, planner=host.planner()
                ),
                agent_id=host.agent_id,
                user_id=host.user_id,
            )
        return self._execution

    def _controller(self, request: SearchRequest, wiring: W2SearchWiring) -> W2DesignSearchController:
        if request.arm is Arm.ADAPTIVE_EXPERIENCE:
            if wiring.experience is None:
                raise ValueError("the experience arm needs a LAB experience composition")
            return compose_lab_w2_search_controller(
                settings=wiring.settings,
                experience=wiring.experience,
                archive=wiring.archive,
                store=wiring.store,
                static_gate=wiring.static_gate,
                evaluator=wiring.evaluator,
                ledger=wiring.ledger,
                accounting=wiring.accounting,
                task_input=wiring.task_input,
                admission_context=wiring.admission_context,
                cost_bound=wiring.cost_bound,
                production_execution=self._production_execution(),
            )
        if wiring.experience is not None:
            raise ValueError("only the experience arm reads experience")
        # Both strategies propose as many candidates as the control arm evaluates.
        strategy = (
            BlindUniformW2Strategy(seed=request.seed)
            if request.arm is Arm.CONTROL
            else RuleBasedW2VariantStrategy(max_proposals=request.candidates)
        )
        return W2DesignSearchController(
            settings=wiring.settings,
            archive=wiring.archive,
            store=wiring.store,
            static_gate=wiring.static_gate,
            strategy=strategy,
            production_execution=self._production_execution(),
            evaluator=wiring.evaluator,
            ledger=wiring.ledger,
            accounting=wiring.accounting,
            cost_bound=wiring.cost_bound,
            task_input=wiring.task_input,
            admission_context=wiring.admission_context,
            clock=wiring.clock,
        )

    def search(self, request: SearchRequest) -> SearchOutcome:
        wiring = self._required_host().wiring(request)
        objective = wiring.objective
        if f"sha256:{objective.dataset_content_digest}" != request.dataset.content_digest:
            raise ValueError("the objective is not bound to the dataset of this search")
        before = self._required_host().call_faults()
        result: W2SearchResult = asyncio.run(self._controller(request, wiring).run(objective))
        after = self._required_host().call_faults()
        calls = self._required_host().call_evidence(before)
        stop_reason = result.stop_reason
        if after.settings_mismatch > before.settings_mismatch:
            stop_reason = "model_settings_mismatch"
        else:
            faults = after.transient - before.transient
            sandbox = SANDBOX_FAULT in result.detail
            if (
                (faults or sandbox)
                and wiring.clock() < request.limits.deadline_at
                and (
                    (result.status == "failed" and stop_reason in _FAULT_STOP_REASONS)
                    or ended_normally(
                        result.status,
                        stop_reason,
                        result.allocation_stop_reason,
                        every_arm_ran=result.resource_accounting.root_executions_consumed
                        == request.limits.max_executions,
                    )
                )
            ):
                cause = f"{faults} provider call(s) failed" if faults else "the sandbox failed"
                raise InfrastructureLost(f"{cause}; search ended {result.status}/{stop_reason}", calls)
        usage = result.resource_accounting
        return SearchOutcome(
            # An acquisition produces experience; its winner is never run on the holdout.
            selected=None if request.kind is SpendKind.ACQUISITION else _selected(result, wiring),
            executions=usage.root_executions_consumed,
            tokens=usage.tokens_consumed,
            monetary=usage.monetary_consumed,
            seen_scenario_ids=tuple(scenario.scenario_id for scenario in request.dataset.scenarios),
            trace_ref=result.search_run_id,
            status=result.status,
            stop_reason=stop_reason,
            allocation_stop_reason=result.allocation_stop_reason,
            calls=calls,
        )

    def run_task(self, request: TaskRequest) -> TaskOutcome:
        return self._required_host().run_task(request, self._production_execution())

    def revisions(
        self, arm: Arm, configuration: Configuration | None
    ) -> tuple[EvalRevisionRef, EvalRevisionRef, EvalRevisionRef]:
        return self._required_host().revisions(arm, configuration)


def _selected(result: W2SearchResult, wiring: W2SearchWiring) -> Configuration | None:
    """Baseline values overridden by the winner's surface changes; None keeps the baseline."""
    if result.selected_candidate_id is None:
        return None
    record = wiring.archive.get_latest_candidate_snapshot(
        result.selected_candidate_id, tenant_id=result.tenant_id, workspace_id=result.workspace_id
    )
    if record is None:
        raise ValueError("the selected candidate is not in the archive")
    delta = record.configuration_delta
    if isinstance(delta, W2ConfigurationDelta):
        components: tuple[W2ConfigurationDelta, ...] = (delta,)
    elif isinstance(delta, W2CompositeConfigurationDelta | W2MultiSurfaceConfigurationDelta):
        components = delta.components
    else:
        raise ValueError("the selected candidate is not a W2 configuration change")
    _, baseline = wiring.static_gate.resolve_w2_baseline(
        objective=wiring.objective,
        authoritative_tenant_id=result.tenant_id,
        authoritative_workspace_id=result.workspace_id,
    )
    if baseline is None:
        raise ValueError("the baseline of the objective does not resolve")
    values: dict[str, object] = {"merge_strategy": baseline[0], "max_parallel_nodes": baseline[1]}
    values.update({item.admitted_field: item.replacement_value for item in components})
    return Configuration.model_validate(values)
