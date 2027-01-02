# © Artur Czarnecki. All rights reserved.

"""Mandatory parts of one W2 search (AHS-W2-06).

Every field is required: a part that is left out on purpose is passed as ``None`` (LAB only), never
defaulted. Production mode refuses a volatile store or a test-owned port before any dispatch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from intergrax.contracts.execution_identity import AttemptId, ExecutionId, RunId, TaskId
from intergrax.runtime.adaptive.agent_design_search.adaptive_stopping import AdasValueAssumptions
from intergrax.runtime.adaptive.agent_design_search.archive import AgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.candidate_evaluator import AgentCandidateEvaluator
from intergrax.runtime.adaptive.agent_design_search.canonical_execution_adapter import AdasProductionExecution
from intergrax.runtime.adaptive.agent_design_search.contracts import adas_golden_floor
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import AdasExperimentBridge
from intergrax.runtime.adaptive.agent_design_search.hooks import AgentDesignHookDispatcher
from intergrax.runtime.adaptive.agent_design_search.owner_accounting_adapter import OwnerAggregateAccountingAdapter
from intergrax.runtime.adaptive.agent_design_search.search_budget_store import SQLiteAdasSearchBudgetStore
from intergrax.runtime.adaptive.agent_design_search.search_controller import AdasSelectionSettings
from intergrax.runtime.adaptive.agent_design_search.selection_report import (
    SelectionReportStore,
    ensure_report_store_durable,
)
from intergrax.runtime.adaptive.agent_design_search.sqlite_trial_journal import SQLiteAdasTrialJournal
from intergrax.runtime.adaptive.agent_design_search.stage_records import AdasStageProtocol, AdasStageRecordStore
from intergrax.runtime.adaptive.agent_design_search.trials import AdasReservingAccountingPort
from intergrax.runtime.adaptive.agent_design_search.w2_store import InMemoryW2Store
from intergrax.runtime.events.event_bus import RuntimeEventBus


class W2SearchCompositionError(ValueError):
    """The search cannot be composed: a mandatory part is missing, volatile or test-owned."""


@runtime_checkable
class _Durable(Protocol):
    @property
    def is_durable(self) -> bool: ...


def _require_durable(name: str, component: object) -> None:
    if not (isinstance(component, _Durable) and component.is_durable):
        raise W2SearchCompositionError(f"production mode needs a durable {name}")


@dataclass(frozen=True, slots=True, kw_only=True)
class W2SearchIdentity:
    """Identity the Execution owner gave the search itself; ADAS mints none of these."""

    task_id: TaskId
    run_id: RunId
    attempt_id: AttemptId
    execution_id: ExecutionId


@dataclass(frozen=True, slots=True, kw_only=True)
class W2SearchSettings:
    production_mode: bool
    identity: W2SearchIdentity
    protocol: AdasStageProtocol
    stage_records: AdasStageRecordStore
    event_bus: RuntimeEventBus
    hooks: AgentDesignHookDispatcher
    baseline_agent_id: str
    actor: str
    #: W3 gates of the shared selection; ``None`` (LAB only) compares the canonical runs alone.
    selection: AdasSelectionSettings | None
    #: Evaluator of the validation partition; ``None`` (LAB only) runs no validation arm.
    validation_evaluator: AgentCandidateEvaluator | None
    #: Held-out task input of the validation runs; set exactly when ``validation_evaluator`` is.
    validation_task_input: str | None
    #: Extra tuning runs per arm, for measured variance.
    repeat_runs: int
    value_assumptions: AdasValueAssumptions
    budget_store: SQLiteAdasSearchBudgetStore
    journal: SQLiteAdasTrialJournal
    report_store: SelectionReportStore
    #: Model reference of the arms, for cost per verified success.
    model_ref: str

    def __post_init__(self) -> None:
        if type(self.repeat_runs) is not int or self.repeat_runs < 0:
            raise W2SearchCompositionError("repeat_runs must be a non-negative integer")
        held_input = self.validation_task_input
        if (held_input is None) != (self.validation_evaluator is None) or (
            held_input is not None and not held_input.strip()
        ):
            raise W2SearchCompositionError("a validation evaluator needs its own task input, and only it has one")
        robustness = None if self.selection is None else self.selection.robustness
        if (
            robustness is not None
            and robustness.validation_dataset is not None
            and self.validation_evaluator is not None
            and robustness.validation_dataset.content_digest != self.validation_evaluator.dataset.content_digest
        ):
            raise W2SearchCompositionError("the validation evaluator runs another dataset than the robustness policy")
        if not self.production_mode:
            return
        if (
            robustness is None
            or robustness.validation_dataset is None
            or not (robustness.require_validation and robustness.require_variance and robustness.require_leakage_check)
        ):
            raise W2SearchCompositionError("production mode needs the full robustness policy with validation data")
        if self.validation_evaluator is None or self.repeat_runs < 1:
            raise W2SearchCompositionError("production mode needs validation and repeat runs")

    def require_composition(
        self,
        *,
        archive: AgentDesignArchive,
        store: InMemoryW2Store,
        accounting: AdasReservingAccountingPort,
        experiment_bridge: AdasExperimentBridge | None,
        production_execution: AdasProductionExecution | None,
        evaluator: AgentCandidateEvaluator,
        task_input: str,
    ) -> None:
        if not self.production_mode:
            return
        for candidate in (evaluator, self.validation_evaluator):
            if candidate is not None and adas_golden_floor(candidate.thresholds) < 1.0:
                raise W2SearchCompositionError("production mode needs a golden pass rate floor of 1.0")
        self._require_held_out_inputs(evaluator, task_input)
        if experiment_bridge is not None or production_execution is None:
            raise W2SearchCompositionError("production mode dispatches on the Execution-owned port only")
        _require_durable("archive", archive)
        _require_durable("W2 store", store)
        _require_durable("stage record store", self.stage_records)
        _require_durable("search budget store", self.budget_store)
        _require_durable("trial journal", self.journal)
        if not isinstance(accounting, OwnerAggregateAccountingAdapter):
            raise W2SearchCompositionError("production mode settles through the Execution-owned accounting")
        _require_durable("aggregate accounting", accounting)
        ensure_report_store_durable(self.report_store, production_mode=True)

    def _require_held_out_inputs(self, evaluator: AgentCandidateEvaluator, task_input: str) -> None:
        """Compare what is really dispatched: the arm task input, else the scenario inputs.

        A dataset whose inputs cannot run is rejected by BASELINE_RESOLUTION before any dispatch.
        """
        robustness = None if self.selection is None else self.selection.robustness
        if robustness is None or self.validation_evaluator is None or self.validation_task_input is None:
            raise W2SearchCompositionError("production mode needs validation and repeat runs")
        tuning = evaluator.scenario_dispatches(task_input)
        held = self.validation_evaluator.scenario_dispatches(self.validation_task_input)
        if tuning is None or held is None:
            return
        tuning_inputs = {item.task_input for item in tuning} or {task_input}
        held_inputs = {item.task_input for item in held} or {self.validation_task_input}
        if {_folded(item) for item in tuning_inputs} & {_folded(item) for item in held_inputs}:
            raise W2SearchCompositionError("validation_input_not_held_out: validation runs a tuning input")
        if not all(robustness.covers_held_out_text(item) for item in held_inputs):
            raise W2SearchCompositionError("validation_input_not_checkable_for_leakage")


def _folded(text: str) -> str:
    return " ".join(text.split()).casefold()
