# © Artur Czarnecki. All rights reserved.

"""LAB ``W2SearchSettings`` for W2 search tests; every mandatory part is stated."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
)
from intergrax.runtime.adaptive.agent_design_search.adaptive_stopping import AdasValueAssumptions
from intergrax.runtime.adaptive.agent_design_search.hooks import AgentDesignHookDispatcher
from intergrax.runtime.adaptive.agent_design_search.search_budget_store import SQLiteAdasSearchBudgetStore
from intergrax.runtime.adaptive.agent_design_search.selection_report import SQLiteSelectionReportStore
from intergrax.runtime.adaptive.agent_design_search.sqlite_trial_journal import SQLiteAdasTrialJournal
from intergrax.runtime.adaptive.agent_design_search.stage_records import (
    AdasStageProtocol,
    SQLiteAdasStageRecordStore,
)
from intergrax.runtime.adaptive.agent_design_search.w2_settings import W2SearchIdentity, W2SearchSettings
from intergrax.runtime.events.event_bus import RuntimeEventBus


def lab_w2_settings(tmp_path: Path, *, retrieval: bool = False, **overrides: Any) -> W2SearchSettings:
    """Retrieval off (recorded), no validation and no repeats unless a test asks for them."""
    values: dict[str, Any] = {
        "production_mode": False,
        "identity": W2SearchIdentity(
            task_id=mint_task_id(),
            run_id=mint_run_id(),
            attempt_id=mint_attempt_id(),
            execution_id=mint_execution_id(),
        ),
        "protocol": AdasStageProtocol(protocol_ref="protocol:test", experience_retrieval_enabled=retrieval),
        "stage_records": SQLiteAdasStageRecordStore(tmp_path / "stages.db"),
        "event_bus": RuntimeEventBus(record_history=True),
        "hooks": AgentDesignHookDispatcher(),
        "baseline_agent_id": "agent-1",
        "actor": "actor-1",
        "selection": None,
        "validation_evaluator": None,
        "validation_task_input": None,
        "repeat_runs": 0,
        "value_assumptions": AdasValueAssumptions(
            prior_success_probability=0.5,
            prior_gain=0.2,
            prior_weight=1.0,
            min_expected_improvement=0.01,
            max_consecutive_invalid=3,
        ),
        "budget_store": SQLiteAdasSearchBudgetStore(tmp_path / "search_budget.db"),
        "journal": SQLiteAdasTrialJournal(tmp_path / "trials.db"),
        "report_store": SQLiteSelectionReportStore(tmp_path / "reports.db"),
        "model_ref": "model:lab",
    }
    values.update(overrides)
    return W2SearchSettings(**values)
