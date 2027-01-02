# © Artur Czarnecki. All rights reserved.

"""AHS-W2-06: no mandatory part of the W2 search can be left out or bypassed (run with LAB doubles)."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from intergrax.contracts.evaluation_contracts import EvalDataset, EvalScenario
from intergrax.runtime.adaptive.agent_design_search.archive import InMemoryAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.canonical_execution_adapter import AdasProductionExecution
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import (
    AdasExperimentBridge,
    AdasRootExecutionOutcome,
    AdasRootExecutionRequest,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import AdasExperimentScope
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import (
    CriterionPreference,
    SelectionCriterion,
    SelectionPolicy,
)
from intergrax.runtime.adaptive.agent_design_search.owner_accounting_adapter import OwnerAggregateAccountingAdapter
from intergrax.runtime.adaptive.agent_design_search.promotion_evidence import (
    PromotionEvidenceError,
    load_promotable_bundle,
)
from intergrax.runtime.adaptive.agent_design_search.search_controller import AdasSelectionSettings
from intergrax.runtime.adaptive.agent_design_search.secret_rule import SECRET_RULE_ID
from intergrax.runtime.adaptive.agent_design_search.selection_report import (
    InMemorySelectionReportStore,
    SQLiteSelectionReportStore,
)
from intergrax.runtime.adaptive.agent_design_search.selection_robustness import RobustnessPolicy
from intergrax.runtime.adaptive.agent_design_search.sqlite_aggregate_accounting import (
    SQLiteAdasAggregateAccounting,
)
from intergrax.runtime.adaptive.agent_design_search.sqlite_archive import SQLiteAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.stage_lifecycle import AdasStage
from intergrax.runtime.adaptive.agent_design_search.stage_records import (
    AdasStageStatus,
    InMemoryAdasStageRecordStore,
)
from intergrax.runtime.adaptive.agent_design_search.static_gate import AgentStaticGate
from intergrax.runtime.adaptive.agent_design_search.strategies import RuleBasedW2VariantStrategy
from intergrax.runtime.adaptive.agent_design_search.w2_search import W2DesignSearchController
from intergrax.runtime.adaptive.agent_design_search.w2_settings import W2SearchCompositionError
from intergrax.runtime.adaptive.agent_design_search.w2_store import InMemoryW2Store, SQLiteW2Store
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore
from intergrax.runtime.execution.budget.owner_accounting_factory import build_owner_accounting

from .cost_bound import fixture_cost_bound
from .lab_eval import LAB_MARKERS, LAB_TASK_INPUT, lab_admission, lab_evaluator
from .root_port_seam import accept_seam_ports, seam_root_execution_port
from .test_ahs_w6_06_static_gate_secrets import _access_key
from .test_search_controller import AdasLabBudgetLedger
from .test_w2_search import _lab, _Port, _run
from .w2_settings_fixture import lab_w2_settings

pytestmark = pytest.mark.unit

_SCOPE = {"tenant_id": "tenant-a", "workspace_id": "ws-a"}
_HELD_OUT_INPUT = "held out question about merging branch results"


def _held_out(task_input: str) -> EvalDataset:
    return EvalDataset(
        dataset_id="ds-held-out",
        version="1",
        scenarios=tuple(
            EvalScenario(
                scenario_id=f"held-out-merge-scenario-{index}",
                input_payload={"task_input": task_input},
                expected={"marker": marker},
            )
            for index, marker in enumerate(LAB_MARKERS)
        ),
    )


_HELD_OUT = _held_out(_HELD_OUT_INPUT)


def _robust_selection() -> AdasSelectionSettings:
    return AdasSelectionSettings(
        policy=SelectionPolicy(priority=(CriterionPreference(criterion=SelectionCriterion.QUALITY),)),
        blinding_salt=b"0123456789abcdef",
        robustness=RobustnessPolicy(validation_dataset=_HELD_OUT),
    )


class _NeverFactory:
    supported_configuration_fields = frozenset({"merge_strategy", "max_parallel_nodes"})

    def __call__(self, _budget: object, _configuration: dict) -> Any:  # type: ignore[type-arg]
        raise AssertionError("a refused composition must not dispatch")


def _production_parts(tmp_path: Path) -> dict[str, Any]:
    """Every part durable and Execution-owned."""
    return {
        "settings": lab_w2_settings(
            tmp_path,
            production_mode=True,
            selection=_robust_selection(),
            validation_evaluator=lab_evaluator(dataset=_HELD_OUT),
            validation_task_input=_HELD_OUT_INPUT,
            repeat_runs=1,
        ),
        "archive": SQLiteAgentDesignArchive(tmp_path / "archive.db"),
        "store": SQLiteW2Store(tmp_path / "w2.db"),
        "static_gate": AgentStaticGate(InMemoryProfileVersionStore()),
        "strategy": RuleBasedW2VariantStrategy(),
        "evaluator": lab_evaluator(),
        "ledger": AdasLabBudgetLedger(),
        "accounting": OwnerAggregateAccountingAdapter(build_owner_accounting(db_path=tmp_path / "owner.db")),
        "cost_bound": fixture_cost_bound(),
        "task_input": LAB_TASK_INPUT,
        "admission_context": lab_admission(),
        "production_execution": AdasProductionExecution(
            seam_root_execution_port(_NeverFactory()),  # type: ignore[arg-type]
            agent_id="agent-1",
            user_id="user-1",
        ),
    }


def test_complete_production_composition_is_accepted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    accept_seam_ports(monkeypatch)
    W2DesignSearchController(**_production_parts(tmp_path))


@pytest.mark.parametrize(
    ("part", "replacement"),
    [
        ("archive", lambda tmp_path: InMemoryAgentDesignArchive()),
        ("store", lambda tmp_path: InMemoryW2Store()),
        ("accounting", lambda tmp_path: SQLiteAdasAggregateAccounting(tmp_path / "adas.db")),
        ("accounting", lambda tmp_path: OwnerAggregateAccountingAdapter(build_owner_accounting())),
        ("production_execution", lambda tmp_path: None),
        ("experiment_bridge", lambda tmp_path: AdasExperimentBridge(_Port())),
    ],
)
def test_production_refuses_a_volatile_or_test_owned_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, part: str, replacement: Any
) -> None:
    accept_seam_ports(monkeypatch)
    parts = _production_parts(tmp_path)
    parts[part] = replacement(tmp_path)
    with pytest.raises(W2SearchCompositionError):
        W2DesignSearchController(**parts)


@pytest.mark.parametrize(
    "override",
    [
        {"stage_records": InMemoryAdasStageRecordStore()},
        {"report_store": InMemorySelectionReportStore()},
        {"selection": None},
        {"validation_evaluator": None},
        {"validation_task_input": None},
        {"validation_task_input": " "},
        {"repeat_runs": 0},
    ],
)
def test_production_refuses_a_missing_or_volatile_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, override: dict[str, Any]
) -> None:
    accept_seam_ports(monkeypatch)
    with pytest.raises(ValueError):
        parts = _production_parts(tmp_path)
        parts["settings"] = lab_w2_settings(
            tmp_path,
            **{
                "production_mode": True,
                "selection": _robust_selection(),
                "validation_evaluator": lab_evaluator(dataset=_HELD_OUT),
                "validation_task_input": _HELD_OUT_INPUT,
                "repeat_runs": 1,
                **override,
            },
        )
        W2DesignSearchController(**parts)


def test_retrieval_on_needs_a_strategy_that_recalls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    accept_seam_ports(monkeypatch)
    parts = _production_parts(tmp_path)
    parts.pop("production_execution")
    parts["settings"] = lab_w2_settings(tmp_path, retrieval=True)
    with pytest.raises(W2SearchCompositionError):
        W2DesignSearchController(**parts, experiment_bridge=AdasExperimentBridge(_Port()))


def test_retrieval_off_is_recorded_as_disabled(tmp_path: Path) -> None:
    lab = _lab(tmp_path, _Port())

    result = _run(lab)

    records = lab.controller._settings.stage_records.records(search_run_id=result.search_run_id, **_SCOPE)
    retrieval = [item for item in records if item.stage == AdasStage.EXPERIENCE_RETRIEVAL.value]
    assert [item.status for item in retrieval] == [AdasStageStatus.STARTED, AdasStageStatus.DISABLED]


class _SecretStrategy(RuleBasedW2VariantStrategy):
    def propose(self, **request: Any):  # noqa: ANN201
        first, *rest = super().propose(**request)
        return (first.model_copy(update={"design_rationale": "use " + _access_key()}), *rest)


def test_secret_draft_is_rejected_and_never_archived(tmp_path: Path) -> None:
    lab = _lab(tmp_path, _Port())
    lab.controller._strategy = _SecretStrategy()

    result = _run(lab)

    rejected = [item for item in result.candidates if SECRET_RULE_ID in item.gate_rule_ids]
    assert len(rejected) == 1
    assert lab.archive.get_candidate_history(rejected[0].candidate_id, **_SCOPE) == []
    records = lab.controller._settings.stage_records.records(search_run_id=result.search_run_id, **_SCOPE)
    events = lab.controller._settings.event_bus.history
    persisted = [
        result.model_dump_json(),
        *(item.model_dump_json() for item in records),
        *(json.dumps(item.payload, default=str) for item in events),
    ]
    assert not any(_access_key() in text for text in persisted)


def test_budget_and_selection_reports_are_readable_after_a_restart(tmp_path: Path) -> None:
    lab = _lab(tmp_path, _Port())

    result = _run(lab)

    # Fresh store objects over the same files: nothing is read from the finished controller.
    restarted = lab_w2_settings(tmp_path)
    budget = restarted.budget_store.read(
        AdasExperimentScope.from_envelope(lab.objective.envelope),
        result.search_run_id,
        accounting=SQLiteAdasAggregateAccounting(tmp_path / "accounting.db"),
        now=datetime.now(UTC),
    )
    assert budget is not None
    reports = SQLiteSelectionReportStore(tmp_path / "reports.db")
    assert reports.get_run("tenant-a", "ws-a", result.search_run_id) is not None
    assert reports.get_run("tenant-b", "ws-a", result.search_run_id) is None


def test_selected_candidate_has_a_promotable_bundle_and_no_other_does(tmp_path: Path) -> None:
    lab = _lab(tmp_path, _Port())

    result = _run(lab)

    assert result.selected_candidate_id is not None
    bundle = load_promotable_bundle(lab.archive, candidate_id=result.selected_candidate_id, **_SCOPE)
    assert bundle.candidate_id == result.selected_candidate_id
    others = [item.candidate_id for item in result.candidates if item.candidate_id != result.selected_candidate_id]
    assert others
    for candidate_id in others:
        with pytest.raises(PromotionEvidenceError):
            load_promotable_bundle(lab.archive, candidate_id=candidate_id, **_SCOPE)


def test_incomplete_evidence_gives_no_promotable_bundle(tmp_path: Path) -> None:
    lab = _lab(tmp_path, _Port(tokens=None))

    result = _run(lab)

    assert result.selected_candidate_id is None
    for item in result.candidates:
        with pytest.raises(PromotionEvidenceError):
            load_promotable_bundle(lab.archive, candidate_id=item.candidate_id, **_SCOPE)


def test_production_refuses_a_validation_input_equal_to_tuning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    accept_seam_ports(monkeypatch)
    parts = _production_parts(tmp_path)  # its factory fails the test on any dispatch
    same = _held_out(LAB_TASK_INPUT)
    parts["settings"] = lab_w2_settings(
        tmp_path,
        production_mode=True,
        selection=AdasSelectionSettings(
            policy=_robust_selection().policy,
            blinding_salt=b"0123456789abcdef",
            robustness=RobustnessPolicy(validation_dataset=same),
        ),
        validation_evaluator=lab_evaluator(dataset=same),
        validation_task_input=LAB_TASK_INPUT,
        repeat_runs=1,
    )
    with pytest.raises(W2SearchCompositionError, match="validation_input_not_held_out"):
        W2DesignSearchController(**parts)


class _TuningOnlyPort(_Port):
    """The changes help on the tuning input only: an overfitted candidate."""

    async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        outcome = await super().execute_root(request)
        if request.task_input == LAB_TASK_INPUT:
            return outcome
        return replace(outcome, final_response=LAB_MARKERS[0])


def _validated_lab(tmp_path: Path, port: _Port) -> Any:
    lab = _lab(tmp_path, port, limits={"max_root_executions": 12})
    lab.controller._settings = lab_w2_settings(
        tmp_path,
        selection=_robust_selection(),
        validation_evaluator=lab_evaluator(dataset=_HELD_OUT, safety=True),
        validation_task_input=_HELD_OUT_INPUT,
        repeat_runs=1,
    )
    # The W3 ranking requires measured safety on every arm.
    lab.controller._evaluator = lab_evaluator(safety=True)
    return lab


@pytest.mark.parametrize(("port_type", "selected"), [(_Port, True), (_TuningOnlyPort, False)])
def test_an_improvement_on_the_tuning_input_alone_is_not_selected(
    tmp_path: Path, port_type: type[_Port], selected: bool
) -> None:
    port = port_type()
    lab = _validated_lab(tmp_path, port)

    result = _run(lab)

    assert (result.selected_candidate_id is not None) is selected
    for request in port.requests:
        expected = _HELD_OUT_INPUT if request.label.endswith(".validation") else LAB_TASK_INPUT
        assert request.task_input == expected
    assert any(request.label.endswith(".validation") for request in port.requests)


class _LeakingStrategy(RuleBasedW2VariantStrategy):
    def propose(self, **request: Any):  # noqa: ANN201
        return tuple(
            draft.model_copy(update={"design_rationale": "tune for: " + _HELD_OUT_INPUT})
            for draft in super().propose(**request)
        )


def test_a_proposal_carrying_the_validation_input_is_leakage(tmp_path: Path) -> None:
    lab = _validated_lab(tmp_path, _Port())
    lab.controller._strategy = _LeakingStrategy()

    result = _run(lab)

    assert result.selected_candidate_id is None
    report = SQLiteSelectionReportStore(tmp_path / "reports.db").get_run("tenant-a", "ws-a", result.search_run_id)
    assert report is not None
    assert "references_held_out_data" in report.model_dump_json()
