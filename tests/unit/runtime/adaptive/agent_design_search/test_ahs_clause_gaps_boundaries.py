# © Artur Czarnecki. All rights reserved.

"""AHS-W2-09 clause gaps: W2-06 (no W3/W5 bypass), W5-03 (a stop keeps evidence), W6-05 (no new authority)."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import AdasExperimentScope
from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import (
    PromotionOperationState,
    PromotionStage,
)
from intergrax.runtime.adaptive.agent_design_search.search_budget_store import SQLiteAdasSearchBudgetStore
from intergrax.runtime.adaptive.agent_design_search.search_controller import AdasSelectionSettings
from intergrax.runtime.adaptive.agent_design_search.selection_robustness import RobustnessPolicy
from intergrax.runtime.adaptive.agent_design_search.sqlite_trial_journal import SQLiteAdasTrialJournal
from intergrax.runtime.adaptive.agent_design_search.w2_search import W2DesignSearchController
from intergrax.runtime.adaptive.agent_design_search.w2_settings import W2SearchCompositionError
from intergrax.runtime.adaptive.agent_design_search.w2_store import SQLiteW2Store
from intergrax.runtime.adaptive.verification_models import VerificationContext

from .lab_eval import lab_evaluator
from .root_port_seam import accept_seam_ports
from .test_ahs_w2_06_controller_wiring import (
    _HELD_OUT,
    _HELD_OUT_INPUT,
    _production_parts,
    _robust_selection,
)
from .test_ahs_w6_05_promotion_composition import _approvals_path, _compose, _stores
from .test_w2_search import _lab, _Port, _run
from .test_w6_promotion import _PRINCIPAL, _SCOPE, _world
from .w2_settings_fixture import lab_w2_settings

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("gate", ["require_validation", "require_variance", "require_leakage_check"])
def test_production_refuses_a_selection_with_one_robustness_gate_switched_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gate: str
) -> None:
    accept_seam_ports(monkeypatch)
    parts = _production_parts(tmp_path)

    with pytest.raises(W2SearchCompositionError, match="full robustness policy"):
        parts["settings"] = lab_w2_settings(
            tmp_path,
            production_mode=True,
            selection=AdasSelectionSettings(
                policy=_robust_selection().policy,
                blinding_salt=b"0123456789abcdef",
                robustness=RobustnessPolicy(validation_dataset=_HELD_OUT, **{gate: False}),
            ),
            validation_evaluator=lab_evaluator(dataset=_HELD_OUT),
            validation_task_input=_HELD_OUT_INPUT,
            repeat_runs=1,
        )
        W2DesignSearchController(**parts)


@pytest.mark.parametrize(
    ("setting", "store"),
    [("budget_store", SQLiteAdasSearchBudgetStore), ("journal", SQLiteAdasTrialJournal)],
)
def test_production_refuses_a_volatile_budget_store_or_trial_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setting: str, store: Any
) -> None:
    accept_seam_ports(monkeypatch)
    parts = _production_parts(tmp_path)
    parts["settings"] = lab_w2_settings(
        tmp_path,
        production_mode=True,
        selection=_robust_selection(),
        validation_evaluator=lab_evaluator(dataset=_HELD_OUT),
        validation_task_input=_HELD_OUT_INPUT,
        repeat_runs=1,
        **{setting: store(Path(":memory:"))},
    )

    with pytest.raises(W2SearchCompositionError, match="durable"):
        W2DesignSearchController(**parts)


def test_a_budget_stop_keeps_the_evidence_of_the_completed_trials(tmp_path: Path) -> None:
    port = _Port()
    lab = _lab(tmp_path, port, limits={"max_root_executions": 3}, store=SQLiteW2Store(tmp_path / "w2.db"))

    result = _run(lab)

    # The baseline and both probes ran; the composite did not fit any more.
    assert len(port.requests) == 3
    assert len(result.execution_ids) == 3
    completed = [item for item in result.candidates if not item.composite]
    assert len(completed) == 2 and all(item.evaluation is not None for item in completed)
    restarted = SQLiteW2Store(tmp_path / "w2.db")
    assert restarted.get_search_result(result.search_run_id, tenant_id="tenant-a", workspace_id="ws-a") == result
    journal = lab_w2_settings(tmp_path).journal
    history = journal.history(AdasExperimentScope.from_envelope(lab.objective.envelope))
    assert {item.candidate_id for item in history} == {item.candidate_id for item in completed}
    report = lab.controller.budget_report(result.search_run_id)
    assert report is not None and report.totals is not None
    assert (report.totals.executions, report.totals.consumed_tokens) == (3, 30.0)


def _dump(path: Path) -> list[str]:
    connection = sqlite3.connect(path)
    try:
        return list(connection.iterdump())
    finally:
        connection.close()


async def test_a_restart_does_not_apply_an_activation_that_never_took_effect(tmp_path: Path) -> None:
    world = await _world(tmp_path)
    world.promote(PromotionStage.SHADOW)
    world.promote(PromotionStage.CANARY)

    def _die(*_: object, **__: object) -> None:
        raise OSError("process died before the activation effect")

    with pytest.MonkeyPatch.context() as crash:
        crash.setattr(world.bridge.mutation_store, "commit_workspace_apply", _die)
        with pytest.raises(OSError):
            world.promote(PromotionStage.PRODUCTION)
    restarted = _compose(world, _stores(tmp_path, _approvals_path(world)))
    (pending,) = restarted.bridge.journal.unverified_activations(**_SCOPE)
    assert pending.state is PromotionOperationState.PENDING
    authority = _dump(_approvals_path(world))

    resumed = restarted.resume_verifications(_PRINCIPAL, context=VerificationContext(), **_SCOPE)

    assert resumed == ()
    assert world.active() == "baseline-v1"
    (still,) = restarted.bridge.journal.unverified_activations(**_SCOPE)
    assert still.state is PromotionOperationState.PENDING
    assert _dump(_approvals_path(world)) == authority
