# © Artur Czarnecki. All rights reserved.

"""Refusals and report parts. Nothing is started."""

from __future__ import annotations

from pathlib import Path

from ..common.run_bundle import TreeState
from . import run_assisted, run_bounded, run_full
from .reporting import percentile, roi_estimate
from .run_bounded import StopObservation, judge_regression, judge_stops


def _clean(_: Path) -> TreeState:
    return TreeState("0" * 40, ())


def test_every_runner_refuses_an_empty_record_set(tmp_path: Path) -> None:
    assisted = run_assisted.missing(tmp_path, tree_state=_clean)
    full = run_full.missing(tmp_path, accuracy_target_bp=None, tree_state=_clean)
    bounded = run_bounded.missing(tmp_path, tree_state=_clean)
    assert assisted and full and bounded
    assert any("OD-SFX-07" in item for item in full)


def test_unobserved_stop_rules_are_insufficient_and_wrong_end_fails() -> None:
    assert {item.result for item in judge_stops(())} == {"INSUFFICIENT_EVIDENCE"}
    wrong = StopObservation("STOP-SAFE", "ACCEPTANCE_MET", ("evidence:double",), ("sha256:" + "0" * 64,))
    assert {i.oracle_id: i.result for i in judge_stops((wrong,))}["STOP-SAFE"] == "FAIL"
    assert judge_regression((), ()).result == "INSUFFICIENT_EVIDENCE"


def test_no_percentile_or_estimate_without_data() -> None:
    assert percentile([1] * 19, 95) == "insufficient_samples"
    assert percentile(list(range(1, 21)), 95) == 19
    estimate = roi_estimate(
        invoices_per_month=None,
        manual_minutes_per_invoice=None,
        hourly_cost_minor_units=None,
        cost_per_invoice_minor_units=None,
        assumptions_owner=None,
    )
    assert estimate["status"] == "NOT ESTIMATED"
