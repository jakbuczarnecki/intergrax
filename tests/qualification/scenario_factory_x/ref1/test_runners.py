# © Artur Czarnecki. All rights reserved.

"""Refusals and report parts. Nothing is started."""

from __future__ import annotations

from pathlib import Path

from ..common.driver import HumanStep, ScriptedHumanActions
from ..common.run_bundle import TreeState
from . import run_assisted, run_bounded, run_full
from .reporting import cost_and_latency, roi_estimate
from .run_bounded import (
    BoundedObservations,
    StopObservation,
    judge_regression,
    judge_revocation,
    judge_stops,
    stop_observations,
)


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


def test_cost_and_latency_are_the_products_numbers_or_not_measured() -> None:
    report = {"measurements": {"latency_p50_ms": 7, "latency_p95_ms": 9, "throughput_per_minute": 30}}
    few = cost_and_latency({**report, "test_results": [{"status": "PASS"}] * 19}, invoices=4)
    assert few["latency_p95_ms"] is None and "insufficient_samples" in few["not_measured"]["latency_p95_ms"]
    enough = cost_and_latency({**report, "test_results": [{"status": "PASS"}] * 20}, invoices=4)
    assert (enough["latency_p50_ms"], enough["latency_p95_ms"], enough["throughput_per_minute"]) == (7, 9, 30)
    assert enough["tokens_total"] is None and enough["cost_per_run_minor_units"] is None
    assert set(enough["not_measured"]) == {"tokens_total", "cost_per_run_minor_units"}
    assert cost_and_latency(None, invoices=4)["not_measured"]["latency_p50_ms"].startswith("no run report")


def test_no_estimate_without_data() -> None:
    estimate = roi_estimate(
        invoices_per_month=None,
        manual_minutes_per_invoice=None,
        hourly_cost_minor_units=None,
        cost_per_invoice_minor_units=None,
        assumptions_owner=None,
    )
    assert estimate["status"] == "NOT ESTIMATED"


def test_stop_and_revocation_are_judged_only_from_what_was_read() -> None:
    view = {"stop_code": "STOP-REVOKE", "state": "PAUSED", "canonical_digest": "sha256:" + "0" * 64}
    assert [item.rule for item in stop_observations((None, {"stop_code": None}, view, view))] == ["STOP-REVOKE"]
    assert judge_revocation(BoundedObservations()).result == "INSUFFICIENT_EVIDENCE"
    accepted = BoundedObservations(
        revocation=view, grant_after_revocation={"state": "REVOKED"}, refused_after_revocation=False
    )
    assert judge_revocation(accepted).result == "FAIL"


def test_scripted_double_performs_no_human_act() -> None:
    double = ScriptedHumanActions({}, answers={"q.actors": "Analyst"})
    assert double.answer("q.actors", "") == "Analyst"
    assert double.performed(HumanStep.SUBMIT_ENGINEERING, {}) is False
