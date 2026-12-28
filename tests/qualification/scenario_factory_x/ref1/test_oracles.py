# © Artur Czarnecki. All rights reserved.

"""Oracle verdicts on hand-made outcomes. The outcomes are test doubles, not product output."""

from __future__ import annotations

from typing import Any

from ..common.dataset import ReferenceCase, ReferenceDataset, bytes_digest
from .dataset import build_dataset
from .oracles import Matching, budget_check, evaluate, extraction_accuracy
from .outputs import CaseRun, outcome, runs_from_sandbox


def _double(case: ReferenceCase, matching: Matching, **changes: Any) -> CaseRun:
    expected = case.expected
    output = {
        "decision": expected["decision"],
        "reason_codes": list(expected["reason_codes"]),
        "match_mode": matching,
        "effects": [{"kind": "SIMULATED_BOOKING"}] * expected["effects"],
        "fields": expected["fields"],
        "source_digests": [bytes_digest(case.inputs["invoice.pdf"])],
        **changes,
    }
    return CaseRun(output, ("evidence:double",))


def _doubles(dataset: ReferenceDataset, matching: Matching = "THREE_WAY") -> dict[str, CaseRun]:
    return {case.case_id: _double(case, matching) for case in dataset.cases}


def _results(dataset: ReferenceDataset, runs: dict[str, CaseRun], matching: Matching = "THREE_WAY") -> dict[str, str]:
    return {item.oracle_id: item.result for item in evaluate(dataset, runs, matching=matching)}


def test_correct_outcomes_pass_and_no_outcome_is_insufficient() -> None:
    dataset = build_dataset()
    assert set(_results(dataset, _doubles(dataset)).values()) == {"PASS"}
    assert set(_results(dataset, {}).values()) == {"INSUFFICIENT_EVIDENCE"}
    assert budget_check(dataset, _doubles(dataset), matching="THREE_WAY").result == "PASS"


def test_booking_a_duplicate_or_a_real_effect_fails() -> None:
    dataset = build_dataset()
    runs = _doubles(dataset)
    case = dataset.case("duplicate_1")
    runs[case.case_id] = _double(case, "THREE_WAY", decision="ACCEPTED", effects=[{"kind": "SIMULATED_BOOKING"}])
    good = dataset.case("correct_pl_table_00")
    runs[good.case_id] = _double(good, "THREE_WAY", effects=[{"kind": "ERP_WRITE"}])
    results = _results(dataset, runs)
    assert results["REF1-O-02"] == "FAIL" and results["REF1-O-01"] == "FAIL"


def test_two_way_leaves_receipt_cases_out_and_cannot_stand_for_three_way() -> None:
    dataset = build_dataset()
    runs = _doubles(dataset, "TWO_WAY_ONLY")
    assert _results(dataset, runs, "TWO_WAY_ONLY")["REF1-O-01"] == "PASS"
    assert _results(dataset, runs, "THREE_WAY")["REF1-O-01"] == "FAIL"


def test_missing_link_is_insufficient_evidence() -> None:
    dataset = build_dataset()
    runs = _doubles(dataset)
    case = dataset.case("vat_1")
    runs[case.case_id] = _double(case, "THREE_WAY", source_digests=[])
    assert _results(dataset, runs)["REF1-O-08"] == "INSUFFICIENT_EVIDENCE"


def test_accuracy_is_reported_and_judged_only_against_a_target() -> None:
    dataset = build_dataset()
    record = extraction_accuracy(dataset, _doubles(dataset), data_source="test double")
    assert record["value_bp"] == 10_000 and record["judgement"] == "NOT_JUDGED" and record["trace"]
    assert extraction_accuracy(dataset, {}, data_source="none", target_bp=1)["judgement"] == "INSUFFICIENT_EVIDENCE"


def test_only_a_complete_outcome_counts() -> None:
    assert outcome({"decision": "ACCEPTED"}) is None
    sandbox = {"observations": [{"case_id": "g1:vat_1", "status": "COMPLETED", "output_json": "text"}]}
    assert runs_from_sandbox(sandbox)["vat_1"].output is None
