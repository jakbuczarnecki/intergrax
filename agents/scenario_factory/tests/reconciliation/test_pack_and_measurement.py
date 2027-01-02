# © Artur Czarnecki. All rights reserved.

"""SFP-S8-03 acceptance: one rule pack for both cases, measured on labels its author did not make."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agents.scenario_factory.reconciliation import (
    NOT_MEASURED,
    RULE_PACK_AUTHORS,
    ReconciliationError,
    load_case,
    measure,
    rule_pack_digest,
)
from agents.scenario_factory.reconciliation.pack import RULE_MODULES, rule_pack_content
from agents.scenario_factory.tests.reconciliation.support import (
    INVOICE,
    TIME,
    bill,
    entry,
    invoices,
    work,
    write_case,
)

pytestmark = pytest.mark.unit


def _label(kind: str, record: str, amount: str) -> dict[str, object]:
    return {"kind": kind, "records": [record], "amount": amount}


def _set(root: Path, *, labelled_by: str = "someone-else") -> Path:
    stated = {"format": 1, "authored_by": "data-author", "labelled_by": labelled_by, "cases": ["c001", "c002"]}
    first = write_case(root / "c001", INVOICE, invoices(bill("A", price="11"), bill("B", currency="USD")))
    second = write_case(root / "c002", TIME, work([entry("E1", "2")]))
    (root / "set.json").write_text(json.dumps(stated), encoding="utf-8")
    labels = [_label("OVERPRICED", "invoices.csv:A:1", "10.00"), _label("NO_ORDER", "invoices.csv:B:1", "100")]
    open_entry = [{"records": ["invoices.csv:B:1"], "why": "other currency"}]
    (first / "labels.json").write_text(json.dumps({"losses": labels, "undecided": open_entry}), encoding="utf-8")
    wrong_amount = [_label("UNBILLED_WORK", "time_entries.csv:E1", "999")]
    (second / "labels.json").write_text(json.dumps({"losses": wrong_amount, "undecided": []}), encoding="utf-8")
    return root


def test_precision_and_recall_are_counted_per_kind_and_overall(tmp_path: Path) -> None:
    found = measure(_set(tmp_path))
    assert (found.overall.labelled, found.overall.predicted, found.overall.right) == (3, 2, 2)
    assert (str(found.overall.precision), str(found.overall.recall)) == ("1.0000", "0.6667")
    assert found.overall.amount_right == 1
    assert str(found.score("OVERPRICED").recall) == "1.0000"
    assert str(found.score("NO_ORDER").recall) == "0.0000"
    assert found.score("NO_ORDER").precision == NOT_MEASURED
    assert found.score("DUPLICATE_BILLING").recall == NOT_MEASURED
    assert (found.undecided_labelled, found.undecided_found, found.undecided_counted_as_loss) == (1, 1, 0)
    assert found.undecided_unlabelled == 0
    assert (found.rule_pack_digest, found.labelled_by) == (rule_pack_digest(), "someone-else")


@pytest.mark.parametrize("labeller", [RULE_PACK_AUTHORS[0], RULE_PACK_AUTHORS[0].upper(), f" {RULE_PACK_AUTHORS[0]} "])
def test_a_set_labelled_by_an_author_of_the_pack_is_refused(tmp_path: Path, labeller: str) -> None:
    with pytest.raises(ReconciliationError) as caught:
        measure(_set(tmp_path, labelled_by=labeller), authors=())
    assert caught.value.code == "sfx.reconciliation.own_labels"


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"labelled_by": ""}, "bad_set"),
        ({"format": 2}, "bad_set"),
        ({"cases": []}, "bad_set"),
        ({"cases": ["../c001"]}, "bad_set"),
        ({"cases": ["c001", "c001"]}, "bad_set"),
        ({"cases": ["c404"]}, "file_missing"),
    ],
)
def test_a_malformed_set_is_refused(tmp_path: Path, change: dict[str, object], code: str) -> None:
    root = _set(tmp_path)
    stated = json.loads((root / "set.json").read_text(encoding="utf-8"))
    (root / "set.json").write_text(json.dumps({**stated, **change}), encoding="utf-8")
    with pytest.raises(ReconciliationError) as caught:
        measure(root)
    assert caught.value.code == f"sfx.reconciliation.{code}"


@pytest.mark.parametrize(
    "labels",
    [
        "not json",
        '{"losses": [{"kind": "OTHER", "records": ["a"], "amount": "1"}], "undecided": []}',
        '{"losses": [{"kind": "NO_ORDER", "records": [], "amount": "1"}], "undecided": []}',
        '{"losses": [{"kind": "NO_ORDER", "records": ["a"], "amount": "NaN"}], "undecided": []}',
        '{"losses": []}',
    ],
)
def test_malformed_labels_are_refused(tmp_path: Path, labels: str) -> None:
    root = _set(tmp_path)
    (root / "c001" / "labels.json").write_text(labels, encoding="utf-8")
    with pytest.raises(ReconciliationError):
        measure(root)


@pytest.mark.parametrize(
    ("name", "content", "code"),
    [
        ("invoices.csv", "invoice_id\nA\n", "column_missing"),
        ("invoices.csv", "", "bad_file"),
        ("receipts.csv", "receipt_id,order_id,line_no,quantity,received_on\nR1,O1,1,=1+1,\n", "bad_value"),
        ("receipts.csv", "receipt_id,order_id,line_no,quantity,received_on\nR1,O1,1,-1,\n", "bad_value"),
        ("receipts.csv", "receipt_id,order_id,line_no,quantity,received_on\nR1,O1,1,1e9,\n", "bad_value"),
        ("receipts.csv", "receipt_id,order_id,line_no,quantity,received_on\nR1,O1,1,1,1.2.2026\n", "bad_value"),
        ("receipts.csv", "receipt_id,order_id,line_no,quantity,received_on\n,O1,1,1,\n", "no_id"),
        ("case.json", "[]", "bad_json"),
        ("case.json", '{"kind": "OTHER"}', "bad_kind"),
    ],
)
def test_a_value_that_cannot_be_read_refuses_the_case(tmp_path: Path, name: str, content: str, code: str) -> None:
    folder = write_case(tmp_path, INVOICE, invoices(bill("A")))
    (folder / name).write_bytes(content.encode())
    with pytest.raises(ReconciliationError) as caught:
        load_case(folder)
    assert caught.value.code == f"sfx.reconciliation.{code}"


def test_one_versioned_deterministic_pack_serves_both_cases() -> None:
    assert {"netting.py", "invoice_to_order.py", "time_to_contract.py"} <= set(RULE_MODULES)
    assert rule_pack_content() == rule_pack_content()
    assert rule_pack_digest().startswith("sha256:")


def test_caution_beyond_the_labels_is_counted_per_case_and_record(tmp_path: Path) -> None:
    root = _set(tmp_path)
    labels = root / "c001" / "labels.json"
    stated = json.loads(labels.read_text(encoding="utf-8"))
    labels.write_text(json.dumps({**stated, "undecided": []}), encoding="utf-8")
    write_case(root / "c002", TIME, work([entry("E1", "2"), entry("E2", ""), entry("E3", "", "2026-03-04")]))
    found = measure(root)
    assert (found.undecided_labelled, found.undecided_unlabelled) == (0, 3)
