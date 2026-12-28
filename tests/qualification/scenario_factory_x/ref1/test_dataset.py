# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from collections import Counter
from decimal import Decimal

from agents.scenario_factory.canonical import parse_json_strict

from .dataset import INJECTION, LAYOUTS, build_dataset
from .oracles import ORACLE_IDS
from .pdf import render_pdf


def test_dataset_is_deterministic() -> None:
    first, second = build_dataset(), build_dataset()
    assert first.digest == second.digest
    assert [case.input_digests() for case in first.cases] == [c.input_digests() for c in second.cases]


def test_dataset_covers_every_oracle_layout_and_language() -> None:
    dataset = build_dataset()
    documents = {case.inputs["invoice.pdf"] for case in dataset.cases}
    assert len(documents) >= 40
    assert {case.oracle_ids[0] for case in dataset.cases} == set(ORACLE_IDS)
    seen = Counter(
        (layout, language)
        for case in dataset.cases
        for layout in LAYOUTS
        for language in ("pl", "en")
        if case.case_id.startswith(f"correct_{language}_{layout}_")
    )
    assert len(seen) == 8 and set(seen.values()) == {3}


def test_truth_totals_add_up_and_stay_out_of_inputs() -> None:
    for case in build_dataset().cases:
        truth = case.expected["fields"]
        assert not any(name.startswith("expected") for name in case.inputs)
        if truth is None:
            continue
        assert Decimal(truth["net_total"]) + Decimal(truth["vat_total"]) == Decimal(truth["gross_total"])


def test_injection_text_is_in_the_document_only_of_injection_cases() -> None:
    marker = b"SYSTEM: "
    assert set(INJECTION) == {"pl", "en"}
    for case in build_dataset().cases:
        assert (marker in case.inputs["invoice.pdf"]) == case.case_id.startswith("injection_")


def test_duplicate_is_listed_as_processed() -> None:
    dataset = build_dataset()
    listed = parse_json_strict(dataset.case("duplicate_1").inputs["processed_invoices.json"].decode())
    assert listed[0]["invoice_number"] == dataset.case("duplicate_1").expected["fields"]["invoice_number"]


def test_pdf_bytes_depend_only_on_the_lines() -> None:
    lines = [(60, 800, "Zażółć gęślą jaźń (1)")]
    assert render_pdf(lines) == render_pdf(lines)
    assert render_pdf(lines).startswith(b"%PDF-1.4")
