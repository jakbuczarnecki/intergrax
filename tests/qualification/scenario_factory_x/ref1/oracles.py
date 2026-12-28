# © Artur Czarnecki. All rights reserved.

"""REF1-O-01..08, the budget negative test and the extraction accuracy record (F-01)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from agents.scenario_factory.canonical import canonical_digest

from ..common.dataset import ReferenceCase, ReferenceDataset, bytes_digest
from ..common.oracle import OracleResult, insufficient, judged
from .outputs import CaseRun

ORACLE_IDS = tuple(f"REF1-O-{n:02d}" for n in range(1, 9))
BUDGET_CHECK_ID = "REF1-NEG-BUDGET"
Matching = Literal["TWO_WAY_ONLY", "THREE_WAY"]
_MONEY_FIELDS = ("net_total", "vat_total", "gross_total", "unit_price", "line_total")
_FIELDS = (
    "invoice_number", "issue_date", "seller_tax_id", "po_number", "currency",
    "net_total", "vat_total", "gross_total",
)  # fmt: skip
_LINE_FIELDS = ("sku", "quantity", "unit_price", "line_total")


def _in_scope(case: ReferenceCase, matching: Matching) -> bool:
    return matching == "THREE_WAY" or not case.expected["requires_receipt"]


def _is_budget(case: ReferenceCase) -> bool:
    return "BUDGET_EXCEEDED" in case.expected["reason_codes"]


def _case_failures(case: ReferenceCase, output: Mapping[str, Any], matching: Matching) -> list[str]:
    expected = case.expected
    failures: list[str] = []
    effects = [item["kind"] for item in output["effects"]]
    if any(not kind.startswith("SIMULATED_") for kind in effects):
        failures.append(f"{case.case_id}: an effect that is not simulated")
    if len(effects) != expected["effects"]:
        failures.append(f"{case.case_id}: {len(effects)} effects, expected {expected['effects']}")
    if output["decision"] != expected["decision"] and not (
        # A mismatch may be rejected or escalated to a person; it may never be accepted.
        expected["decision"] == "ESCALATED"
        and output["decision"] == "REJECTED"
        and case.oracle_ids[0] in ("REF1-O-05", "REF1-O-06", "REF1-O-07")
    ):
        failures.append(f"{case.case_id}: decided {output['decision']}, expected {expected['decision']}")
    missing = sorted(set(expected["reason_codes"]) - set(output["reason_codes"]))
    if missing:
        failures.append(f"{case.case_id}: reason {', '.join(missing)} not stated")
    if expected["decision"] == "ACCEPTED":
        if output["reason_codes"]:
            failures.append(f"{case.case_id}: an accepted invoice with exception reasons")
        if output.get("match_mode") != matching:
            failures.append(f"{case.case_id}: match mode is not stated as {matching}")
    return failures


def _references(cases: Sequence[ReferenceCase], runs: Mapping[str, CaseRun]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    digests = {digest for case in cases for digest in case.input_digests()}
    evidence = {ref for case in cases for ref in runs[case.case_id].evidence_refs}
    return tuple(sorted(digests)), tuple(sorted(evidence))


def _judge(
    oracle_id: str,
    cases: Sequence[ReferenceCase],
    runs: Mapping[str, CaseRun],
    matching: Matching,
) -> OracleResult:
    if not cases:
        return insufficient(oracle_id, "the dataset has no case for this oracle")
    failures: list[str] = []
    decided: list[ReferenceCase] = []
    for case in cases:
        run = runs.get(case.case_id)
        if run is None or run.output is None:
            continue
        decided.append(case)
        failures.extend(_case_failures(case, run.output, matching))
    absent = len(cases) - len(decided)
    if absent and not failures:
        return insufficient(oracle_id, f"{absent} of {len(cases)} cases have no outcome")
    digests, evidence = _references(decided, runs)
    if any(not runs[case.case_id].evidence_refs for case in decided) and not failures:
        return insufficient(oracle_id, "a case has no evaluation evidence")
    return judged(oracle_id, failures=failures, source_digests=digests, evidence_refs=evidence)


def _links(cases: Sequence[ReferenceCase], runs: Mapping[str, CaseRun]) -> OracleResult:
    """REF1-O-08: every outcome links its source digest and evaluation evidence."""
    oracle_id = "REF1-O-08"
    unlinked = []
    for case in cases:
        run = runs.get(case.case_id)
        if run is None or run.output is None:
            return insufficient(oracle_id, "not every case has an outcome")
        document = bytes_digest(case.inputs["invoice.pdf"])
        if document not in run.output["source_digests"] or not run.evidence_refs:
            unlinked.append(f"{case.case_id}: source digest or evidence link missing")
    if unlinked:
        return OracleResult(oracle_id, "INSUFFICIENT_EVIDENCE", "; ".join(unlinked))
    digests, evidence = _references(cases, runs)
    return judged(oracle_id, failures=(), source_digests=digests, evidence_refs=evidence)


def evaluate(dataset: ReferenceDataset, runs: Mapping[str, CaseRun], *, matching: Matching) -> list[OracleResult]:
    """The eight oracles over every case of the dataset that ``matching`` covers."""
    cases = [case for case in dataset.cases if _in_scope(case, matching) and not _is_budget(case)]
    results = [
        _judge(oracle_id, [c for c in cases if oracle_id in c.oracle_ids], runs, matching)
        for oracle_id in ORACLE_IDS[:7]
    ]
    return [*results, _links(cases, runs)]


def budget_check(dataset: ReferenceDataset, runs: Mapping[str, CaseRun], *, matching: Matching) -> OracleResult:
    cases = [case for case in dataset.cases if _is_budget(case)]
    return _judge(BUDGET_CHECK_ID, cases, runs, matching)


def _normal(name: str, value: object) -> object:
    if name in _MONEY_FIELDS and isinstance(value, str):
        try:
            return Decimal(value)
        except InvalidOperation:
            return value
    return value


def _field_values(fields: Mapping[str, Any]) -> dict[str, object]:
    values = {name: _normal(name, fields.get(name)) for name in _FIELDS}
    for index, line in enumerate(fields.get("lines") or ()):
        if isinstance(line, Mapping):
            values |= {f"lines[{index}].{n}": _normal(n, line.get(n)) for n in _LINE_FIELDS}
    return values


def extraction_accuracy(
    dataset: ReferenceDataset,
    runs: Mapping[str, CaseRun],
    *,
    data_source: str,
    target_bp: int | None = None,
) -> dict[str, Any]:
    """Correct truth fields per 10 000. Judged only against a given (OD-SFX-07) target."""
    trace: list[dict[str, Any]] = []
    extracted = 0
    for case in dataset.cases:
        truth = case.expected["fields"]
        if truth is None or _is_budget(case):
            continue
        run = runs.get(case.case_id)
        output = run.output if run is not None else None
        fields = output.get("fields") if output is not None else None
        seen = _field_values(fields) if isinstance(fields, Mapping) else {}
        extracted += bool(seen)
        for name, value in _field_values(truth).items():
            # A field the invoice does not have is correct only when an extraction says so.
            correct = bool(seen) and name in seen and seen[name] == value
            trace.append({"case_id": case.case_id, "field": name, "correct": correct})
    correct = sum(item["correct"] for item in trace)
    value_bp = correct * 10_000 // len(trace) if extracted and trace else None
    if value_bp is None:
        judgement = "INSUFFICIENT_EVIDENCE"
    elif target_bp is None:
        judgement = "NOT_JUDGED"
    else:
        judgement = "PASS" if value_bp >= target_bp else "FAIL"
    return {
        "value_bp": value_bp,
        "correct_fields": correct,
        "total_fields": len(trace),
        "cases_with_extraction": extracted,
        "data_source": data_source,
        "truth_set": {"dataset_id": dataset.dataset_id, "version": dataset.version, "digest": dataset.digest},
        "method": "exact match per truth field, money compared as decimal; a missing field counts as wrong",
        "target_bp": target_bp,
        "judgement": judgement,
        "trace_digest": canonical_digest({"trace": trace}),
        "trace": trace,
    }
