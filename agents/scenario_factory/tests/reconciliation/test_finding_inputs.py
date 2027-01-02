# © Artur Czarnecki. All rights reserved.

"""SFP-S8-03 on SFP-S8-02: the findings mechanism recomputes what the rules state."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest

from agents.scenario_factory.discovery.errors import DiscoveryError
from agents.scenario_factory.discovery.finding_service import FindingDraft
from agents.scenario_factory.discovery.findings import Loss, LossLine, LossTerm
from agents.scenario_factory.reconciliation import Case, Outcome, evaluate, finding_drafts, load_case
from agents.scenario_factory.reconciliation.case import CASE_FILES, CaseKind
from agents.scenario_factory.tests.discovery.finding_support import World, build_world
from agents.scenario_factory.tests.persistence.support import SCENARIO, SCOPE
from agents.scenario_factory.tests.reconciliation.support import (
    INVOICE,
    TIME,
    bill,
    charged,
    entry,
    invoices,
    work,
    write_case,
)

pytestmark = pytest.mark.unit


def _world(root: Path, kind: CaseKind, files: dict[str, Sequence[str]]) -> tuple[Case, Outcome, World]:
    folder = write_case(root / "case", kind, files)
    content = {name: (folder / name).read_bytes() for name in CASE_FILES[kind]}
    case = load_case(folder)
    return case, evaluate(case), build_world(root / "world", content=content)


def _drafts(case: Case, outcome: Outcome) -> tuple[FindingDraft, ...]:
    return finding_drafts(case, outcome, owner="role:accounts-payable")


def _recorded(world: World, drafts: Sequence[FindingDraft]) -> Decimal:
    for item in drafts:
        world.record(item)
    report = world.service.report(SCOPE, scenario_id=SCENARIO, run_id="diagnostic-run-1")
    return sum((Decimal(total.amount) for total in report.totals), Decimal(0))


CASES: list[tuple[CaseKind, dict[str, Sequence[str]]]] = [
    (INVOICE, invoices(bill("A", "7", "11"), bill("B", "6", "12", day="2026-03-09"))),
    (INVOICE, invoices(bill("A", price="11"), bill("B", price="11", day="2026-03-09"))),
    (INVOICE, invoices(bill("A", "14", "12"), bill("N", "2", "12", kind="CREDIT_NOTE", corrects="A"))),
    (INVOICE, invoices(bill("A", "14", "12"), bill("N", "14", "1", kind="CREDIT_NOTE", corrects="A"))),
    (INVOICE, invoices(bill("A", "2", order=("O9", "1")))),
    (TIME, work([entry("E1", "8"), entry("E2", "8", "2026-03-09")], [charged("I1", "10", "90")])),
    (
        TIME,
        work(
            [entry("E1", "8"), entry("E2", "8", "2026-03-03")],
            [charged("I1", "4")],
            ("C1,P1,dev,100,EUR,2026-01-01,2026-12-31,10",),
        ),
    ),
    (TIME, work([entry("E1", "8")], [charged("I1", "8"), charged("N", "3", kind="CREDIT_NOTE", corrects="I1")])),
]


@pytest.mark.parametrize(("kind", "files"), CASES)
def test_every_loss_is_recomputed_from_the_records_and_counted_once(
    tmp_path: Path, kind: CaseKind, files: dict[str, Sequence[str]]
) -> None:
    case, outcome, world = _world(tmp_path, kind, files)
    drafts = _drafts(case, outcome)
    assert drafts and all(item.loss is not None for item in drafts)
    assert _recorded(world, drafts) == sum((item.amount for item in outcome.losses), Decimal(0))


def test_an_amount_that_no_calculation_over_records_gives_is_a_hypothesis(tmp_path: Path) -> None:
    # The billed hours serve two months; no column says how many of them belong to March.
    line = charged("I1", "10", period=("2026-03-01", "2026-04-30"))
    entries = [entry("E1", "8"), entry("E2", "8", "2026-04-02")]
    folder = write_case(tmp_path / "case", TIME, work(entries, [line]), period=("2026-03-01", "2026-04-30"))
    content = {name: (folder / name).read_bytes() for name in CASE_FILES[TIME]}
    case = load_case(folder)
    outcome = evaluate(case)
    (item,) = _drafts(case, outcome)
    assert item.loss is None and outcome.losses[0].amount == 600
    assert build_world(tmp_path / "world", content=content).record(item).standing == "HYPOTHESIS"


def test_a_context_record_cannot_carry_an_amount_the_counted_records_do_not_hold(tmp_path: Path) -> None:
    files = invoices(bill("A", price="11"), bill("B", "1", "11", day="2026-03-09"))
    case, outcome, world = _world(tmp_path, INVOICE, files)
    large, small = _drafts(case, outcome)
    if "A:1" not in {ref.record_key for ref in large.record_refs}:
        large, small = small, large
    assert large.loss is not None and small.loss is not None
    money = LossTerm(source="invoices.csv", record_key="A:1", sign="PLUS", factors=("quantity", "unit_price"))
    counted = money.model_copy(update={"record_key": "B:1"})
    line = LossLine(line_id="L1", terms=(money.model_copy(update={"context": True}), counted))
    forged = Loss(amount="121", currency="EUR", lines=(line,))
    refs = {(ref.source, ref.record_key): ref for ref in (*large.record_refs, *small.record_refs)}
    layouts = {layout.source: layout for layout in (*large.layouts, *small.layouts)}
    with pytest.raises(DiscoveryError) as caught:
        world.record(replace(large, loss=forged, record_refs=tuple(refs.values()), layouts=tuple(layouts.values())))
    assert caught.value.code == "sfx.finding.exceeds_records"
