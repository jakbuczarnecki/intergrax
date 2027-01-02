# © Artur Czarnecki. All rights reserved.

"""Small invented cases in set format 1, written for these tests only."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from agents.scenario_factory.reconciliation import Outcome, evaluate, load_case
from agents.scenario_factory.reconciliation.case import CASE_FILES, CaseKind

INVOICE: CaseKind = "INVOICE_TO_ORDER"
TIME: CaseKind = "TIME_TO_CONTRACT"


def write_case(
    directory: Path,
    kind: CaseKind,
    files: Mapping[str, Sequence[str]],
    *,
    period: tuple[str, str] = ("2026-03-01", "2026-03-31"),
    tolerance: str = "2",
    quantity_tolerance: str = "0",
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    stated = {
        "kind": kind,
        "period": {"from": period[0], "to": period[1]},
        "price_tolerance_percent": tolerance,
        "quantity_tolerance": quantity_tolerance,
        "currency": "EUR",
    }
    (directory / "case.json").write_text(json.dumps(stated), encoding="utf-8")
    for name, shape in CASE_FILES[kind].items():
        lines = [",".join(shape.columns), *files.get(name, ())]
        (directory / name).write_bytes(("\n".join(lines) + "\n").encode())
    return directory


def run_case(
    directory: Path,
    kind: CaseKind,
    files: Mapping[str, Sequence[str]],
    *,
    period: tuple[str, str] = ("2026-03-01", "2026-03-31"),
    quantity_tolerance: str = "0",
) -> Outcome:
    folder = write_case(directory, kind, files, period=period, quantity_tolerance=quantity_tolerance)
    return evaluate(load_case(folder))


def losses(outcome: Outcome) -> dict[tuple[str, str], str]:
    return {
        (item.kind, " ".join(ref.text() for ref in item.records)): format(item.amount.normalize(), "f")
        for item in outcome.losses
    }


def undecided(outcome: Outcome) -> set[tuple[str, str]]:
    return {(item.code, " ".join(ref.text() for ref in item.records)) for item in outcome.undecided}


# order_id,line_no,supplier_id,item_id,quantity,unit_price,currency,ordered_on
ORDER = "O1,1,S1,bolt,10,10.00,EUR,2026-02-01"
# receipt_id,order_id,line_no,quantity,received_on
RECEIPT = "R1,O1,1,10,2026-02-10"


def bill(
    invoice: str,
    quantity: str = "10",
    price: str = "10.00",
    *,
    order: tuple[str, str] = ("O1", "1"),
    item: str = "bolt",
    currency: str = "EUR",
    day: str = "2026-03-05",
    line: str = "1",
    kind: str = "INVOICE",
    corrects: str = "",
) -> str:
    return f"{invoice},{line},S1,{order[0]},{order[1]},{item},{quantity},{price},{currency},{day},{kind},{corrects}"


def invoices(
    *lines: str, orders: Sequence[str] = (ORDER,), receipts: Sequence[str] = (RECEIPT,)
) -> dict[str, Sequence[str]]:
    return {"orders.csv": orders, "receipts.csv": receipts, "invoices.csv": lines}


# contract_id,project_id,role,hourly_rate,currency,valid_from,valid_to,monthly_hours_cap
CONTRACT = "C1,P1,dev,100,EUR,2026-01-01,2026-12-31,160"


def entry(name: str, hours: str, day: str = "2026-03-02", billable: str = "yes") -> str:
    return f"{name},P1,person-{name},dev,{day},{hours},{billable}"


def charged(
    invoice: str,
    hours: str,
    rate: str = "100",
    *,
    period: tuple[str, str] = ("2026-03-01", "2026-03-31"),
    currency: str = "EUR",
    kind: str = "INVOICE",
    corrects: str = "",
) -> str:
    return f"{invoice},1,P1,dev,{period[0]},{period[1]},{hours},{rate},{currency},{kind},{corrects}"


def work(
    entries: Sequence[str], lines: Sequence[str] = (), contracts: Sequence[str] = (CONTRACT,)
) -> dict[str, Sequence[str]]:
    return {"time_entries.csv": entries, "contracts.csv": contracts, "invoice_lines.csv": lines}
