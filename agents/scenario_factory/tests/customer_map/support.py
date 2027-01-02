# © Artur Czarnecki. All rights reserved.

"""Synthetic exports of two periods and the diagnoses over them (tests only)."""

from __future__ import annotations

from agents.scenario_factory.discovery.finding_service import FindingDraft
from agents.scenario_factory.tests.discovery import finding_support as found

HEADER = "line_id,invoice_no,qty,price,agreed_price,currency\n"
E1 = "E1,INV-100,10,12.50,11.00,EUR\n"
E2 = "E2,INV-101,3,100.10,100.00,EUR\n"
E2_NEWER = "E2,INV-101,3,100.20,100.00,EUR\n"
E3 = "E3,INV-102,1,500.00,0,EUR\n"
E5 = "E5,INV-200,2,40.00,30.00,USD\n"
E7 = "E7,INV-700,4,30.00,25.00,EUR\n"

#: A newer export is another released source, so it has another id.
CONTENT = {
    "erp": (HEADER + E1 + E2 + E3 + E5).encode(),
    "erp-2": (HEADER + E1 + E2_NEWER + E3 + E5 + E7).encode(),
    "erp-3": (HEADER + E1).encode(),
    "bank": found.BANK.encode(),
    "bank-2": (found.BANK + "B4;INV-901;1,00;EUR;Ola\n").encode(),
}
AMOUNTS = {("erp", "E1"): "15", ("erp", "E2"): "0.3", ("erp", "E5"): "20"}
NEWER = {("erp-2", "E1"): "15", ("erp-2", "E2"): "0.6", ("erp-2", "E3"): "500", ("erp-2", "E7"): "20"}


def finding(source: str, key: str, amount: str) -> FindingDraft:
    layout = found.ERP_LAYOUT.model_copy(update={"source": source})
    record = found.ref("erp", key, {"erp": CONTENT[source]}).model_copy(update={"source": source})
    lines = {
        "l1": (found.term(source, key, "qty", "price"), found.term(source, key, "qty", "agreed_price", sign="MINUS"))
    }
    return found.draft(
        f"f-{key}",
        amount,
        lines,
        currency="USD" if key == "E5" else "EUR",
        refs=(record,),
        layouts=(layout,),
    )
