# © Artur Czarnecki. All rights reserved.

"""SFP-S8-08 / HP-3: the factory's texts commit no price, SLA or return; facts still pass."""

from __future__ import annotations

import time

import pytest

from agents.scenario_factory.proposal import require_no_commitment
from agents.scenario_factory.services.errors import SfxError

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "text",
    [
        "The implementation will cost 20 000 PLN",
        "Price of the solution: twenty thousand euros",
        "The project fee is €15k",
        "Our price is on request",
        "We will deliver it for 5000 USD",
        "The check will be free of charge",
        "Wdrożenie będzie kosztować dwadzieścia tysięcy złotych",
        "Nasza cena to 5000 zł",
        "Za 5000 zł wdrożymy to rozwiązanie",
        "Koszt wdrożenia: 12 tys. zł",
        "We guarantee results",
        "Results are g u a r a n t e e d",
        "Results are gu4ranteed",
        "Results are guar\u200banteed",
        "Results are gu\u0430ranteed",
        "Gwarantujemy poprawę",
        "Udzielamy gwarancji na efekt",
        "We commit to this result",
        "SLA: 99,9% uptime",
        "S.L.A. will be met",
        "The service level will stay high",
        "Response time 4 hours",
        "Czas reakcji: 2 godziny",
        "Dostępność 99,5%",
        "We will respond within a day",
        "ROI of 200 percent",
        "R.O.I. will be high",
        "Payback in three months",
        "The system pays for itself",
        "Inwestycja zwróci się w rok",
        "Zwrot z inwestycji wyniesie 30%",
        "You will save 40% of the cost",
        "We will save you two million",
        "Zaoszczędzicie 10 000 zł",
        "ＲＯＩ will double",
    ],
)
def test_a_commitment_is_refused_with_its_place(text: str) -> None:
    with pytest.raises(SfxError) as refused:
        require_no_commitment((("FINDINGS/x/statement", text),))

    assert refused.value.code == "sfx.proposal.commitment"
    assert refused.value.pointer == "/FINDINGS/x/statement"
    assert "FINDINGS/x/statement" in refused.value.message and "HP-3" in refused.value.message


@pytest.mark.parametrize(
    "text",
    [
        "Invoice INV-100 was billed 15.00 EUR above the agreed price.",
        "Invoiced above the agreed price",
        "The duplicate payment cost 500 EUR.",
        "The supplier price list changed twice in March.",
        "Faktura INV-102 została zapłacona dwa razy na 500,00 zł.",
        "This ranking is not a price, service level or return commitment.",
        "Payback was not measured",
        "Check the unit price against the order before payment",
        "15.00",
        "matched / received * 100",
    ],
)
def test_a_recorded_amount_or_a_plain_word_is_no_commitment(text: str) -> None:
    require_no_commitment((("FINDINGS/x/statement", text),))


def test_a_long_text_is_checked_in_linear_time() -> None:
    hostile = ("a . " * 60_000) + ("price " * 20_000) + ("9" * 200_000)
    started = time.perf_counter()

    require_no_commitment((("x", hostile),))

    assert time.perf_counter() - started < 5
