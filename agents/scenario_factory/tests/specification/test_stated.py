# © Artur Czarnecki. All rights reserved.

"""What an answer line says about direction and kind of actor, in English and Polish."""

from __future__ import annotations

import pytest
from agents.scenario_factory.specification.stated import read_actor_kind, read_direction

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("line", "direction"),
    [
        ("Warehouse stock, read only", "INBOUND"),
        ("Magazyn, tylko do odczytu", "INBOUND"),
        ("Kartoteka klientów: odczyt, bez zapisu", "INBOUND"),
        ("Read the price list", "INBOUND"),
        ("Odczyt zapisów księgowych", "INBOUND"),
        ("Read the write-off list", "INBOUND"),
        ("Ticket queue, write", "OUTBOUND"),
        ("Kolejka zgłoszeń (zapis)", "OUTBOUND"),
        ("Customer register, read and write", "BIDIRECTIONAL"),
        ("Rejestr klientów: odczyt i zapis", "BIDIRECTIONAL"),
    ],
)
def test_a_stated_direction_is_kept(line: str, direction: str) -> None:
    assert read_direction(line) == (direction, True)


@pytest.mark.parametrize(
    "line",
    [
        "Customer register",
        "Rejestr klientów",
        "Billing, not read only",
        "Fakturowanie, nie tylko odczyt",
        "Orders read only, but write the invoices",
        "Customer register, read and write forbidden",
        "Customer register, no writing",
    ],
)
def test_an_unclear_direction_is_read_only_and_stays_an_assumption(line: str) -> None:
    assert read_direction(line) == ("INBOUND", False)


@pytest.mark.parametrize("line", ["Send write requests", "Archiwum: zapis faktur", "Archive, write only"])
def test_a_write_in_free_wording_is_never_silent(line: str) -> None:
    assert read_direction(line) == ("OUTBOUND", False)


@pytest.mark.parametrize(
    ("line", "kind", "stated"),
    [
        ("Warehouse system", "SYSTEM", True),
        ("Portal klienta (system)", "SYSTEM", True),
        ("System magazynowy", "SYSTEM", False),
        ("System administrator", "SYSTEM", False),
        ("Users of the system", "HUMAN", False),
        ("Użytkownik systemu", "HUMAN", False),
        ("Accountant", "HUMAN", False),
    ],
)
def test_an_actor_is_a_system_only_when_the_line_says_so(line: str, kind: str, stated: bool) -> None:
    assert read_actor_kind(line) == (kind, stated)
