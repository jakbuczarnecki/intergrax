# © Artur Czarnecki. All rights reserved.

"""SFP-S9-03: the egress allowlist is explicit, compared after parsing, and denies by default."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from agents.scenario_factory.execution.connection_egress import (
    ConnectionRefused,
    is_public_address,
    parse_endpoint,
    require_allowlisted,
)
from agents.scenario_factory.tests.execution.connection_support import HOST, Bench, System, serving

pytestmark = pytest.mark.unit


@pytest.fixture
def bench() -> Iterator[Bench]:
    system = System()
    with serving(system) as port:
        yield Bench(system, port)


def _code(bench: Bench, **platform: object) -> str:
    with pytest.raises(ConnectionRefused) as caught:
        bench.open(bench.platform(**platform))
    assert bench.system.requests == []
    return caught.value.code


def test_nothing_is_reachable_without_an_allowlist_entry(bench: Bench) -> None:
    assert _code(bench, allowlist=()) == "sfx.connection.egress_denied"


@pytest.mark.parametrize(
    "entry",
    [
        "http://erp.test-system.example:1",
        "https://erp.test-system.example:{port}",
        "http://api.erp.test-system.example:{port}",
        "http://test-system.example:{port}",
        "http://erp.test-system.example.attacker.example:{port}",
        "http://еrp.test-system.example:{port}",  # Cyrillic first letter
    ],
)
def test_another_scheme_port_host_or_lookalike_is_not_the_allowed_one(bench: Bench, entry: str) -> None:
    assert _code(bench, allowlist=(entry.format(port=bench.port),)) == "sfx.connection.egress_denied"


def test_trailing_dot_case_and_idn_form_are_compared_after_parsing() -> None:
    require_allowlisted(parse_endpoint("https://ERP.Example.com./api"), ("https://erp.example.com:443",))
    require_allowlisted(parse_endpoint("https://bücher.example.com"), ("https://xn--bcher-kva.example.com",))


@pytest.mark.parametrize(
    "url",
    [
        "https://user:pass@erp.example.com",
        "https://erp.example.com@evil.example.com",
        "https://erp.example.com%2eevil.com",
        "https://erp.example.com\\@evil.example.com",
        "https://erp.example.com/a?token=1",
        "https://erp.example.com/#x",
        "https://erp.example.com/../admin",
        "https://127.0.0.1",
        "https://8.8.8.8",
        "https://[::1]",
        "https://[2606:4700::1111]",
        "https://127.1",
        "https://2130706433",
        "https://0x7f.0x1",
        "https://１２７.0.0.1",
        "https://localhost",
        "https://a.localhost",
        "https://ｌocalhost",
        "https://metadata.google.internal",
        "https://printer.local",
        "https://single",
        "ftp://erp.example.com",
        "erp.example.com",
        "https://erp.example.com:0",
        "https://erp.example.com:99999",
        "https://erp.example.com:port",
        "https:// erp.example.com",
        "https://" + "a" * 100 + ".example.com",
        "https://" + "a." * 5000,
    ],
    ids=lambda url: url[:60],
)
def test_addresses_that_are_no_plain_public_name_are_refused(url: str) -> None:
    with pytest.raises(ConnectionRefused) as caught:
        parse_endpoint(url)
    assert caught.value.code == "sfx.connection.endpoint_invalid"
    text = str(caught.value)
    assert "user:pass" not in text and "token=1" not in text and caught.value.__context__ is None


@pytest.mark.parametrize(
    "address",
    ["127.0.0.1", "10.0.0.5", "192.168.1.1", "172.16.0.1", "169.254.169.254", "100.64.0.1", "0.0.0.0",
     "224.0.0.1", "::1", "fe80::1", "fd00::1", "::ffff:10.0.0.1", "64:ff9b::a00:1", "2002:a00:1::1"],
)  # fmt: skip
def test_a_name_that_resolves_to_an_internal_address_is_not_called(bench: Bench, address: str) -> None:
    code = _code(bench, resolver=lambda host, port: ("93.184.216.34", address), admit_address=is_public_address)
    assert code == "sfx.connection.address_denied"


def test_a_credential_is_never_sent_over_plain_http_to_a_remote_address(bench: Bench) -> None:
    code = _code(bench, resolver=lambda host, port: ("93.184.216.34",), admit_address=is_public_address)
    assert code == "sfx.connection.plaintext_refused"


def test_a_name_that_does_not_resolve_is_unreachable(bench: Bench) -> None:
    def fail(host: str, port: int) -> tuple[str, ...]:
        raise OSError("no such name")

    assert _code(bench, resolver=fail) == "sfx.connector.unreachable"


def test_the_default_admission_refuses_the_test_server_itself(bench: Bench) -> None:
    assert _code(bench, admit_address=is_public_address) == "sfx.connection.address_denied"


def test_the_call_goes_to_the_checked_address_under_the_declared_name(bench: Bench) -> None:
    asked: list[tuple[str, int]] = []

    def once(host: str, port: int) -> tuple[str, ...]:
        asked.append((host, port))
        return ("127.0.0.1",)

    session = bench.open(bench.platform(resolver=once))
    assert set(asked) == {(HOST, bench.port)} and len(asked) == len(bench.system.requests)
    assert session.qualification.endpoint == f"http://{HOST}:{bench.port}/api"
