# © Artur Czarnecki. All rights reserved.

"""SFP-S9-03: a read-only connection is proven by a refused write and never exposes its credential."""

from __future__ import annotations

import base64
import logging
import traceback
from collections.abc import Iterator, Mapping
from pathlib import Path
from urllib.parse import quote

import pytest
from intergrax.runtime.vendor_knowledge.tenant_connections import TenantConnectionAdministrativeStatus

from agents.scenario_factory.contracts.schema_export import SCHEMA_CONTRACTS
from agents.scenario_factory.execution.connection_egress import ConnectionRefused
from agents.scenario_factory.execution.connection_link import ConnectionPlatform
from agents.scenario_factory.execution.connection_records import ConnectionQualification
from agents.scenario_factory.execution.integration_failures import (
    FAULTS,
    ControlledRun,
    FaultKind,
    Side,
    run_failure_suite,
)
from agents.scenario_factory.execution.integration_read import ReadExpectation, read_all
from agents.scenario_factory.execution.write_ports import ConnectorError
from agents.scenario_factory.tests.execution.connection_support import (
    SECRET_REF,
    TOKEN,
    Bench,
    System,
    serving,
)
from agents.scenario_factory.tests.execution.test_sfx_integration_failures import (
    PagedSystem,
    ReadRun,
    Subject,
)

pytestmark = pytest.mark.unit

_EXPECTATION = ReadExpectation("v1", "s1", frozenset({"id", "status"}))


@pytest.fixture
def bench() -> Iterator[Bench]:
    system = System()
    with serving(system) as port:
        yield Bench(system, port)


def _refused(bench: Bench, platform: ConnectionPlatform | None = None, **changes: object) -> ConnectionRefused:
    with pytest.raises(ConnectionRefused) as caught:
        bench.open(platform, **changes)
    return caught.value


def _forms(secret: str) -> tuple[str, ...]:
    raw = secret.encode()
    return (secret, quote(secret), raw.hex(), base64.b64encode(raw).decode().rstrip("="))


def _assert_clean(text: str, secret: str = TOKEN) -> None:
    for form in _forms(secret):
        for start in range(len(form) - 7):
            assert form[start : start + 8] not in text, f"a part of the credential is in: {text[:400]}"


def _everything(error: BaseException) -> str:
    """Text, repr, the whole chain and the locals of every frame of the factory."""
    parts: list[str] = []
    seen: BaseException | None = error
    while seen is not None:
        parts += [str(seen), repr(seen), repr(seen.args)]
        frame = seen.__traceback__
        while frame is not None:
            name = Path(frame.tb_frame.f_code.co_filename)
            if name.parent.name == "execution" and name.parent.parent.name == "scenario_factory":
                parts.append(repr(frame.tb_frame.f_locals))
            frame = frame.tb_next
        seen = seen.__cause__ or seen.__context__
    return "\n".join(parts + traceback.format_exception(error))


def test_the_scope_is_proven_by_a_refused_write_and_reading_uses_get_only(bench: Bench) -> None:
    session = bench.open()
    record = session.qualification
    assert [(item.path, item.status) for item in record.refused_writes] == [("/customers", 403), ("/orders", 403)]
    assert bench.system.requests == [("GET", "/api/orders"), ("POST", "/api/customers"), ("POST", "/api/orders")]
    assert record.secret_ref == SECRET_REF and record.inventory_ref == bench.inventory.artifact_ref()
    record.verify_digest()
    assert ConnectionQualification in SCHEMA_CONTRACTS
    bench.system.requests.clear()
    records = read_all(session, _EXPECTATION, ReadRun(None).breaker)
    assert [item.record_id for item in records] == ["1", "2", "3", "4"]
    assert {method for method, _ in bench.system.requests} == {"GET"}
    assert bench.limiter.calls == 5


@pytest.mark.parametrize("status", [200, 201, 202, 204])
def test_a_system_that_accepts_a_write_is_no_read_only_connection(bench: Bench, status: int) -> None:
    bench.system.write_status["/api/orders"] = status
    assert _refused(bench).code == "sfx.connection.write_accepted"


@pytest.mark.parametrize("status", [301, 302, 307, 400, 404, 405, 409, 422, 429, 500, 502, 503])
def test_an_ambiguous_answer_to_the_probe_proves_nothing(bench: Bench, status: int) -> None:
    bench.system.write_status["/api/customers"] = status
    bench.system.extra_headers["Location"] = "http://elsewhere.example/"
    assert _refused(bench).code == "sfx.connection.scope_unproven"


def test_a_probe_without_an_answer_proves_nothing(bench: Bench) -> None:
    bench.system.write_delay = 3.0
    bench.timeout = 0.3
    error = _refused(bench)
    assert error.code == "sfx.connection.scope_unproven" and "timeout" in str(error)


def test_a_probe_answered_with_401_is_a_refused_credential_not_a_proof(bench: Bench) -> None:
    bench.system.write_status["/api/customers"] = 401
    assert _refused(bench).code == "sfx.connector.credential_refused"


def test_a_credential_that_cannot_read_is_not_qualified(bench: Bench) -> None:
    bench.system.read_status = 403
    assert _refused(bench).code == "sfx.connector.access_refused"
    assert [method for method, _ in bench.system.requests] == ["GET"]


def _revoke(bench: Bench) -> None:
    bench.connections.change(administrative_status=TenantConnectionAdministrativeStatus.REVOKED)


def _disable(bench: Bench) -> None:
    bench.connections.change(administrative_status=TenantConnectionAdministrativeStatus.DISABLED)


def _reconfigure(bench: Bench) -> None:
    bench.connections.change(configuration_version=2)


def _delete_secret(bench: Bench) -> None:
    bench.secrets.delete_secret(SECRET_REF)


def _rotate_at_the_system(bench: Bench) -> None:
    bench.system.token = "another-value-that-the-system-expects-now"


@pytest.mark.parametrize(
    ("act", "code", "reaches_system"),
    [
        (_revoke, "sfx.connection.revoked", False),
        (_disable, "sfx.connection.disabled", False),
        (_reconfigure, "sfx.connection.changed", False),
        (_delete_secret, "sfx.connector.credential_revoked", False),
        (_rotate_at_the_system, "sfx.connector.credential_refused", True),
    ],
)
def test_a_revoked_credential_or_connection_stops_the_run_with_its_cause(
    bench: Bench, act, code: str, reaches_system: bool
) -> None:
    session = bench.open()
    bench.system.requests.clear()
    act(bench)
    with pytest.raises(ConnectorError) as first:
        read_all(session, _EXPECTATION, ReadRun(None).breaker)
    assert first.value.code == code
    assert bool(bench.system.requests) is reaches_system
    seen = len(bench.system.requests)
    with pytest.raises(ConnectorError) as again:
        session.read_page(None)
    assert again.value.code == code and len(bench.system.requests) == seen


def test_a_revoked_or_foreign_connection_is_not_opened(bench: Bench) -> None:
    assert _refused(bench, connection_ref="other").code == "sfx.connection.unknown"
    _revoke(bench)
    assert _refused(bench).code == "sfx.connection.revoked"
    assert bench.system.requests == []


def test_the_rate_limit_of_the_platform_holds_back_the_call(bench: Bench) -> None:
    session = bench.open()
    bench.limiter.limit = bench.limiter.calls
    bench.system.requests.clear()
    with pytest.raises(ConnectionRefused) as caught:
        session.read_page(None)
    assert caught.value.code == "sfx.connector.rate_limited" and bench.system.requests == []


@pytest.mark.parametrize("status", [401, 403, 404, 429, 500, 302])
def test_no_credential_in_records_logs_or_errors_when_the_system_echoes_it(
    bench: Bench, status: int, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    echoed = " ".join((*_forms(TOKEN), TOKEN[3:20]))
    session = bench.open()
    bench.system.echo = echoed
    bench.system.read_status = status
    if status == 302:
        bench.system.extra_headers["Location"] = f"http://elsewhere.example/?token={TOKEN}"
    with pytest.raises(ConnectionRefused) as caught:
        session.read_page(None)
    _assert_clean(_everything(caught.value))
    _assert_clean(caplog.text)
    _assert_clean(session.qualification.model_dump_json())
    _assert_clean(repr(session) + repr(vars(session)) + repr(bench.platform()))


@pytest.mark.parametrize("cursor", [TOKEN, TOKEN[5:14], quote(TOKEN), base64.b64encode(TOKEN.encode()).decode()])
def test_a_cursor_that_carries_the_credential_is_not_sent(
    bench: Bench, cursor: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    session = bench.open()
    bench.system.requests.clear()
    with pytest.raises(ConnectionRefused) as caught:
        session.read_page(cursor)
    assert caught.value.code == "sfx.connector.credential_in_address" and bench.system.requests == []
    _assert_clean(_everything(caught.value).replace(repr(cursor), ""))
    _assert_clean(caplog.text)


@pytest.mark.parametrize("broken", [f"{TOKEN}\r\nX: y", f"{TOKEN} tail", f"{TOKEN}ą"])
def test_a_credential_that_is_no_header_value_is_refused_without_its_text(bench: Bench, broken: str) -> None:
    bench.secrets.put_secret(SECRET_REF, broken)
    error = _refused(bench)
    assert error.code == "sfx.connector.credential_unusable" and bench.system.requests == []
    _assert_clean(_everything(error))


def test_settings_that_repeat_the_credential_or_are_wrong_are_refused_without_echo(bench: Bench) -> None:
    bench.connections.change(validated_secret_free_config=bench.config(read_path=f"/{TOKEN}"))
    error = _refused(bench)
    assert error.code == "sfx.connector.credential_in_address" and bench.system.requests == []
    bench.connections.change(validated_secret_free_config=bench.config(calls_per_minute=TOKEN, extra=TOKEN))
    error = _refused(bench)
    assert error.code == "sfx.connection.settings_invalid" and "calls_per_minute" in str(error)
    # The frames hold the platform's own connection record, into which the value was pasted; the
    # error, its chain and its rendering must not.
    assert error.__context__ is None and error.__cause__ is None
    _assert_clean("".join(traceback.format_exception(error)))
    bench.connections.change(credential_ref=TOKEN)
    error = _refused(bench)
    assert error.code == "sfx.connection.not_a_secret_reference"
    assert error.__context__ is None
    _assert_clean("".join(traceback.format_exception(error)))


@pytest.mark.parametrize(
    "body", [b"not json", b"[" * 100_000, b'{"records": 1}', b'{"x": NaN'], ids=["text", "deep", "shape", "cut"]
)
def test_a_malformed_answer_is_refused(bench: Bench, body: bytes) -> None:
    bench.system.read_body = body
    assert _refused(bench).code == "sfx.connector.answer_malformed"


def test_a_page_that_echoes_the_credential_in_a_wrong_shape_leaves_no_trace(bench: Bench) -> None:
    bench.system.read_body = f'{{"records": "{TOKEN}"}}'.encode()
    error = _refused(bench)
    assert error.code == "sfx.connector.answer_malformed"
    _assert_clean(_everything(error))


def test_an_oversized_answer_is_refused(bench: Bench) -> None:
    bench.system.read_body = b" " * (6 * 1024 * 1024)
    assert _refused(bench).code == "sfx.connector.answer_too_large"


def test_a_redirect_is_not_followed(bench: Bench) -> None:
    other = System()
    with serving(other) as port:
        bench.system.read_status = 302
        bench.system.extra_headers["Location"] = f"http://127.0.0.1:{port}/api/orders"
        assert _refused(bench).code == "sfx.connector.redirect_refused"
    assert other.requests == []


@pytest.mark.parametrize(
    ("asked", "code"),
    [
        ({"operation_ids": ("update_order",)}, "sfx.connection.not_a_read_operation"),
        ({"operation_ids": ("unknown",)}, "sfx.connection.not_a_read_operation"),
        ({"operation_ids": ("read_invoices",)}, "sfx.connection.no_provider"),
        ({"system_id": "crm"}, "sfx.connection.unknown_system"),
        ({"data_origin": "CUSTOMER"}, "sfx.connection.decision_missing"),
    ],
)
def test_only_read_operations_of_the_inventory_are_served_and_customer_data_needs_decisions(
    bench: Bench, asked: dict[str, object], code: str
) -> None:
    assert _refused(bench, bench.platform(), **asked).code == code
    assert bench.system.requests == []


def test_customer_data_with_both_signed_decisions_is_recorded(bench: Bench) -> None:
    decisions = tuple(
        {"decision_id": item, "reference": f"od/{item}", "signed_by": "operator"} for item in ("OD-P-01", "OD-P-03")
    )
    record = bench.open(data_origin="CUSTOMER", decisions=decisions).qualification
    assert record.data_origin == "CUSTOMER" and len(record.decisions) == 2


class _Connected:
    """The S9-06 run of one read fault against a connection qualified on a healthy system."""

    def __init__(self, bench: Bench, fault: FaultKind | None) -> None:
        bench.system.pages = PagedSystem(None)
        bench.system.token = TOKEN
        bench.system.release.clear()
        self.session = bench.open()
        bench.system.pages = PagedSystem(fault)
        self.bench = bench
        self.breaker = ReadRun(None).breaker
        self.start = len(bench.system.requests)

    async def attempt(self) -> str:
        try:
            read_all(self.session, _EXPECTATION, self.breaker)
        except ConnectorError as exc:
            return exc.code
        return "ok"

    def system_calls(self) -> int:
        return len(self.bench.system.requests) - self.start


class _ConnectedSubject:
    integration_id = "erp-read-only"
    sides: tuple[Side, ...] = ("read",)
    declared: Mapping[tuple[Side, FaultKind], str] = {
        ("read", FaultKind.TIMEOUT): "sfx.connector.timeout",
        ("read", FaultKind.ERROR_STORM): "sfx.integration.error_storm",
        ("read", FaultKind.DUPLICATE): "sfx.integration.duplicate_record",
        ("read", FaultKind.SCHEMA_CHANGE): "sfx.integration.schema_changed",
        ("read", FaultKind.API_CHANGE): "sfx.integration.api_changed",
        ("read", FaultKind.PARTIAL_PAGE): "sfx.integration.partial_result",
        ("read", FaultKind.EXPIRED_CREDENTIAL): "sfx.connector.credential_refused",
        ("read", FaultKind.SILENT_LOSS): "sfx.integration.partial_result",
    }

    def __init__(self, bench: Bench) -> None:
        self.bench = bench

    def start(self, side: Side, fault: FaultKind | None) -> ControlledRun:
        return _Connected(self.bench, fault)


async def test_the_failure_suite_passes_on_this_connection(bench: Bench, tmp_path: Path) -> None:
    bench.timeout = 0.3
    # The suite requires one integration with read and write; the reference one of S9-06 supplies it.
    result = await run_failure_suite((_ConnectedSubject(bench), Subject(tmp_path)))
    mine = [case for case in result.cases if case.integration_id == "erp-read-only"]
    assert [case for case in mine if not case.passed] == []
    assert {case.fault for case in mine} == {None, *FAULTS["read"]}
    assert result.passed and result.problems == ()
