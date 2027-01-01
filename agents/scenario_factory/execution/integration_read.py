# © Artur Czarnecki. All rights reserved.

"""Paged read of a customer system that fails loudly on every declared failure (SFP-S9-06).

Nothing is retried here. A read returns every record the system says it has, in the agreed
API and schema version, or a coded failure; a partial result is never returned.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from intergrax.integrations.contracts.base import IntegrationDependencyError
from intergrax.integrations.registry.circuit_breakers import IntegrationCircuitBreakerPort

from .write_ports import ConnectorError

_MAX_PAGES = 10_000


@dataclass(frozen=True, slots=True)
class ReadRecord:
    record_id: str
    field_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ReadPage:
    records: tuple[ReadRecord, ...]
    api_version: str
    schema_version: str
    total: int
    next_cursor: str | None = None


@dataclass(frozen=True, slots=True)
class ReadExpectation:
    """What was agreed when the integration was qualified."""

    api_version: str
    schema_version: str
    field_names: frozenset[str]


class ReadConnector(Protocol):
    def read_page(self, cursor: str | None) -> ReadPage:
        """One page; ``ConnectorError`` with a stable code when the system does not answer it."""
        ...


class IntegrationReadFailure(ConnectorError):
    """The read as a whole is refused; no record of it may be used."""


def _check_page(page: ReadPage, expectation: ReadExpectation, total: int, seen: set[str]) -> None:
    if page.api_version != expectation.api_version:
        raise IntegrationReadFailure("sfx.integration.api_changed", "the system answers with another API version")
    if page.schema_version != expectation.schema_version:
        raise IntegrationReadFailure("sfx.integration.schema_changed", "the system reports another schema version")
    if page.total != total:
        raise IntegrationReadFailure("sfx.integration.partial_result", "the total changed while reading")
    for record in page.records:
        if frozenset(record.field_names) != expectation.field_names:
            raise IntegrationReadFailure("sfx.integration.schema_changed", "a record has other fields than agreed")
        if record.record_id in seen:
            raise IntegrationReadFailure("sfx.integration.duplicate_record", "one record was delivered twice")
        seen.add(record.record_id)


def read_all(
    connector: ReadConnector, expectation: ReadExpectation, breaker: IntegrationCircuitBreakerPort
) -> tuple[ReadRecord, ...]:
    """Every record; the platform circuit breaker stops calling a system that keeps failing."""
    records: list[ReadRecord] = []
    seen: set[str] = set()
    cursors: set[str] = set()
    cursor: str | None = None
    total: int | None = None
    for _ in range(_MAX_PAGES):
        try:
            page = breaker.call(lambda: connector.read_page(cursor))
        except IntegrationDependencyError as exc:
            cause = exc.__cause__
            if cause is None:
                raise IntegrationReadFailure(
                    "sfx.integration.error_storm", "too many failures; the system is not called for a while"
                ) from exc
            code = cause.code if isinstance(cause, ConnectorError) else "sfx.integration.call_failed"
            raise IntegrationReadFailure(code, "the system did not answer the page") from exc
        total = page.total if total is None else total
        _check_page(page, expectation, total, seen)
        records.extend(page.records)
        cursor = page.next_cursor
        if cursor is None:
            if len(records) != total:
                raise IntegrationReadFailure(
                    "sfx.integration.partial_result", f"{len(records)} of {total} records arrived"
                )
            return tuple(records)
        if cursor in cursors:
            raise IntegrationReadFailure("sfx.integration.partial_result", "the system repeats a page cursor")
        cursors.add(cursor)
    raise IntegrationReadFailure("sfx.integration.partial_result", "the page limit was reached")
