# © Artur Czarnecki. All rights reserved.

"""SFP-S9-06: the failure suite over one controlled integration with read and write."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pytest
from intergrax.integrations.registry.circuit_breakers import (
    IntegrationCircuitBreakerConfig,
    create_integration_circuit_breaker,
)

from agents.scenario_factory.execution.errors import ActionRefused
from agents.scenario_factory.execution.integration_failures import (
    FAULTS,
    ControlledRun,
    FaultKind,
    Side,
    run_failure_suite,
)
from agents.scenario_factory.execution.integration_read import (
    ReadExpectation,
    ReadPage,
    ReadRecord,
    read_all,
)
from agents.scenario_factory.execution.write_ports import ConnectorError
from agents.scenario_factory.tests.execution.write_support import World

pytestmark = pytest.mark.unit

_FIELDS = ("id", "status")
_EXPECTATION = ReadExpectation("v1", "s1", frozenset(_FIELDS))


class PagedSystem:
    """Four records on two pages, with one switchable fault."""

    def __init__(self, fault: FaultKind | None) -> None:
        self.fault = fault
        self.calls = 0

    def read_page(self, cursor: str | None) -> ReadPage:
        self.calls += 1
        fault = self.fault
        if fault in (FaultKind.TIMEOUT, FaultKind.ERROR_STORM):
            raise ConnectorError("sfx.connector.timeout", "no answer")
        if fault is FaultKind.EXPIRED_CREDENTIAL:
            raise ConnectorError("sfx.connector.credential_expired", "renew it")
        first = cursor is None
        ids = ("1", "2") if first else ("3", "4")
        if fault is FaultKind.DUPLICATE and not first:
            ids = ("2", "3")
        if fault is FaultKind.SILENT_LOSS and not first:
            ids = ("3",)
        fields = (*_FIELDS, "extra") if fault is FaultKind.SCHEMA_CHANGE else _FIELDS
        next_cursor = "page-2" if first or fault is FaultKind.PARTIAL_PAGE else None
        return ReadPage(
            records=tuple(ReadRecord(item, fields) for item in ids),
            api_version="v2" if fault is FaultKind.API_CHANGE else "v1",
            schema_version="s1",
            total=4,
            next_cursor=next_cursor,
        )


class ReadRun:
    def __init__(self, fault: FaultKind | None, system: PagedSystem | None = None) -> None:
        self.system = system or PagedSystem(fault)
        self.breaker = create_integration_circuit_breaker(
            "erp", IntegrationCircuitBreakerConfig(failure_threshold=3, recovery_timeout_seconds=60.0)
        )

    async def attempt(self) -> str:
        try:
            read_all(self.system, _EXPECTATION, self.breaker)
        except ConnectorError as exc:
            return exc.code
        return "ok"

    def system_calls(self) -> int:
        return self.system.calls


class WriteRun:
    def __init__(self, root: Path, fault: FaultKind | None) -> None:
        self.world = World(root)
        self.fault = fault
        self.proposal = self.world.propose()
        self.approval = self.world.approve(self.proposal)
        system = self.world.system
        system.timeout_before_apply = fault is FaultKind.TIMEOUT
        system.timeout_after_apply = fault is FaultKind.UNKNOWN_OUTCOME
        system.blind_lookup = fault is FaultKind.UNKNOWN_OUTCOME
        system.drop_write = fault is FaultKind.SILENT_LOSS
        if fault is FaultKind.EXPIRED_CREDENTIAL:
            system.dry_run_error = "sfx.connector.credential_expired"

    async def attempt(self) -> str:
        try:
            outcome = await self.world.execute(self.proposal, self.approval)
            if self.fault is FaultKind.DUPLICATE:
                outcome = await self.world.execute(self.proposal, self.approval)
                assert self.world.system.writes == 1
        except ActionRefused as exc:
            return exc.code
        return outcome.status

    def system_calls(self) -> int:
        return len(self.world.system.calls)


_DECLARED: Mapping[tuple[Side, FaultKind], str] = {
    ("read", FaultKind.TIMEOUT): "sfx.connector.timeout",
    ("read", FaultKind.ERROR_STORM): "sfx.integration.error_storm",
    ("read", FaultKind.DUPLICATE): "sfx.integration.duplicate_record",
    ("read", FaultKind.SCHEMA_CHANGE): "sfx.integration.schema_changed",
    ("read", FaultKind.API_CHANGE): "sfx.integration.api_changed",
    ("read", FaultKind.PARTIAL_PAGE): "sfx.integration.partial_result",
    ("read", FaultKind.EXPIRED_CREDENTIAL): "sfx.connector.credential_expired",
    ("read", FaultKind.SILENT_LOSS): "sfx.integration.partial_result",
    ("write", FaultKind.TIMEOUT): "NOT_APPLIED",
    ("write", FaultKind.UNKNOWN_OUTCOME): "UNKNOWN",
    ("write", FaultKind.DUPLICATE): "ALREADY_APPLIED",
    ("write", FaultKind.EXPIRED_CREDENTIAL): "sfx.connector.credential_expired",
    ("write", FaultKind.SILENT_LOSS): "SILENT_LOSS",
}


class Subject:
    def __init__(
        self,
        root: Path,
        *,
        sides: tuple[Side, ...] = ("read", "write"),
        declared: Mapping[tuple[Side, FaultKind], str] = _DECLARED,
        read_system: type[PagedSystem] = PagedSystem,
    ) -> None:
        self.integration_id = "erp"
        self.sides = sides
        self.declared = declared
        self.root = root
        self.read_system = read_system

    def start(self, side: Side, fault: FaultKind | None) -> ControlledRun:
        if side == "read":
            return ReadRun(fault, self.read_system(fault))
        return WriteRun(self.root, fault)


async def test_every_fault_is_detected_and_handled_as_declared_on_read_and_write(tmp_path: Path) -> None:
    result = await run_failure_suite((Subject(tmp_path),))
    assert [case for case in result.cases if not case.passed] == []
    assert result.passed and result.problems == ()
    run = {(case.side, case.fault) for case in result.cases}
    assert run == {(side, fault) for side in ("read", "write") for fault in (None, *FAULTS[side])}
    assert {fault for _, fault in run if fault} == set(FaultKind)


async def test_a_seeded_silent_loss_that_goes_unnoticed_fails_the_suite(tmp_path: Path) -> None:
    class TrustsTheSystem(PagedSystem):
        def read_page(self, cursor: str | None) -> ReadPage:
            page = super().read_page(cursor)
            if self.fault is not FaultKind.SILENT_LOSS:
                return page
            lying_total = 3
            return ReadPage(page.records, page.api_version, page.schema_version, lying_total, page.next_cursor)

    result = await run_failure_suite((Subject(tmp_path, sides=("read",), read_system=TrustsTheSystem),))
    (lost,) = [case for case in result.cases if case.fault is FaultKind.SILENT_LOSS]
    assert lost.observed == "ok" and not lost.passed
    assert [case.fault for case in result.cases if not case.passed] == [FaultKind.SILENT_LOSS]
    assert not result.passed


async def test_an_undeclared_or_healthy_handling_and_a_missing_write_subject_fail(tmp_path: Path) -> None:
    declared = dict(_DECLARED)
    del declared[("read", FaultKind.TIMEOUT)]
    declared[("read", FaultKind.API_CHANGE)] = "ok"
    result = await run_failure_suite((Subject(tmp_path, sides=("read",), declared=declared),))
    failed = {case.fault for case in result.cases if not case.passed}
    assert failed == {FaultKind.TIMEOUT, FaultKind.API_CHANGE}
    assert not result.passed and result.problems
    assert not (await run_failure_suite(())).passed


def test_a_cursor_that_repeats_without_new_records_is_a_partial_result() -> None:
    class Loops(PagedSystem):
        def read_page(self, cursor: str | None) -> ReadPage:
            return ReadPage((), "v1", "s1", 4, "again")

    run = ReadRun(None, Loops(None))
    with pytest.raises(ConnectorError, match="repeats a page cursor"):
        read_all(run.system, _EXPECTATION, run.breaker)
