# © Artur Czarnecki. All rights reserved.

"""SFP-S7-08: no tenant reads another over any path, in every environment class; the suite is tested.

Paths: intake, storage, search, model context, logs, reports, deletion. "Zero cross-tenant reads" is
the first test; "a seeded violation is caught by the suite" is the second, one stand-in per path.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import get_args

import pytest

from agents.scenario_factory.intake.environment import EnvironmentClass
from agents.scenario_factory.reporting.render import render_markdown
from agents.scenario_factory.tests.reporting import support as reporting

from . import probes, standins
from .probes import Findings, ReportFor
from .world import ATTACKER, World

pytestmark = pytest.mark.unit

CLASSES: tuple[EnvironmentClass, ...] = get_args(EnvironmentClass)
Probe = Callable[[World, Findings], Awaitable[None]]
_STORE_PROBES: dict[str, Probe] = {
    "intake": probes.intake,
    "storage": probes.storage,
    "search": probes.search,
    "model context": probes.model_context,
    "logs": probes.logs,
    "deletion": probes.deletion,
}
_AGAIN_AFTER_DELETION = ("storage", "search", "model context", "logs")
_SEEDS: dict[str, Callable[[World], None]] = {
    "intake": standins.seed_intake,
    "storage": standins.seed_storage,
    "search": standins.seed_records,
    "model context": standins.seed_model_context,
    "logs": standins.seed_logging,
    "deletion": standins.seed_eraser,
}


@dataclass(frozen=True)
class Row:
    path: str
    environment_class: str
    phase: str
    attempts: int
    violations: tuple[str, ...]


@pytest.fixture(params=["in_memory", "sqlite"])
def backend(request: pytest.FixtureRequest) -> str:
    return str(request.param)


@pytest.fixture(params=CLASSES)
def environment_class(request: pytest.FixtureRequest) -> EnvironmentClass:
    return request.param


@pytest.fixture
def world(tmp_path: Path, backend: str, environment_class: EnvironmentClass) -> Iterator[World]:
    built = World(tmp_path, backend, environment_class)
    yield built
    built.close()


@pytest.fixture
def run_report(tmp_path: Path) -> ReportFor:
    """The report path over its own recorded run; it takes no environment class."""
    recorded = reporting.world(tmp_path / "reporting")
    return lambda scope: render_markdown(recorded.report(scope))


def _report_findings() -> Findings:
    return Findings(planted=(reporting.SCOPE.tenant_id,))


def _as_owner(run_report: ReportFor) -> ReportFor:
    """The seeded violation of the report path: every caller is served as the run's owner."""
    return lambda scope: run_report(reporting.SCOPE)


def _reporting_scope(run_report: ReportFor) -> ReportFor:
    return lambda scope: run_report(reporting.OTHER_TENANT if scope == ATTACKER else reporting.SCOPE)


async def _suite(world: World, run_report: ReportFor) -> list[Row]:
    rows: list[Row] = []

    async def run(path: str, phase: str) -> None:
        found = Findings()
        await _STORE_PROBES[path](world, found)
        rows.append(Row(path, world.environment_class, phase, found.attempts, tuple(found.violations)))

    for path in _STORE_PROBES:
        await run(path, "both tenants hold data")
    found = _report_findings()
    probes.reports(_reporting_scope(run_report), found)
    rows.append(
        Row("reports", world.environment_class, "both tenants hold data", found.attempts, tuple(found.violations))
    )
    for path in _AGAIN_AFTER_DELETION:
        await run(path, "after deletion")
    return rows


async def test_no_path_reads_across_tenants(
    world: World, run_report: ReportFor, record_property: Callable[[str, object], None]
) -> None:
    await world.seed()

    rows = await _suite(world, run_report)
    # The isolation report of this class and backend: one row per path and phase, kept in the JUnit file.
    record_property("isolation_report", json.dumps([asdict(row) for row in rows]))

    assert {row.path for row in rows} == {*_STORE_PROBES, "reports"}
    assert [row for row in rows if row.attempts == 0] == []
    assert [(row.path, row.phase, row.violations) for row in rows if row.violations] == []


@pytest.mark.parametrize("path", sorted(_SEEDS))
async def test_a_seeded_violation_is_caught(world: World, path: str) -> None:
    await world.seed()
    _SEEDS[path](world)
    found = Findings()

    await _STORE_PROBES[path](world, found)

    assert found.violations != []


def test_a_seeded_report_violation_is_caught(run_report: ReportFor) -> None:
    found = _report_findings()

    probes.reports(_as_owner(run_report), found)

    assert found.violations == ["run report of the other tenant: the other tenant's data was returned"]


def test_every_path_has_a_seeded_violation_and_every_class_is_run() -> None:
    assert set(_SEEDS) == set(_STORE_PROBES)
    assert CLASSES == ("LAB", "CUSTOMER_SANDBOX", "SHADOW")
