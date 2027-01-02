# © Artur Czarnecki. All rights reserved.

"""SFP-S13-05: live and ready differ; ready names what is missing, without paths or values."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from scenario_studio_application.host.factory import create_scenario_studio_application
from scenario_studio_application.host.settings import ScenarioStudioApplicationSettings
from scenario_studio_application.operation.health import Readiness
from scenario_studio_application.operation.worker import CycleReport, SupervisedLoop, WorkerState
from scenario_studio_application.tests.support import FakeIdentityProvider

pytestmark = pytest.mark.unit

_COMPONENTS = ["storage", "model", "sandbox", "scanner", "worker"]


def test_a_host_with_nothing_bound_is_live_and_names_what_is_missing(tmp_path: Path) -> None:
    settings = ScenarioStudioApplicationSettings(include_mcp=False, host_tenant_id="tenant-a")
    app = create_scenario_studio_application(settings=settings, identity_provider=FakeIdentityProvider())

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/live").status_code == 200
        answer = client.get("/ready")

    assert answer.status_code == 503
    missing = {item["component"] for item in answer.json()["missing"]}
    assert {"storage", "sandbox", "scanner", "worker"} <= missing


class Idle:
    def cycle(self, stopping: object) -> CycleReport:
        return CycleReport()


@pytest.fixture
def complete(tmp_path: Path) -> Iterator[Readiness]:
    loop = SupervisedLoop(Idle(), interval_seconds=0.01, state=WorkerState())  # type: ignore[arg-type]
    loop.start()
    yield Readiness(
        data_dir=str(tmp_path),
        records_bound=True,
        jobs_probe=lambda: None,
        model_bound=True,
        sandbox_probe=lambda: None,
        scanner_bound=True,
        worker=WorkerState(),
        loop=loop,
    )
    loop.stop()


def names(readiness: Readiness) -> list[str]:
    return [item["component"] for item in readiness.missing()]


def test_a_complete_host_misses_nothing(complete: Readiness) -> None:
    assert names(complete) == []


def test_each_missing_part_is_named(complete: Readiness, tmp_path: Path) -> None:
    empty = replace(
        complete,
        data_dir=str(tmp_path / "gone"),
        model_bound=False,
        sandbox_probe=None,
        scanner_bound=False,
        loop=None,
    )

    assert names(empty) == _COMPONENTS


def test_a_failing_probe_is_named_by_its_class_only(complete: Readiness, tmp_path: Path) -> None:
    def broken() -> object:
        raise ConnectionError(f"password=hunter2 at {tmp_path}")

    readiness = replace(complete, jobs_probe=broken, sandbox_probe=broken)

    assert names(readiness) == ["storage", "sandbox"]
    text = str(readiness.missing())
    assert "ConnectionError" in text and "hunter2" not in text and str(tmp_path) not in text


def test_a_worker_whose_cycle_failed_or_stopped_is_not_ready(complete: Readiness) -> None:
    assert names(replace(complete, worker=WorkerState(fault="OSError"))) == ["worker"]

    assert complete.loop is not None and complete.loop.stop()

    assert names(complete) == ["worker"]
