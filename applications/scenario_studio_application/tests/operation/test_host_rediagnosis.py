# © Artur Czarnecki. All rights reserved.

"""The composed host starts a repeated diagnosis on the event start of its own worker, once."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from agents.scenario_factory import contracts as c
from agents.scenario_factory.persistence import sfx_artifact_id
from agents.scenario_factory.persistence.scope import OPPORTUNITY_SIGHTING_KIND, VALUE_REPORT_KIND
from agents.scenario_factory.services.layer import SfxServiceLayer
from agents.scenario_factory.tests.blueprint.support import APPROVER
from agents.scenario_factory.tests.parity.samples import encode
from agents.scenario_factory.tests.persistence.support import SCENARIO, SCOPE

from scenario_studio_application.host import factory
from scenario_studio_application.host.factory import create_scenario_studio_application
from scenario_studio_application.tests.operation.test_lab_hosting import (
    _DEPLOYMENT,
    Installation,
    Seen,
    _artifacts,
    _machine,
    _publish,
    _serve,
    _with_ports,
    installed,
    outside,
)
from scenario_studio_application.tests.parity.doors import DOORS
from scenario_studio_application.tests.support import FakeIdentityProvider, principal

pytestmark = pytest.mark.unit

__all__ = ["_machine", "installed", "outside"]

_RECORDED = "scenario studio LAB run recorded"


class _AfterRuns:
    """Holds once ``runs`` cases were recorded and a later worker cycle has ended."""

    def __init__(self, caplog: pytest.LogCaptureFixture, runs: int) -> None:
        self._caplog, self._runs = caplog, runs
        self._recorded_at: datetime | None = None

    def __call__(self, app: Any, seen: Seen) -> bool:
        worker = app.state.scenario_studio_worker
        assert worker.fault is None
        if self._caplog.text.count(_RECORDED) < self._runs:
            return False
        self._recorded_at = self._recorded_at or datetime.now(UTC)
        return worker.last_cycle_at is not None and worker.last_cycle_at > self._recorded_at


def _measured_effect(installation: Installation) -> c.ScenarioValueReport:
    def publish(ports: Any, _documents: Any) -> c.ScenarioValueReport:
        return _publish(
            ports.records,
            c.ScenarioValueReport,
            sfx_artifact_id(SCENARIO, VALUE_REPORT_KIND, "measured"),
            basis="MEASURED",
            created_at=(datetime.now(UTC) + timedelta(seconds=1)).isoformat(),
        )

    return _with_ports(installation.data, None, publish)


def test_a_request_starts_one_diagnosis_and_a_repeat_starts_no_second(
    installed: Installation, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    layers: list[SfxServiceLayer] = []
    build = factory.build_service_layer

    def kept(ports: Any) -> SfxServiceLayer:
        layers.append(build(ports))
        return layers[-1]

    monkeypatch.setattr(factory, "build_service_layer", kept)
    caplog.set_level(logging.INFO)
    _serve(installed.settings(), _AfterRuns(caplog, 1))
    assert len(_artifacts(installed, OPPORTUNITY_SIGHTING_KIND)) == 1
    value = _measured_effect(installed)
    body = encode(
        {
            "workspace_id": SCOPE.workspace_id,
            "effect_ref": value.artifact_ref().model_dump(mode="json"),
            "effect_scenario_id": SCENARIO,
            "diagnosis_scenario_id": SCENARIO,
            "deployment_id": _DEPLOYMENT,
        }
    )
    answers: list[dict[str, Any]] = []

    def request() -> None:
        who = principal(tenant_id=SCOPE.tenant_id, user_id=APPROVER)
        answers.append(DOORS["STUDIO"](layers[-1], "sfx.request_rediagnosis", body, who, workspace=SCOPE.workspace_id))
        assert "record" in answers[-1], answers[-1]

    caplog.clear()
    repeated = _AfterRuns(caplog, 1)
    after_repeat: list[datetime] = []

    def twice(app: Any, seen: Seen) -> bool:
        if not answers:
            request()
        if not repeated(app, seen):
            return False
        if not after_repeat:
            request()
            after_repeat.append(datetime.now(UTC))
        # Two whole intervals after the repeat, so a second job would have run.
        last = app.state.scenario_studio_worker.last_cycle_at
        return last > after_repeat[0] + timedelta(seconds=2)

    _serve(installed.settings(), twice)

    assert answers[0]["record"] == answers[1]["record"]
    assert caplog.text.count(_RECORDED) == 1
    assert len(_artifacts(installed, "sandbox-run")) == 2


def test_a_host_that_runs_no_worker_leaves_the_repeated_diagnosis_unbound(
    installed: Installation, monkeypatch: pytest.MonkeyPatch
) -> None:
    bound: list[Any] = []
    monkeypatch.setattr(factory, "build_service_layer", bound.append)
    monkeypatch.setattr(factory, "register_sfx_routes", lambda *_args, **_kwargs: None)

    create_scenario_studio_application(
        settings=installed.settings(schedule_workspaces=frozenset()), identity_provider=FakeIdentityProvider()
    )

    (ports,) = bound
    assert ports.rediagnosis_starter is None


def test_the_host_binds_deploying_exactly_where_it_composes_a_worker(
    installed: Installation, monkeypatch: pytest.MonkeyPatch
) -> None:
    bound: list[Any] = []
    monkeypatch.setattr(factory, "build_service_layer", bound.append)
    monkeypatch.setattr(factory, "register_sfx_routes", lambda *_args, **_kwargs: None)

    for workspaces in (frozenset({SCOPE.workspace_id}), frozenset()):
        create_scenario_studio_application(
            settings=installed.settings(schedule_workspaces=workspaces), identity_provider=FakeIdentityProvider()
        )

    hosted, idle = bound
    assert hosted.deployments is not None and idle.deployments is None
