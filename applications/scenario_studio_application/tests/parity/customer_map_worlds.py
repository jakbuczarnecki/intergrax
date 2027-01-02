# © Artur Czarnecki. All rights reserved.

"""The PC-4 worlds of the customer map, repeated diagnosis and next step operations."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from agents.scenario_factory import contracts as c
from agents.scenario_factory.services import customer_map_doors
from agents.scenario_factory.services.discovery_records import StoredDiscoveryRecords
from agents.scenario_factory.tests.customer_map.support import CONTENT, NEWER
from agents.scenario_factory.tests.customer_map.test_rediagnosis import (
    Diagnosing,
    drain,
    effect,
    first_diagnosis,
)
from agents.scenario_factory.tests.deployment.support import DEPLOYMENT, PERSON, plan
from agents.scenario_factory.tests.deployment.support import World as DeploymentWorld
from agents.scenario_factory.tests.discovery import finding_support as found
from agents.scenario_factory.tests.persistence.support import SCENARIO, SCOPE, Platform, at, open_scenario
from agents.scenario_factory.tests.portfolio.test_portfolio import rights
from agents.scenario_factory.tests.register.support import World as RegisterWorld
from agents.scenario_factory.tests.scheduling.support import schedule, starter

_WORKSPACE = {"workspace_id": SCOPE.workspace_id}
APPROVER = "user-approver"

Invoke = Callable[[str, dict[str, Any]], dict[str, Any]]


class Parts:
    """The stored records and services of one run, and the input of each operation."""

    def __init__(self, root: Path) -> None:
        self._platform = Platform("sqlite", root)
        backend = self._platform.open()
        open_scenario(backend.records)
        self.world = DeploymentWorld(root, backend)
        start = plan(event_types=("effect.measured", "invoice.received"))
        self.world.service.deploy(SCOPE, self.world.order(start=start), deployed_by=PERSON)
        schedule(self.world)
        self.register = RegisterWorld(root / "register")
        self.runner = Diagnosing(self.world)
        self._patch = pytest.MonkeyPatch()
        # The synthetic exports of these runs are not released intake sources.
        self._patch.setattr(customer_map_doors, "ReleasedFixtures", lambda *_: found.Fixtures(dict(CONTENT)))

    @property
    def records(self) -> Any:
        return self.world.backend.records

    def ports(self) -> dict[str, Any]:
        return {
            "records": self.records,
            "discovery_records": StoredDiscoveryRecords(self.records),
            "approvals": rights(),
            "content_store": object(),
            "connections": self.register.connections,
            "integration_approvals": self.register.approvals,
            "suspensions": self.world.board,
            "rediagnosis_starter": starter(self.world),
            "clock": lambda: at(40),
        }

    def close(self) -> None:
        self._patch.undo()
        self.register.close()
        self._platform.close()

    def diagnosed(self) -> c.ScenarioValueReport:
        first_diagnosis(self.world, self.runner)
        return effect(self.world)


def _effect_of(value: c.ScenarioValueReport) -> dict[str, Any]:
    return {
        **_WORKSPACE,
        "effect_ref": value.artifact_ref().model_dump(mode="json"),
        "diagnosis_scenario_id": SCENARIO,
    }


def _request_of(value: c.ScenarioValueReport) -> dict[str, Any]:
    return {**_effect_of(value), "effect_scenario_id": SCENARIO, "deployment_id": DEPLOYMENT}


def _read(parts: Parts, _: Invoke) -> dict[str, Any]:
    parts.diagnosed()
    return dict(_WORKSPACE)


def _request(parts: Parts, _: Invoke) -> dict[str, Any]:
    return _request_of(parts.diagnosed())


def _compare(parts: Parts, invoke: Invoke) -> dict[str, Any]:
    value = parts.diagnosed()
    invoke("sfx.request_rediagnosis", _request_of(value))
    parts.runner.sources, parts.runner.amounts, parts.runner.minute = ("erp-2", "bank"), NEWER, 30
    drain(parts.world, parts.runner)
    return _effect_of(value)


def _history(parts: Parts, invoke: Invoke) -> dict[str, Any]:
    command = _compare(parts, invoke)
    invoke("sfx.compare_rediagnosis", command)
    return command


def _choose(parts: Parts, invoke: Invoke) -> dict[str, Any]:
    parts.diagnosed()
    listed = invoke("sfx.list_next_steps", dict(_WORKSPACE))["record"]
    return {
        **_WORKSPACE,
        "proposal_digest": listed["proposal_digest"],
        "opportunity_id": listed["candidates"][0]["opportunity_id"],
        "reason": "build this next",
    }


PREPARED: dict[str, Callable[[Parts, Invoke], dict[str, Any]]] = {
    "sfx.read_customer_map": _read,
    "sfx.request_rediagnosis": _request,
    "sfx.compare_rediagnosis": _compare,
    "sfx.read_rediagnosis": _history,
    "sfx.list_next_steps": _read,
    "sfx.choose_next_step": _choose,
}
