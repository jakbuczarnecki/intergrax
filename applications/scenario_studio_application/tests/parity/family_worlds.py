"""PC-4 worlds of the catalog family doors: a listed package, family assets and an approved copy."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import pytest
from agents.scenario_factory import contracts as c
from agents.scenario_factory.tests.blueprint.support import Harness
from agents.scenario_factory.tests.catalog import support as catalog
from agents.scenario_factory.tests.catalog import test_instantiation as family
from agents.scenario_factory.tests.catalog.test_catalog import list_ref1

COPY_USES = (("RULE_PACK", "amount_rules", family.RULES),)


def seeded(monkeypatch: pytest.MonkeyPatch) -> catalog.World:
    """The second scenario's approval service has authority in its own work item."""
    monkeypatch.setattr(catalog, "Harness", lambda: Harness(work_item=family.COPY_WORK_ITEM))
    case = catalog.World()
    monkeypatch.undo()
    list_ref1(case, case.chain())
    family.family(case)
    return case


def instantiate_command(case: catalog.World) -> dict[str, Any]:
    order = family.order(case)
    return {
        "workspace_id": catalog.SCOPE.workspace_id,
        "scenario_id": family.COPY,
        "family_id": order.family_id,
        "customer_ref": order.customer_ref,
        "package_id": order.package_id,
        "package_version": order.package_version,
        "work_item_id": family.COPY_WORK_ITEM,
    }


def measure_command(case: catalog.World) -> dict[str, Any]:
    """Puts and approves the blueprint of the copy; the copy must have been instantiated."""
    blueprint = family.blueprint_of_copy(case, "REUSE_AS_IS", "NEW_REQUIRED")
    approval: c.ScenarioApprovalRef = family.approve(case, blueprint)
    uses = [
        {"asset_kind": kind, "asset_id": asset_id, "content_base64": base64.b64encode(content).decode("ascii")}
        for kind, asset_id, content in COPY_USES
    ]
    return {
        "workspace_id": catalog.SCOPE.workspace_id,
        "scenario_id": family.COPY,
        "blueprint_ref": blueprint.artifact_ref().model_dump(mode="json"),
        "approval": approval.model_dump(mode="json"),
        "uses": uses,
    }


def build(operation_id: str, world: Any) -> Any:
    """``world`` builds a parity world from the ports, the prerequisites and the stored objects."""

    def make(_: Path, _door: str) -> Any:
        with pytest.MonkeyPatch.context() as monkeypatch:
            case = seeded(monkeypatch)

        def prepare(invoke: Any, _: str) -> dict[str, Any]:
            if operation_id == "sfx.family_instantiate":
                return instantiate_command(case)
            invoke("sfx.family_instantiate", instantiate_command(case))
            command = measure_command(case)
            if operation_id == "sfx.family_reuse_measure":
                return command
            invoke("sfx.family_reuse_measure", command)
            return {"workspace_id": catalog.SCOPE.workspace_id, "scenario_id": family.COPY}

        ports = {"records": case.records, "approvals": case.harness.service, "clock": lambda: catalog.later(6)}
        return world(catalog.SCOPE, ports, prepare, case.content.objects)

    return make
