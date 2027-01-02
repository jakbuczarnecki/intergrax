# © Artur Czarnecki. All rights reserved.

"""PC-4 worlds of the portfolio, proposal, measurement, scheduling and monitoring doors (SFP-S13-01)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from agents.scenario_factory.deployment import IncidentService, incident
from agents.scenario_factory.persistence import SfxArtifactStore, sfx_artifact_id
from agents.scenario_factory.persistence.scope import PROPOSAL_PACKAGE_KIND
from agents.scenario_factory.proposal import ProposalApprovalService, ProposalPackage
from agents.scenario_factory.services import SfxRequestContext
from agents.scenario_factory.services.decisions import PlatformApprovalDecisions
from agents.scenario_factory.services.discovery_records import StoredDiscoveryRecords
from agents.scenario_factory.tests.blueprint.support import NOW, Harness
from agents.scenario_factory.tests.deployment.support import DEPLOYMENT, PERSON
from agents.scenario_factory.tests.deployment.support import World as DeploymentWorld
from agents.scenario_factory.tests.discovery.finding_support import RUN_ID, build_world
from agents.scenario_factory.tests.measurement.support import terms
from agents.scenario_factory.tests.measurement.test_sfx_measurement_plan import AUTHOR as PLAN_AUTHOR
from agents.scenario_factory.tests.measurement.test_sfx_measurement_plan import SCENARIO as PLAN_SCENARIO
from agents.scenario_factory.tests.measurement.test_sfx_measurement_plan import SCOPE as PLAN_SCOPE
from agents.scenario_factory.tests.measurement.test_sfx_measurement_plan import WORK_ITEM as PLAN_WORK_ITEM
from agents.scenario_factory.tests.measurement.test_sfx_measurement_plan import World as PlanWorld
from agents.scenario_factory.tests.parity.samples import encode, sample
from agents.scenario_factory.tests.persistence.support import SCENARIO, SCOPE, WORK_ITEM, Platform, at, open_scenario
from agents.scenario_factory.tests.persistence.support import SCENARIO as DEPLOYED_SCENARIO
from agents.scenario_factory.tests.persistence.support import SCOPE as DEPLOYED_SCOPE
from agents.scenario_factory.tests.portfolio.test_portfolio import rights, run_and_admit
from agents.scenario_factory.tests.proposal.support import build_proposal
from agents.scenario_factory.tests.scheduling.support import CoveringApprovals, approval_of, limits, qualify
from intergrax.collaborative_work.content_storage import ObjectStorageArtifactContentStore

from scenario_studio_application.tests.parity import worlds
from scenario_studio_application.tests.parity.customer_worlds import CUSTOMER_WORLDS

_APPROVER = "user-approver"

Seed = Callable[[Callable[..., dict[str, Any]]], dict[str, Any]]


def _assemble(
    scope: Any,
    ports: dict[str, Any],
    records: SfxArtifactStore,
    prepare: worlds.Prepare,
    user_id: str,
    patch: pytest.MonkeyPatch,
) -> worlds.World:
    return worlds._world(  # pyright: ignore[reportPrivateUsage]
        scope,
        ports,
        prepare,
        lambda: worlds._record_bodies(records),  # pyright: ignore[reportPrivateUsage]
        objects=lambda: worlds._objects(records),  # pyright: ignore[reportPrivateUsage]
        user_id=user_id,
        close=patch.undo,
    )


def _portfolio(operation_id: str) -> worlds.Build:
    def build(root: Path, _door: str) -> worlds.World:
        patch = worlds._freeze()  # pyright: ignore[reportPrivateUsage]
        built = build_world(root)
        run_and_admit(built, RUN_ID, ("E1",), "15")
        records = built.backend.records
        scoped = {"workspace_id": SCOPE.workspace_id}

        def prepare(invoke: worlds.Invoke, _: str) -> dict[str, Any]:
            if operation_id == "sfx.list_opportunities":
                return scoped
            [entry] = invoke("sfx.list_opportunities", scoped)["record"]["entries"]
            decision = scoped | {
                "opportunity_id": entry["opportunity_id"],
                "choice": "ACCEPTED",
                "reason": "checked with the owner",
            }
            if operation_id == "sfx.decide_opportunity":
                return decision
            invoke("sfx.decide_opportunity", decision)
            order = sample(operation_id, "STUDIO")
            return order | scoped | {"opportunity_id": entry["opportunity_id"]}

        ports = {
            "records": records,
            "approvals": rights(),
            "discovery_records": StoredDiscoveryRecords(records),
            "clock": lambda: at(30),
        }
        return _assemble(SCOPE, ports, records, prepare, _APPROVER, patch)

    return build


def _measurement(operation_id: str) -> worlds.Build:
    def build(_root: Path, _door: str) -> worlds.World:
        patch = worlds._freeze()  # pyright: ignore[reportPrivateUsage]
        planned = PlanWorld()
        command: dict[str, Any] = {"workspace_id": PLAN_SCOPE.workspace_id, "scenario_id": PLAN_SCENARIO}
        stated = terms().model_dump(mode="json")
        if operation_id == "sfx.propose_measurement_plan":
            command |= {"work_item_id": PLAN_WORK_ITEM, "terms": stated}
        else:
            plan = planned.plans.propose(
                PLAN_SCOPE,
                work_item_id=PLAN_WORK_ITEM,
                scenario_id=PLAN_SCENARIO,
                terms=terms(),
                created_by=PLAN_AUTHOR,
            )
            if operation_id == "sfx.change_measurement_plan":
                command |= {"terms": terms(baseline="39").model_dump(mode="json"), "reason": "re-read"}
            elif operation_id == "sfx.approve_measurement_plan":
                command |= {"reviewed_digest": plan.canonical_digest, "reason": "success is defined"}
        user_id = _APPROVER if operation_id == "sfx.approve_measurement_plan" else PLAN_AUTHOR.principal_id
        ports = {"records": planned.records, "approvals": planned.approvals, "clock": lambda: NOW}
        return _assemble(PLAN_SCOPE, ports, planned.records, worlds._given(command), user_id, patch)  # pyright: ignore[reportPrivateUsage]

    return build


def _proposal(operation_id: str) -> worlds.Build:
    def build(root: Path, door: str) -> worlds.World:
        patch = worlds._freeze()  # pyright: ignore[reportPrivateUsage]
        built = build_proposal(root, patch)
        built.alternatives()
        built.plan()
        harness = Harness(
            members=(_APPROVER,), work_item=WORK_ITEM, tenant=SCOPE.tenant_id, workspace=SCOPE.workspace_id
        )
        approvals = ProposalApprovalService(
            bindings=harness.binding_service,
            artifact_versions=harness.artifacts.version,
            authority=harness.gate,
            decisions=PlatformApprovalDecisions(
                human_records=harness.human_records, finalizations=harness.finalizations
            ),
        )
        records = built.world.backend.records
        ports = {
            "records": records,
            "proposal_approvals": approvals,
            "content_store": ObjectStorageArtifactContentStore(built.world.backend.content),
            "clock": lambda: at(30),
        }
        command: dict[str, Any] = {"workspace_id": SCOPE.workspace_id, "scenario_id": SCENARIO}

        def seed(user_id: str, target: str, body: dict[str, Any]) -> dict[str, Any]:
            layer = worlds._layer(SCOPE.tenant_id, SCOPE.workspace_id, user_id, **ports)  # pyright: ignore[reportPrivateUsage]
            context = SfxRequestContext.model_validate(
                {
                    "door": door,
                    "tenant_id": SCOPE.tenant_id,
                    "principal_id": user_id,
                    "credential": "IDP_BEARER",
                    "workspace_id": SCOPE.workspace_id,
                }
            )
            record = layer.invoke(target, encode(command | body), context).record
            assert record is not None
            return record

        if operation_id == "sfx.compose_proposal":
            command_of_operation = command | {"work_item_id": WORK_ITEM}
        else:
            record = seed("user-1", "sfx.compose_proposal", {"work_item_id": WORK_ITEM})
            artifact_id = sfx_artifact_id(SCENARIO, PROPOSAL_PACKAGE_KIND)
            package = records.current(SCOPE, artifact_id, ProposalPackage)
            assert package is not None
            harness.publish(package)
            review = {"reviewed_digest": record["canonical_digest"], "reason": "read it"}
            command_of_operation = command
            if operation_id == "sfx.approve_proposal":
                command_of_operation = command | review
            elif operation_id == "sfx.export_proposal":
                command_of_operation = command | {"approval": seed(_APPROVER, "sfx.approve_proposal", review)}
        user_id = _APPROVER if operation_id == "sfx.approve_proposal" else "user-1"
        return _assemble(SCOPE, ports, records, worlds._given(command_of_operation), user_id, patch)  # pyright: ignore[reportPrivateUsage]

    return build


def _scheduling(operation_id: str) -> worlds.Build:
    def build(root: Path, _door: str) -> worlds.World:
        patch = worlds._freeze()  # pyright: ignore[reportPrivateUsage]
        patch.setattr(incident, "uuid4", lambda: UUID(int=1))
        defaults = IncidentService.__init__.__kwdefaults__
        assert defaults is not None
        patch.setitem(defaults, "monotonic", lambda: 0.0)
        platform = Platform("sqlite", root)
        backend = platform.open()
        open_scenario(backend.records)
        deployed = DeploymentWorld(root, backend)
        if operation_id != "sfx.deploy":
            deployed.service.deploy(DEPLOYED_SCOPE, deployed.order(), deployed_by=PERSON)
        command: dict[str, Any] = {
            "workspace_id": DEPLOYED_SCOPE.workspace_id,
            "scenario_id": DEPLOYED_SCENARIO,
            "deployment_id": DEPLOYMENT,
        }
        incidents = IncidentService(records=backend.records, board=deployed.board, clock=deployed.clock)
        if operation_id in ("sfx.incident_assess", "sfx.deployment_resume"):
            stopped = incidents.suspend(
                DEPLOYED_SCOPE, DEPLOYED_SCENARIO, DEPLOYMENT, cause_code="wrong-results", suspended_by=PERSON
            )
            if operation_id == "sfx.incident_assess":
                command.pop("deployment_id")
                command |= {"incident_id": stopped.incident_id}
        if operation_id == "sfx.deploy":
            order = deployed.order()
            assert order.plan_approval is not None
            command = sample(operation_id, "STUDIO") | {
                "workspace_id": DEPLOYED_SCOPE.workspace_id,
                "scenario_id": DEPLOYED_SCENARIO,
                "package": order.package.model_dump(mode="json"),
                "rollback": order.rollback.model_dump(mode="json"),
                "plan_approval": order.plan_approval.model_dump(mode="json"),
            }
        if operation_id == "sfx.read_schedule_approval":
            qualify(deployed, deployed.new, name="sandbox_tested")
        if operation_id == "sfx.deployment_resume":
            command |= {"reason_code": "cause-removed"}
        if operation_id in ("sfx.list_runs", "sfx.read_deployment"):
            incidents.suspend(
                DEPLOYED_SCOPE, DEPLOYED_SCENARIO, DEPLOYMENT, cause_code="wrong-results", suspended_by=PERSON
            )
        if operation_id == "sfx.schedule_diagnosis":
            blueprint, qualification = qualify(deployed, deployed.new)
            command |= {
                "qualification_ref": qualification.artifact_ref().model_dump(mode="json"),
                "blueprint_ref": blueprint.artifact_ref().model_dump(mode="json"),
                "approval": approval_of(qualification).model_dump(mode="json"),
                "limits": limits().model_dump(mode="json"),
            }
        if operation_id == "sfx.declare_indicator_plan":
            command |= {
                key: value
                for key, value in sample(operation_id, "STUDIO").items()
                if key in ("indicators", "detect_within_seconds", "sampling")
            } | {"work_item_id": WORK_ITEM}
        ports = {
            "records": backend.records,
            "approvals": CoveringApprovals(),
            "suspensions": deployed.board,
            "deployments": deployed.service,
            "incidents": incidents,
            "clock": deployed.clock,
        }
        return _assemble(
            DEPLOYED_SCOPE,
            ports,
            backend.records,
            worlds._given(command),
            PERSON.principal_id,
            patch,  # pyright: ignore[reportPrivateUsage]
        )

    return build


DOOR_WORLDS: dict[str, worlds.Build] = {
    **CUSTOMER_WORLDS,
    **{
        f"sfx.{name}": _scheduling(f"sfx.{name}")
        for name in (
            "schedule_diagnosis",
            "stop_diagnosis",
            "declare_indicator_plan",
            "incident_assess",
            "deployment_resume",
            "list_runs",
            "read_deployment",
            "read_schedule_approval",
            "deploy",
        )
    },
    **{
        f"sfx.{name}": _portfolio(f"sfx.{name}")
        for name in ("list_opportunities", "decide_opportunity", "open_opportunity_scenario")
    },
    **{f"sfx.{name}_proposal": _proposal(f"sfx.{name}_proposal") for name in ("compose", "read", "approve", "export")},
    **{
        f"sfx.{name}": _measurement(f"sfx.{name}")
        for name in (
            "propose_measurement_plan",
            "change_measurement_plan",
            "read_measurement_plans",
            "approve_measurement_plan",
        )
    },
}
