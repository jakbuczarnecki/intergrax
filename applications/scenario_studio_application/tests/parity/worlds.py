# © Artur Czarnecki. All rights reserved.

"""Seeded worlds for PC-4: the same operation on fresh stores, one world per door.

Clock and ids are fixed. Stores, ports and scanners are the reference doubles of the Tier-2
tests; an operation without a world is listed with its reason and reported not run. Stored
effects are compared between the doors, never counted.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from agents.scenario_factory import contracts as c
from agents.scenario_factory.autonomy import GrantQuery, GrantRevocation
from agents.scenario_factory.catalog.operations import (
    CatalogListRequest,
    CatalogLookupRequest,
    ScenarioCloneRequest,
)
from agents.scenario_factory.dossier.operations import DossierExportRequest
from agents.scenario_factory.jobs import EngineeringJobService
from agents.scenario_factory.mission.operations import MissionCommand
from agents.scenario_factory.persistence import (
    ScenarioCheckpointStore,
    ScenarioSessionStore,
    SfxArtifactStore,
    sfx_artifact_id,
)
from agents.scenario_factory.services import SfxServiceLayer
from agents.scenario_factory.services.discovery_records import StoredDiscoveryRecords
from agents.scenario_factory.services.operations import build_service_layer
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.testplan.models import PlanningRequest
from agents.scenario_factory.tests.autonomy import support as autonomy
from agents.scenario_factory.tests.blueprint.support import APPROVER, proposal
from agents.scenario_factory.tests.candidates import support as candidates
from agents.scenario_factory.tests.catalog import support as catalog
from agents.scenario_factory.tests.catalog.test_reuse import list_ref1_entry, listed_world
from agents.scenario_factory.tests.dossier import test_dossier as dossier
from agents.scenario_factory.tests.intake import support as intake
from agents.scenario_factory.tests.jobs.test_job_lifecycle import _Port
from agents.scenario_factory.tests.parity.samples import AUTHOR, TENANT, WORKSPACE, sample
from agents.scenario_factory.tests.persistence.support import (
    SCENARIO,
    SCOPE,
    Platform,
    at,
    blueprint,
    open_scenario,
)
from agents.scenario_factory.tests.ref1_fixtures import payloads
from agents.scenario_factory.tests.reporting import support as reporting
from agents.scenario_factory.tests.testplan import support as testplan
from agents.scenario_factory.tests.value import support as value
from intergrax.collaborative_work.in_memory_repository import (
    InMemoryAssignmentRepository,
    InMemoryWorkItemExecutionLinkRepository,
    InMemoryWorkspaceMembershipRepository,
)
from intergrax.collaborative_work.repository import CreateWorkspaceMembershipCommand
from intergrax.contracts.collaborative_work import MembershipStatus, WorkspaceMembershipRole
from intergrax.contracts.decision_record import DecisionProposalRef
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.queueing.providers.document_store.document_store_task_queue import DocumentStoreTaskQueue
from intergrax.queueing.worker.retry_policy import RetryPolicy
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from pydantic import BaseModel, TypeAdapter

_SCENARIO_COMMAND = {"workspace_id": SCOPE.workspace_id, "scenario_id": SCENARIO}
#: Results and stored records of these operations name the door they came through.
DOOR_STAMPED: tuple[str, ...] = (
    "sfx.open_session",
    "sfx.save_session",
    "sfx.resume_session",
    "sfx.scenario_clone",
)

Invoke = Callable[[str, dict[str, Any]], dict[str, Any]]
Prepare = Callable[[Invoke, str], dict[str, Any]]


@dataclass
class World:
    layer: SfxServiceLayer
    #: Stored bytes and port effects, comparable between two worlds.
    stored: Callable[[], Any]
    #: Runs the prerequisites through the same door and returns the operation input.
    prepare: Prepare
    close: Callable[[], None] = field(default=lambda: None)
    tenant_id: str = TENANT
    workspace_id: str = WORKSPACE
    user_id: str = "user-1"


def without_door(value: Any) -> Any:
    """SFX-CON-12 stores the door, so only it and the digest differ by door."""
    if isinstance(value, dict):
        return {k: without_door(v) for k, v in value.items() if k not in ("door", "canonical_digest")}
    if isinstance(value, list):
        return [without_door(item) for item in value]
    return value


def _data(model: BaseModel) -> dict[str, Any]:
    return model.model_dump(mode="json", by_alias=True)


def _bodies(objects: Any) -> list[str]:
    bodies = (without_door(json.loads(item.body)) for item in objects.values())
    return sorted(json.dumps(body, sort_keys=True) for body in bodies)


def _record_bodies(records: SfxArtifactStore) -> list[str]:
    # The test doubles expose the stored bytes only through private members.
    return _bodies(cast(Any, records)._content._object_storage.objects)


def _layer(tenant_id: str, workspace_id: str, user_id: str, **ports: Any) -> SfxServiceLayer:
    memberships = InMemoryWorkspaceMembershipRepository()
    memberships.create(
        CreateWorkspaceMembershipCommand(
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            membership_id=f"membership-{user_id}",
            principal_id=user_id,
            role=WorkspaceMembershipRole.MEMBER,
            status=MembershipStatus.ACTIVE,
        )
    )
    return build_service_layer(SfxPorts(memberships=memberships, **ports))


def _world(
    scope: Any,
    ports: dict[str, Any],
    prepare: Prepare,
    stored: Callable[[], Any],
    *,
    user_id: str = "user-1",
    close: Callable[[], None] = lambda: None,
) -> World:
    layer = _layer(scope.tenant_id, scope.workspace_id, user_id, **ports)
    return World(layer, stored, prepare, close, scope.tenant_id, scope.workspace_id, user_id)


def _given(command: dict[str, Any]) -> Prepare:
    return lambda _, __: command


# Sessions and engineering jobs.


def _session_world(prepare: Prepare) -> Callable[[Path], World]:
    def build(root: Path) -> World:
        platform = Platform("memory", root)
        backend = platform.open()
        open_scenario(backend.records)
        ports = {"sessions": ScenarioSessionStore(backend.sessions, backend.records)}
        return _world(SCOPE, ports, prepare, lambda: _bodies(backend.content.objects), close=platform.close)

    return build


def _opened(invoke: Invoke, door: str) -> dict[str, Any]:
    invoke("sfx.open_session", sample("sfx.open_session", door))  # type: ignore[arg-type]
    return sample("sfx.save_session", door)  # type: ignore[arg-type]


def _saved(invoke: Invoke, door: str) -> dict[str, Any]:
    invoke("sfx.save_session", _opened(invoke, door))
    return _SCENARIO_COMMAND


def _job_world(prepare: Prepare) -> Callable[[Path], World]:
    def build(root: Path) -> World:
        platform = Platform("memory", root)
        backend = platform.open()
        open_scenario(backend.records)
        backend.records.append(SCOPE, blueprint())
        port = _Port()
        jobs = EngineeringJobService(
            records=backend.records,
            checkpoints=ScenarioCheckpointStore(SQLiteTaskCheckpointStore(db_path=root / "checkpoints.sqlite")),
            queue=DocumentStoreTaskQueue(InMemoryDocumentStore()),
            assignments=InMemoryAssignmentRepository(),
            execution_links=InMemoryWorkItemExecutionLinkRepository(),
            port=port,
            retry_policy=RetryPolicy(
                max_retries=2,
                initial_backoff_seconds=0.0,
                backoff_multiplier=1.0,
                max_backoff_seconds=None,
                jitter=False,
                retry_on_lock_conflict=True,
                retry_on_handler_exception=True,
            ),
            clock=lambda: at(5),
        )
        ports = {
            "records": backend.records,
            "jobs": jobs,
            "job_worker_principal_id": "worker-1",
            "workspace_root": root / "workspaces",
            "clock": lambda: at(5),
        }

        def stored() -> Any:
            objects = {key: item.body for key, item in backend.content.objects.items()}
            return objects, port.calls, port.effects

        return _world(SCOPE, ports, prepare, stored, close=platform.close)

    return build


def _handoff_request() -> dict[str, Any]:
    design = blueprint()
    fields: dict[str, Any] = {
        **payloads()[c.EngineeringHandoffRequest],
        "tenant_id": design.tenant_id,
        "workspace_id": design.workspace_id,
        "work_item_id": design.work_item_id,
        "scenario_id": design.scenario_id,
        "artifact_id": sfx_artifact_id(SCENARIO, "engineering-handoff"),
        "version": 1,
        "created_at": at(2),
        "created_by": AUTHOR,
        "blueprint_ref": design.artifact_ref(),
        "blueprint_digest": design.canonical_digest,
        "workspace_path": design.workspace_path,
        "mode": "DETERMINISTIC_SCAFFOLD",
        "sef_intent_draft": None,
    }
    request = c.EngineeringHandoffRequest.sealed(**fields).model_dump(mode="json")
    return {"workspace_id": SCOPE.workspace_id, "request": request}


def _submitted(invoke: Invoke, _: str) -> dict[str, Any]:
    job = invoke("sfx.submit_engineering", _handoff_request())
    return {**_SCENARIO_COMMAND, "job_id": job["record"]["artifact_id"].rsplit(":", 1)[1]}


# Product flow: problem, discovery, specification, mission, intake.


def _product_world(prepare: Prepare) -> Callable[[Path], World]:
    def build(root: Path) -> World:
        platform = Platform("memory", root)
        records = platform.open().records
        content = intake.content_store()
        ports = {
            "records": records,
            "discovery_records": StoredDiscoveryRecords(records),
            "content_store": content,
            "malware_scanner": intake.MarkerScannerDouble(),
            "clock": lambda: at(5),
        }

        def stored() -> Any:
            return _record_bodies(records), sorted(content.stored.items())

        return _world(SCOPE, ports, prepare, stored, close=platform.close)

    return build


def _problem(invoke: Invoke, door: str, then: str) -> dict[str, Any]:
    invoke("sfx.open_scenario", sample("sfx.open_scenario", door))  # type: ignore[arg-type]
    return sample(then, door)  # type: ignore[arg-type]


def _interviewed(invoke: Invoke, door: str) -> None:
    view = invoke("sfx.discovery_turn", _problem(invoke, door, "sfx.discovery_turn"))["record"]
    for _ in range(30):
        if not view["next_question_id"]:
            break
        answer = {**_SCENARIO_COMMAND, "action": "ANSWER", "question_id": view["next_question_id"], "answer": "one"}
        view = invoke("sfx.discovery_turn", answer)["record"]


def _to_specify(invoke: Invoke, door: str) -> dict[str, Any]:
    _interviewed(invoke, door)
    return sample("sfx.store_specification", door)  # type: ignore[arg-type]


def _to_lock(invoke: Invoke, door: str) -> dict[str, Any]:
    stored = invoke("sfx.store_specification", _to_specify(invoke, door))
    command = sample("sfx.store_mission", door)  # type: ignore[arg-type]
    command["acceptance_truth"]["specification_ref"] = {
        "schema_id": stored["schema_id"],
        "artifact_id": stored["record"]["artifact_id"],
        "version": stored["record"]["version"],
        "canonical_digest": stored["canonical_digest"],
    }
    return command


# Candidates of a recorded test plan.


def _candidate_world(operation_id: str) -> Callable[[Path], World]:
    def build(root: Path) -> World:
        case = candidates.candidates(root)
        records = case.missions._records  # pyright: ignore[reportPrivateUsage]
        address = {
            "workspace_id": candidates.SCOPE.workspace_id,
            "scenario_id": candidates.SCENARIO,
            "mission_id": candidates.MISSION_ID,
        }
        ranked = {**address, "work_item_id": case.work_item_id}
        declaration = {**ranked, "rules": [_data(rule) for rule in candidates.RULES]}

        def evaluated() -> None:
            case.evaluate("candidate-1", counters=candidates.counters(300, 1000))
            case.judged(candidates.safety("candidate-1"))

        def prepare(invoke: Invoke, _: str) -> dict[str, Any]:
            if operation_id == "sfx.declare_metrics":
                return declaration
            if operation_id == "sfx.show_verdict":
                evaluated()
                run_id = f"run-candidate-1-{candidates.tree_of('candidate-1')[7:15]}"
                return {**address, "candidate_id": "candidate-1", "run_id": run_id}
            declared = invoke("sfx.declare_metrics", declaration)
            evaluated()
            return {**ranked, "comparison_id": "cmp-1", "declaration_digest": declared["canonical_digest"]}

        ports = {"records": records, "evaluation": case.world.service, "clock": lambda: at(5)}
        return _world(candidates.SCOPE, ports, prepare, lambda: _record_bodies(records))

    return build


# Autonomy grant and mission control of one approved blueprint.


def _autonomy_world(operation_id: str) -> Callable[[Path], World]:
    def build(root: Path) -> World:
        case = autonomy.World("in_memory", root)
        case.grant()
        scope = autonomy.SCOPE
        address = {"tenant_id": scope.tenant_id, "scenario_id": autonomy.SCENARIO, "mission_id": autonomy.MISSION}
        command = MissionCommand.sealed(**address, work_item_id=autonomy.WORK_ITEM, reason="operator request")

        def prepare(invoke: Invoke, _: str) -> dict[str, Any]:
            if operation_id in ("sfx.autonomy_read", "sfx.autonomy_status"):
                return _data(GrantQuery.sealed(**address))
            if operation_id == "sfx.autonomy_revoke":
                return _data(GrantRevocation.sealed(**address, reason="stop"))
            if operation_id == "sfx.mission_resume":
                invoke("sfx.mission_pause", _data(command))
            return _data(command)

        records = case.backend.records
        ports = {"records": records, "approvals": case.approvals, "clock": case.clock}
        return _world(scope, ports, prepare, lambda: _record_bodies(records), user_id=APPROVER, close=case.close)

    return build


# Catalog and reuse.


def _catalog_world(operation_id: str) -> Callable[[Path], World]:
    def build(_: Path) -> World:
        case = listed_world()
        scope = catalog.SCOPE
        tenant = {"tenant_id": scope.tenant_id, "workspace_id": scope.workspace_id}

        def prepare(invoke: Invoke, door: str) -> dict[str, Any]:
            if operation_id == "sfx.catalog_list":
                return _data(CatalogListRequest.sealed(**tenant, tag=None))
            entry = list_ref1_entry(case)
            package = {**tenant, "package_id": entry.package_id, "package_version": entry.package_version}
            if operation_id == "sfx.catalog_lookup":
                return _data(CatalogLookupRequest.sealed(**package))
            return _data(
                ScenarioCloneRequest.sealed(**package, scenario_id="ref1-copy", work_item_id="wi-copy", door=door)
            )

        ports = {"records": case.records, "clock": lambda: catalog.later(2)}
        return _world(scope, ports, prepare, lambda: _bodies(case.content.objects))

    return build


# Dossier: assembly, export approval by a human, export.


def _dossier_world(operation_id: str) -> Callable[[Path], World]:
    def build(_: Path) -> World:
        case = catalog.World()
        chain = case.chain()
        dossier.mission(case, champion=catalog.RUN[1])
        scope = catalog.SCOPE
        address = {"workspace_id": scope.workspace_id, "scenario_id": catalog.SCENARIO}

        def approval_command() -> dict[str, Any]:
            assembled = dossier.assembled(case, chain).dossier
            assert assembled is not None
            return {
                **address,
                "dossier_ref": _data(assembled.artifact_ref()),
                "reviewed_digest": assembled.canonical_digest,
                "decision_proposal": TypeAdapter(DecisionProposalRef).dump_python(proposal(), mode="json"),
            }

        def prepare(invoke: Invoke, _: str) -> dict[str, Any]:
            if operation_id == "sfx.dossier_assemble":
                return _data(dossier.request(chain))
            command = approval_command()
            if operation_id == "sfx.approve_dossier_export":
                return command
            approval = invoke("sfx.approve_dossier_export", command)["record"]
            request = DossierExportRequest.sealed(
                tenant_id=scope.tenant_id,
                **address,
                dossier_ref=command["dossier_ref"],
                approval=c.ScenarioApprovalRef.model_validate_json(json.dumps(approval)),
            )
            return _data(request)

        ports = {"records": case.records, "approvals": case.harness.service, "clock": lambda: catalog.later(5)}
        return _world(scope, ports, prepare, lambda: _bodies(case.content.objects), user_id=APPROVER)

    return build


def _approval_world(root: Path) -> World:
    case = catalog.World()
    chain = case.chain(certified=False)
    design = chain.records["blueprint"]
    command = {
        "workspace_id": catalog.SCOPE.workspace_id,
        "scenario_id": catalog.SCENARIO,
        "blueprint_ref": _data(design.artifact_ref()),
        "reviewed_digest": design.canonical_digest,
        "decision_proposal": TypeAdapter(DecisionProposalRef).dump_python(proposal(), mode="json"),
    }
    ports = {"records": case.records, "approvals": case.harness.service, "clock": lambda: catalog.later(5)}
    stored = lambda: _bodies(case.content.objects)  # noqa: E731
    return _world(catalog.SCOPE, ports, _given(command), stored, user_id=APPROVER)


def _planning_world(_: Path) -> World:
    case = catalog.World()
    author = {"principal_id": APPROVER, "actor_kind": "HUMAN"}
    planning = testplan.payload(created_by=author)
    case.put(planning["specification"])
    design = case.put(planning["blueprint"])
    approval = {
        "workspace_id": catalog.SCOPE.workspace_id,
        "scenario_id": design.scenario_id,
        "blueprint_ref": _data(design.artifact_ref()),
        "reviewed_digest": design.canonical_digest,
        "decision_proposal": TypeAdapter(DecisionProposalRef).dump_python(proposal(), mode="json"),
    }

    def prepare(invoke: Invoke, _: str) -> dict[str, Any]:
        binding = invoke("sfx.approve_blueprint", approval)["record"]["binding_id"]
        return {
            "workspace_id": catalog.SCOPE.workspace_id,
            "approval_ref": binding,
            "planning": _data(PlanningRequest.model_validate(planning)),
        }

    ports = {"records": case.records, "approvals": case.harness.service, "clock": lambda: catalog.later(5)}
    stored = lambda: _bodies(case.content.objects)  # noqa: E731
    return _world(catalog.SCOPE, ports, prepare, stored, user_id=APPROVER)


# Recorded run: report and value.


def _report_world(root: Path) -> World:
    case = reporting.world(root)
    command = {
        "workspace_id": reporting.SCOPE.workspace_id,
        "scenario_id": case.run.scenario_id,
        "mission_id": reporting.MISSION_ID,
        "candidate_id": reporting.CANDIDATE_ID,
        "blueprint_ref": _data(case.blueprint.artifact_ref()),
        "run_id": case.run.run_id,
    }
    ports = {"records": case.records, "run_evidence": case.evidence, "clock": lambda: at(5)}
    return _world(reporting.SCOPE, ports, _given(command), lambda: _record_bodies(case.records))


def _value_world(operation_id: str) -> Callable[[Path], World]:
    def build(root: Path) -> World:
        case = value.delivery(root)
        request = case.request() if operation_id == "sfx.value_estimate" else case.handoff_request()
        records = case.world.records
        ports = {"records": records, "clock": lambda: at(5)}
        return _world(value.SCOPE, ports, _given(_data(request)), lambda: _record_bodies(records))

    return build


#: operation -> world seeded on fresh stores.
WORLDS: dict[str, Callable[[Path], World]] = {
    "sfx.open_session": _session_world(lambda _, door: sample("sfx.open_session", door)),  # type: ignore[arg-type]
    "sfx.save_session": _session_world(_opened),
    "sfx.resume_session": _session_world(_saved),
    "sfx.submit_engineering": _job_world(lambda _, __: _handoff_request()),
    "sfx.show_job": _job_world(_submitted),
    "sfx.run_job": _job_world(_submitted),
    "sfx.open_scenario": _product_world(lambda _, door: sample("sfx.open_scenario", door)),  # type: ignore[arg-type]
    "sfx.intake_sources": _product_world(lambda invoke, door: _problem(invoke, door, "sfx.intake_sources")),
    "sfx.discovery_turn": _product_world(lambda invoke, door: _problem(invoke, door, "sfx.discovery_turn")),
    "sfx.store_specification": _product_world(_to_specify),
    "sfx.store_mission": _product_world(_to_lock),
    "sfx.declare_metrics": _candidate_world("sfx.declare_metrics"),
    "sfx.compare_candidates": _candidate_world("sfx.compare_candidates"),
    "sfx.show_verdict": _candidate_world("sfx.show_verdict"),
    **{
        operation_id: _autonomy_world(operation_id)
        for operation_id in (
            "sfx.autonomy_read",
            "sfx.autonomy_status",
            "sfx.autonomy_revoke",
            "sfx.mission_status",
            "sfx.mission_pause",
            "sfx.mission_resume",
            "sfx.mission_revoke_grant",
            "sfx.mission_stop",
        )
    },
    **{
        operation_id: _catalog_world(operation_id)
        for operation_id in ("sfx.catalog_list", "sfx.catalog_lookup", "sfx.scenario_clone")
    },
    **{
        operation_id: _dossier_world(operation_id)
        for operation_id in ("sfx.dossier_assemble", "sfx.approve_dossier_export", "sfx.dossier_export")
    },
    "sfx.approve_blueprint": _approval_world,
    "sfx.plan_tests": _planning_world,
    "sfx.run_report": _report_world,
    "sfx.value_estimate": _value_world("sfx.value_estimate"),
    "sfx.value_handoff": _value_world("sfx.value_handoff"),
}

_DELIVERED = "needs a succeeded job with its delivered tree on disk; the job support's port delivers no tree"
_ADAPTER = "the engineering test adapters are bound to their own approval double and to records no store holds"

NO_WORLD: dict[str, str] = {
    "sfx.check_safety": _DELIVERED,
    "sfx.run_sandbox": _DELIVERED,
    "sfx.evaluate_run": _DELIVERED,
    "sfx.prepare_engineering_draft": _ADAPTER,
    "sfx.submit_agentic_handoff": _ADAPTER,
    "sfx.submit_delegated": _ADAPTER,
    "sfx.autonomy_record": "the contributors need the stored specification of the blueprint; the autonomy "
    "fixtures store none",
    "sfx.store_blueprint": "the claims must cover the stored specification; no test support derives claims "
    "for the one the discovery flow produces",
}

#: Core operations read one artifact and write nothing.
READ_ONLY: tuple[str, ...] = ("sfx.validate", "sfx.show", "sfx.canonicalize")
