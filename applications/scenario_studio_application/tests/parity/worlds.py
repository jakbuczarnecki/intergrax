# © Artur Czarnecki. All rights reserved.

"""Seeded worlds for PC-4: the same operation on fresh stores, one world per door.

Clock and ids are fixed. Stores, ports and scanners are the reference doubles of the Tier-2
tests; an operation that needs a walked lifecycle is seeded by ``serving.lifecycle_support``.
An operation without a world is listed with its reason and reported not run. Stored effects
and lifecycle transitions are compared between the doors.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, tzinfo
from itertools import count
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock
from uuid import UUID

import pytest
from agents.scenario_factory import contracts as c
from agents.scenario_factory.autonomy import GrantQuery, GrantRequest, GrantRevocation
from agents.scenario_factory.catalog.operations import (
    CatalogListPackageRequest,
    CatalogListRequest,
    CatalogLookupRequest,
    CatalogSetStateRequest,
    ScenarioCloneRequest,
)
from agents.scenario_factory.deployment import incident as sfx_incidents
from agents.scenario_factory.dossier.operations import DossierExportRequest
from agents.scenario_factory.engineering.agentic import AgenticEngineeringAdapter, AgenticEngineeringSettings
from agents.scenario_factory.engineering.delegated import DelegatedUse
from agents.scenario_factory.execution.runner import SandboxScenarioRunner
from agents.scenario_factory.jobs import EngineeringJobService
from agents.scenario_factory.jobs import service as jobs_service
from agents.scenario_factory.mission.operations import MissionCommand
from agents.scenario_factory.persistence import (
    MissionStore,
    ScenarioCheckpointStore,
    ScenarioSessionStore,
    SfxArtifactStore,
    sfx_artifact_id,
)
from agents.scenario_factory.services import SfxServiceLayer
from agents.scenario_factory.services import decisions as sfx_decisions
from agents.scenario_factory.services import ports as service_ports
from agents.scenario_factory.services.approvals import RecordedBlueprintApprovals
from agents.scenario_factory.services.discovery_records import StoredDiscoveryRecords
from agents.scenario_factory.services.operations import build_service_layer
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.testplan.models import PlanningRequest
from agents.scenario_factory.tests.autonomy import support as autonomy
from agents.scenario_factory.tests.blueprint.support import APPROVER
from agents.scenario_factory.tests.candidates import support as candidates
from agents.scenario_factory.tests.catalog import support as catalog
from agents.scenario_factory.tests.catalog.test_catalog import list_ref1
from agents.scenario_factory.tests.catalog.test_reuse import list_ref1_entry
from agents.scenario_factory.tests.discovery.conftest import ScriptedLLM
from agents.scenario_factory.tests.engineering.agentic import support as delegated_parts
from agents.scenario_factory.tests.engineering.agentic.support import Gates, Ledger, SefClient
from agents.scenario_factory.tests.engineering.delegated import support as delegated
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
from intergrax.collaborative_work import decision_binding_application, decision_binding_service
from intergrax.collaborative_work.in_memory_repository import (
    InMemoryAssignmentRepository,
    InMemoryWorkItemExecutionLinkRepository,
    InMemoryWorkspaceMembershipRepository,
)
from intergrax.collaborative_work.repository import CreateWorkspaceMembershipCommand
from intergrax.contracts import execution_identity
from intergrax.contracts.collaborative_work import MembershipStatus, WorkspaceMembershipRole
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.llm.messages import ChatMessage
from intergrax.llm_adapters.contracts.adapter_response import LLMAdapterResponse
from intergrax.queueing.providers.document_store.document_store_task_queue import DocumentStoreTaskQueue
from intergrax.queueing.worker.retry_policy import RetryPolicy
from intergrax.runtime.long_running import models as checkpoint_models
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from pydantic import BaseModel

from scenario_studio_application.host import composition
from scenario_studio_application.tests.parity import customer_map_worlds, family_worlds, register_worlds
from scenario_studio_application.tests.serving import lifecycle_support as studio_support
from scenario_studio_application.tests.serving.test_delivery_operations import (
    _Agentic,  # pyright: ignore[reportPrivateUsage]
)
from scenario_studio_application.tests.support import api_client

_SCENARIO_COMMAND = {"workspace_id": SCOPE.workspace_id, "scenario_id": SCENARIO}

Invoke = Callable[[str, dict[str, Any]], dict[str, Any]]
Prepare = Callable[[Invoke, str], dict[str, Any]]


#: operation -> (scenario, state) of the one lifecycle record it adds; every other adds none.
MOVES: dict[str, tuple[str, str]] = {
    "sfx.open_scenario": ("ref1", "DRAFT"),
    "sfx.scenario_clone": ("ref1-copy", "DRAFT"),
    "sfx.family_instantiate": ("ref1-copy", "DRAFT"),
    "sfx.store_specification": ("ref1", "SPECIFIED"),
    "sfx.store_blueprint": ("ref1", "BLUEPRINTED"),
    "sfx.approve_blueprint": ("ref1", "APPROVED"),
    "sfx.submit_engineering": ("ref1", "BUILDING"),
    "sfx.submit_agentic_handoff": ("ref1", "BUILDING"),
    "sfx.run_job": ("ref1", "BUILT"),
    "sfx.verify_delivery": ("ref1", "APPROVED"),
    "sfx.evaluate_run": ("ref1", "SANDBOX_TESTED"),
    "sfx.certify_sandbox": ("ref1", "SANDBOX_CERTIFIED"),
    "sfx.approve_dossier_export": ("ref1", "ADMISSION_DOSSIER_READY"),
    "sfx.open_opportunity_scenario": ("scenario-opportunity-26480c7a787ecfb4a497e7cc2c7d6cbe", "DRAFT"),
}


@dataclass(frozen=True, order=True)
class Transition:
    scenario_id: str
    sequence: int
    event_kind: str
    from_state: str
    to: str
    intervention_class: str
    reason: str


def _transitions(objects: Any) -> list[Transition]:
    # A published result may be any bytes, so only what names the lifecycle schema is read as JSON.
    schema_id = c.ScenarioLifecycleRecord.SCHEMA_ID.encode("utf-8")
    bodies = (json.loads(item.body) for item in objects.values() if schema_id in item.body)
    return sorted(
        Transition(
            body["scenario_id"],
            body["sequence"],
            body["event_kind"],
            str(body.get("from")),
            body["to"],
            body["intervention_class"],
            body["reason"],
        )
        for body in bodies
        if body.get("schema_version") == c.ScenarioLifecycleRecord.SCHEMA_ID
    )


def _objects(records: SfxArtifactStore) -> Any:
    # The test doubles expose the stored bytes only through private members.
    return cast(Any, records)._content._object_storage.objects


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
    #: The lifecycle records stored so far, ordered by scenario and sequence.
    transitions: Callable[[], list[Transition]] = field(default=lambda: [])


#: A test directory and the door of the run; what is stored before the operation comes through that door too.
Build = Callable[[Path, str], World]


def _data(model: BaseModel) -> dict[str, Any]:
    return model.model_dump(mode="json", by_alias=True)


def _bodies(objects: Any) -> list[str]:
    """The stored bytes of every record, as text, whole."""
    return sorted(bytes(item.body).decode("utf-8") for item in objects.values())


def _record_bodies(records: SfxArtifactStore) -> list[str]:
    return _bodies(_objects(records))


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
    objects: Callable[[], Any],
    user_id: str = "user-1",
    close: Callable[[], None] = lambda: None,
) -> World:
    layer = _layer(scope.tenant_id, scope.workspace_id, user_id, **ports)
    return World(
        layer,
        stored,
        prepare,
        close,
        scope.tenant_id,
        scope.workspace_id,
        user_id,
        lambda: _transitions(objects()),
    )


def _given(command: dict[str, Any]) -> Prepare:
    return lambda _, __: command


# Sessions and engineering jobs.


def _session_world(prepare: Prepare) -> Build:
    def build(root: Path, _door: str) -> World:
        platform = Platform("memory", root)
        backend = platform.open()
        open_scenario(backend.records)
        ports = {"sessions": ScenarioSessionStore(backend.sessions, backend.records)}
        session_id = sample("sfx.open_session", "STUDIO")["session_id"]

        def chat_session() -> Any:
            # The session the operation opens is a platform record of its own; its times are the platform clock's.
            found = asyncio.run(backend.sessions.get_session(tenant_id=SCOPE.tenant_id, session_id=session_id))
            return found and (found.id, found.tenant_id, found.user_id, found.workspace_id, found.metadata)

        return _world(
            SCOPE,
            ports,
            prepare,
            lambda: (_bodies(backend.content.objects), chat_session()),
            objects=lambda: backend.content.objects,
            close=platform.close,
        )

    return build


def _opened(invoke: Invoke, door: str) -> dict[str, Any]:
    invoke("sfx.open_session", sample("sfx.open_session", door))  # type: ignore[arg-type]
    return sample("sfx.save_session", door)  # type: ignore[arg-type]


def _saved(invoke: Invoke, door: str) -> dict[str, Any]:
    invoke("sfx.save_session", _opened(invoke, door))
    return _SCENARIO_COMMAND


def _job_world(prepare: Prepare) -> Build:
    def build(root: Path, _door: str) -> World:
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

        return _world(SCOPE, ports, prepare, stored, objects=lambda: backend.content.objects, close=platform.close)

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


def _product_world(prepare: Prepare, **more: Any) -> Build:
    def build(root: Path, _door: str) -> World:
        platform = Platform("memory", root)
        records = platform.open().records
        content = intake.content_store()
        ports = {
            "records": records,
            "discovery_records": StoredDiscoveryRecords(records),
            "content_store": content,
            "malware_scanner": intake.MarkerScannerDouble(),
            "clock": lambda: at(5),
            **more,
        }

        def stored() -> Any:
            return _record_bodies(records), sorted(content.stored.items())

        return _world(SCOPE, ports, prepare, stored, objects=lambda: _objects(records), close=platform.close)

    return build


def _problem(invoke: Invoke, door: str, then: str) -> dict[str, Any]:
    invoke("sfx.open_scenario", sample("sfx.open_scenario", door))  # type: ignore[arg-type]
    return sample(then, door)  # type: ignore[arg-type]


class ReplayedModel(ScriptedLLM):
    """Gives one recorded reply again and keeps what it was asked; ``None`` stands for an unreachable model."""

    def __init__(self, reply: str | None) -> None:
        super().__init__(reply or "")
        self._reachable = reply is not None
        #: The settings of each call, and whether it named its run.
        self.settings: list[tuple[float | None, int | None, bool]] = []

    def generate_messages(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        run_id: str | None = None,
    ) -> LLMAdapterResponse:
        self.settings.append((temperature, max_tokens, run_id is not None))
        answer = super().generate_messages(messages, temperature=temperature, max_tokens=max_tokens, run_id=run_id)
        if not self._reachable:
            raise ConnectionError("refused")
        return answer


def model_world(model: ReplayedModel) -> Build:
    """An interview that waits for the answer a language model then reads (``sfx.discovery_turn``)."""

    def prepare(invoke: Invoke, door: str) -> dict[str, Any]:
        view = invoke("sfx.discovery_turn", _problem(invoke, door, "sfx.discovery_turn"))["record"]
        question = view["next_question_id"]
        return {**_SCENARIO_COMMAND, "action": "ANSWER", "question_id": question, "answer": "All are matched."}

    return _product_world(prepare, discovery_model=model)


def _interviewed(invoke: Invoke, door: str) -> int:
    """Answers every question; the version of the interview record after the last answer."""
    view = invoke("sfx.discovery_turn", _problem(invoke, door, "sfx.discovery_turn"))["record"]
    for _ in range(30):
        if not view["next_question_id"]:
            break
        answer = {**_SCENARIO_COMMAND, "action": "ANSWER", "question_id": view["next_question_id"], "answer": "one"}
        view = invoke("sfx.discovery_turn", answer)["record"]
    version: int = view["discovery"]["version"]
    return version


def _to_specify(invoke: Invoke, door: str) -> dict[str, Any]:
    versions = {"expected_version": 0, "discovery_version": _interviewed(invoke, door)}
    return {**sample("sfx.store_specification", door), **versions}  # type: ignore[arg-type]


def _to_preview(invoke: Invoke, door: str) -> dict[str, Any]:
    _interviewed(invoke, door)
    return sample("sfx.preview_specification", door)  # type: ignore[arg-type]


def _started(operation_id: str) -> Prepare:
    def prepare(invoke: Invoke, door: str) -> dict[str, Any]:
        invoke("sfx.discovery_turn", _problem(invoke, door, "sfx.discovery_turn"))
        return sample(operation_id, door)  # type: ignore[arg-type]

    return prepare


def _seed_assumption(studio: studio_support.Studio) -> dict[str, Any]:
    studio.walk_to("DRAFT")
    return _named({"fact_id": studio.assume()})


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


def _candidate_world(operation_id: str) -> Build:
    def build(root: Path, _door: str) -> World:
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
            now[0] = datetime.fromisoformat(candidates.COMPARED_AT)
            command = {**ranked, "comparison_id": "cmp-1", "declaration_digest": declared["canonical_digest"]}
            if operation_id == "sfx.read_comparison":
                invoke("sfx.compare_candidates", command)
                return {**address, "comparison_id": "cmp-1"}
            return command

        # Metrics are declared before the evaluated runs and compared after them.
        now = [datetime.fromisoformat(candidates.DECLARED_AT)]
        ports = {"records": records, "evaluation": case.world.service, "clock": lambda: now[0]}
        return _world(
            candidates.SCOPE,
            ports,
            prepare,
            lambda: _record_bodies(records),
            objects=lambda: _objects(records),
        )

    return build


# Autonomy grant and mission control of one approved blueprint.


def _autonomy_world(operation_id: str) -> Build:
    def build(root: Path, _door: str) -> World:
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
                # Only a paused mission reaches the check of its grant.
                invoke("sfx.mission_pause", _data(command))
            return _data(command)

        records = case.backend.records
        ports = {"records": records, "approvals": case.approvals, "clock": case.clock}
        return _world(
            scope,
            ports,
            prepare,
            lambda: _record_bodies(records),
            objects=lambda: _objects(records),
            user_id=APPROVER,
            close=case.close,
        )

    return build


# Catalog and reuse.


def _catalog_world(operation_id: str) -> Build:
    def build(_: Path, _door: str) -> World:
        case = catalog.World()
        chain = case.chain()
        if operation_id != "sfx.catalog_list_package":
            list_ref1(case, chain)
        scope = catalog.SCOPE
        tenant = {"tenant_id": scope.tenant_id, "workspace_id": scope.workspace_id}

        def prepare(invoke: Invoke, door: str) -> dict[str, Any]:
            if operation_id == "sfx.catalog_list":
                return _data(CatalogListRequest.sealed(**tenant, tag=None, include_retired=False))
            if operation_id == "sfx.catalog_list_package":
                return _data(
                    CatalogListPackageRequest.sealed(
                        **tenant,
                        scenario_id=catalog.SCENARIO,
                        qualification_record_ref=chain.ref("qualification"),
                        title="Invoice matching",
                        summary="LAB sandbox",
                        tags=("finance",),
                    )
                )
            entry = list_ref1_entry(case)
            package = {**tenant, "package_id": entry.package_id, "package_version": entry.package_version}
            if operation_id == "sfx.catalog_lookup":
                return _data(CatalogLookupRequest.sealed(**package))
            if operation_id == "sfx.catalog_set_state":
                change = {"state": "deprecated", "reason": "Replaced", "replacement_package_id": None}
                return _data(CatalogSetStateRequest.sealed(**package, **change))
            return _data(
                ScenarioCloneRequest.sealed(**package, scenario_id="ref1-copy", work_item_id="wi-copy", door=door)
            )

        ports = {"records": case.records, "clock": lambda: catalog.later(2)}
        return _world(
            scope, ports, prepare, lambda: _bodies(case.content.objects), objects=lambda: case.content.objects
        )

    return build


# Test plan of an approved design that no scenario lifecycle tracks.


def _planning_world(_: Path, _door: str) -> World:
    case = catalog.World()
    author = {"principal_id": APPROVER, "actor_kind": "HUMAN"}
    # The contract fixtures belong to another tenant and use free artifact ids.
    owned = {
        "tenant_id": catalog.SCOPE.tenant_id,
        "workspace_id": catalog.SCOPE.workspace_id,
        "work_item_id": catalog.WORK_ITEM,
    }
    spec = testplan.specification(**owned, artifact_id=catalog.aid("specification"))
    draft = testplan.blueprint(spec, **owned, artifact_id=catalog.aid("blueprint"))
    truth = {**testplan.payload()["acceptance_truth"], "specification_ref": spec.artifact_ref()}
    planning = testplan.payload(specification=spec, blueprint=draft, acceptance_truth=truth, created_by=author)
    case.put(spec)
    design = case.put(draft)
    approval = {
        "workspace_id": catalog.SCOPE.workspace_id,
        "scenario_id": design.scenario_id,
        "blueprint_ref": _data(design.artifact_ref()),
        "reviewed_digest": design.canonical_digest,
        "reason": "Reviewed.",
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
    return _world(catalog.SCOPE, ports, prepare, stored, objects=lambda: case.content.objects, user_id=APPROVER)


def _family(scope: Any, ports: dict[str, Any], prepare: Prepare, objects: Any) -> World:
    return _world(scope, ports, prepare, lambda: _bodies(objects), objects=lambda: objects)


# Delegated submission.


def _delegated_world(root: Path, _door: str) -> World:
    """The delegated adapter of its own tests: its approval double, grant, capability and SEF-X client."""
    case = delegated.World(root)
    records = case.missions._records  # pyright: ignore[reportPrivateUsage]
    specification, test_plan = delegated.specification(), delegated.test_plan()
    records.append(delegated.scope(), specification)
    records.append(delegated.scope(), test_plan)
    author = {"principal_id": APPROVER, "actor_kind": "HUMAN"}
    request = delegated_parts.request(
        case.draft(),
        blueprint_ref=delegated.blueprint().artifact_ref(),
        blueprint_digest=delegated.blueprint().canonical_digest,
        created_by=author,
    )
    command = {
        "workspace_id": request.workspace_id,
        "mission_id": delegated.MISSION,
        "candidate_id": delegated.CANDIDATE,
        "request": _data(request),
        "specification_ref": _data(specification.artifact_ref()),
        "test_plan_ref": _data(test_plan.artifact_ref()),
        "use": _data(
            DelegatedUse(iteration_id="iteration-1", asset_refs=(delegated.ASSET,), currency="PLN", estimated_cost=1)
        ),
    }
    ports = {"records": records, "delegated": lambda _: case.adapter, "clock": case.clock}
    return _world(
        delegated.scope(),
        ports,
        _given(command),
        lambda: _record_bodies(records),
        objects=lambda: _objects(records),
        user_id=APPROVER,
    )


# Recorded run: report and value.


def _report_world(root: Path, _door: str) -> World:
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
    return _world(
        reporting.SCOPE,
        ports,
        _given(command),
        lambda: _record_bodies(case.records),
        objects=lambda: _objects(case.records),
    )


def _value_world(operation_id: str) -> Build:
    def build(root: Path, _door: str) -> World:
        case = value.delivery(root)
        request = case.request() if operation_id == "sfx.value_estimate" else case.handoff_request()
        records = case.world.records
        ports = {"records": records, "clock": lambda: at(5)}
        return _world(
            value.SCOPE,
            ports,
            _given(_data(request)),
            lambda: _record_bodies(records),
            objects=lambda: _objects(records),
        )

    return build


def _customer_map_world(operation_id: str) -> Build:
    def build(root: Path, _door: str) -> World:
        parts = customer_map_worlds.Parts(root)
        return _world(
            SCOPE,
            parts.ports(),
            lambda invoke, _: customer_map_worlds.PREPARED[operation_id](parts, invoke),
            lambda: _record_bodies(parts.records),
            objects=lambda: _objects(parts.records),
            user_id=customer_map_worlds.APPROVER,
            close=parts.close,
        )

    return build


# Operations seeded by the walk of one composed Studio (``serving.lifecycle_support``).


class _FrozenTimeProvider:
    """Test double of the time provider that stamps the platform human record."""

    @staticmethod
    def utc_now() -> datetime:
        return datetime.fromisoformat(studio_support.NOW)


class _FrozenTime(datetime):
    """Test double of the wall clock, so both worlds store the same instants."""

    @classmethod
    def now(cls, tz: tzinfo | None = None) -> _FrozenTime:
        return cls.fromisoformat(studio_support.NOW)


def _freeze() -> pytest.MonkeyPatch:
    """Fixes every clock the composed Studio reads, the checkpoint ids and the measured case runtimes."""
    patch = pytest.MonkeyPatch()
    for module in (composition, jobs_service, service_ports, decision_binding_application, decision_binding_service):
        patch.setattr(module, "datetime", _FrozenTime)
    patch.setattr(sfx_decisions, "SystemTimeProvider", _FrozenTimeProvider)
    ids = count(1)
    for module in (checkpoint_models, execution_identity):
        patch.setattr(module, "uuid4", lambda: UUID(int=next(ids) << 64))
    patch.setattr(sfx_incidents, "uuid4", lambda: UUID(int=next(ids) << 64))
    stopwatch = sfx_incidents.IncidentService.__init__.__kwdefaults__
    assert stopwatch is not None
    patch.setitem(stopwatch, "monotonic", lambda: 0.0)
    defaults = SandboxScenarioRunner.__init__.__kwdefaults__
    assert defaults is not None
    patch.setitem(defaults, "monotonic", lambda: 0.0)
    return patch


Seed = Callable[[studio_support.Studio], dict[str, Any]]


def _studio_world(
    seed: Seed, *, user_id: str = studio_support.OPERATOR, workspace_id: str = studio_support.WORKSPACE
) -> Build:
    """``seed`` walks the scenario and returns the command of the operation under test."""

    def build(root: Path, door: str) -> World:
        patch = _freeze()
        try:
            studio = studio_support.Studio(root, door=door)
            command = seed(studio)
            # A sealed request record states its own scope; a command names the workspace.
            if "schema_version" not in command:
                command = {"workspace_id": workspace_id, **command}
        except BaseException:
            patch.undo()
            raise
        records = studio.records
        return World(
            build_service_layer(studio.ports),
            lambda: _record_bodies(records),
            _given(command),
            patch.undo,
            studio_support.TENANT,
            workspace_id,
            user_id,
            lambda: _transitions(_objects(records)),
        )

    return build


def _seed_listing(body: dict[str, Any]) -> Seed:
    """An approved scenario on fresh stores, then the listing command."""

    def seed(studio: studio_support.Studio) -> dict[str, Any]:
        studio.walk_to("APPROVED")
        return body

    return seed


def _seed_statement(studio: studio_support.Studio) -> dict[str, Any]:
    """A specified scenario and the first statement of its newest summary."""
    studio.walk_to("SPECIFIED")
    [first, *_] = studio.on("sfx.read_statement_sources")["statements"]
    return _named({"version": 1, "list_name": first["list_name"], "entry_id": first["entry_id"]})


def _seed_recorded_run(operation_id: str) -> Seed:
    """An evaluated sandbox run, then the read that names it."""

    def seed(studio: studio_support.Studio) -> dict[str, Any]:
        studio.walk_to("SANDBOX_TESTED")
        [run] = studio.on("sfx.list_sandbox_runs")["runs"]
        if operation_id == "sfx.read_evidence":
            return _named({"evidence_ref": run["evidence_ref"]})
        return _named({"run_id": run["run_id"]})

    return seed


def _named(body: dict[str, Any]) -> dict[str, Any]:
    return {"scenario_id": studio_support.SCENARIO, **body}


def _job(studio: studio_support.Studio) -> dict[str, Any]:
    return _named({"job_id": studio.job_id()})


def _seed_blueprint(studio: studio_support.Studio) -> dict[str, Any]:
    studio.walk_to("SPECIFIED")
    studio.mission()
    versions = {"expected_version": 0, "specification_version": studio.specification["version"]}
    return _named({**studio.design_body(), **versions})


def _seed_approval(studio: studio_support.Studio) -> dict[str, Any]:
    studio.walk_to("BLUEPRINTED")
    return _named(studio.approval_body())


def _seed_pending(studio: studio_support.Studio) -> dict[str, Any]:
    studio.walk_to("BLUEPRINTED")
    return {}


def _seed_submission(studio: studio_support.Studio) -> dict[str, Any]:
    studio.walk_to("APPROVED")
    studio.plan()
    return {"request": studio.handoff()}


def _seed_run_job(studio: studio_support.Studio) -> dict[str, Any]:
    studio.walk_to("BUILDING")
    return _job(studio)


def _seed_safety(studio: studio_support.Studio) -> dict[str, Any]:
    studio.walk_to("BUILT")
    return _job(studio)


def _seed_sandbox(studio: studio_support.Studio) -> dict[str, Any]:
    studio.walk_to("BUILT")
    studio.on("sfx.check_safety", job_id=studio.job_id())
    plan = studio.test_plan
    reference = {
        "schema_id": c.ScenarioTestPlan.SCHEMA_ID,
        **{name: plan[name] for name in ("artifact_id", "version", "canonical_digest")},
    }
    return {**_job(studio), "run_id": "run-1", "test_plan_ref": reference}


def _seed_iteration(studio: studio_support.Studio) -> dict[str, Any]:
    studio.walk_to("BUILT")
    studio.sandbox()
    return _named(studio.iteration_body())


def _seed_evaluation(studio: studio_support.Studio) -> dict[str, Any]:
    studio.walk_to("BUILT")
    studio.sandbox()
    studio.seed_candidate()
    return _named({"acceptance_truth": studio.truth(), **studio.evaluation_body()})


def _seed_package_export(studio: studio_support.Studio) -> dict[str, Any]:
    studio.ports = replace(studio.ports, run_evidence=reporting.FakeEvidence(tenant_id=studio_support.TENANT))
    studio.client = api_client(studio.ports, door=studio.door)
    studio.walk_to("SANDBOX_TESTED")
    run = {"mission_id": studio_support.MISSION_ID, "candidate_id": "candidate-1", "run_id": studio.run_id}
    studio.on("sfx.run_report", blueprint_ref=studio.blueprint_ref, **run)
    return _named({"job_id": studio.job_id(), "scenario_origin": "SYNTHETIC", **run})


def _seed_qualification(studio: studio_support.Studio) -> dict[str, Any]:
    studio.walk_to("SANDBOX_TESTED")
    checks = [{"check_id": "HO-1", "status": "PASS", "evidence_ref": "evidence-review"}]
    return _named({"checks": checks, "verdict": "PASS", "limitations": [], **studio.evaluation_body()})


def _seed_certification(studio: studio_support.Studio) -> dict[str, Any]:
    studio.walk_to("SANDBOX_TESTED")
    studio.record_qualification()
    return _named(studio.certification_body())


def _seed_integration_plan(studio: studio_support.Studio) -> dict[str, Any]:
    studio.walk_to("APPROVED")
    return _named({**studio.integration_body(), "expected_version": 0})


def _seed_dossier(studio: studio_support.Studio) -> dict[str, Any]:
    studio.walk_to("SANDBOX_CERTIFIED")
    return studio.dossier_body()


def _seed_export_approval(studio: studio_support.Studio) -> dict[str, Any]:
    studio.walk_to("SANDBOX_CERTIFIED")
    studio.assemble()
    return _named(studio.export_body())


def _seed_export(studio: studio_support.Studio) -> dict[str, Any]:
    studio.walk_to("SANDBOX_CERTIFIED")
    studio.assemble()
    dossier_ref = studio.export_body()["dossier_ref"]
    approval = studio.export()
    return _data(
        DossierExportRequest.sealed(
            tenant_id=studio_support.TENANT,
            workspace_id=studio_support.WORKSPACE,
            scenario_id=studio_support.SCENARIO,
            dossier_ref=dossier_ref,
            approval=c.ScenarioApprovalRef.model_validate_json(json.dumps(approval)),
        )
    )


def _seed_grant(studio: studio_support.Studio) -> dict[str, Any]:
    studio.walk_to("APPROVED")
    mission = MissionStore(studio.records).mission(
        studio_support.SCOPE, studio_support.SCENARIO, studio_support.MISSION_ID
    )
    assert mission is not None
    start = datetime.fromisoformat(studio_support.NOW)
    envelope = autonomy.AutonomyEnvelope.sealed(
        tenant_id=studio_support.TENANT,
        mission_id=studio_support.MISSION_ID,
        goal_digest=mission.goal_digest,
        blueprint_digest_pin=studio.blueprint["canonical_digest"],
        approval_ref=studio.approval["binding_id"],
        max_iterations=3,
        max_parallel_candidates=2,
        cost_budget={"currency": "PLN", "max_amount": 100},
        mission_deadline=start + timedelta(hours=8),
        allowed_asset_refs=[autonomy.ASSET],
        allowed_effect_classes=["SANDBOX_RUN"],
        deny_egress=True,
        stop_on_stagnation_rounds=2,
    )
    return _data(
        GrantRequest.sealed(
            tenant_id=studio_support.TENANT,
            scenario_id=studio_support.SCENARIO,
            envelope=envelope,
            approval=c.ScenarioApprovalRef.model_validate_json(json.dumps(studio.approval)),
            blueprint_ref=studio.blueprint_ref,
            proposed_by=autonomy.AGENT,
            expires_at=start + timedelta(hours=4),
        )
    )


def _agentic(studio: studio_support.Studio) -> _Agentic:
    """The SEF-X doubles of the delivery tests over an approved, planned scenario."""
    studio.walk_to("APPROVED")
    studio.plan()
    ports = studio.ports
    assert ports.records is not None and ports.approvals is not None
    agentic = _Agentic.__new__(_Agentic)
    agentic.studio = studio
    agentic.client = SefClient()
    agentic.adapter = AgenticEngineeringAdapter(
        approvals=RecordedBlueprintApprovals(ports.records, ports.approvals),
        ledger=Ledger(),
        settings=AgenticEngineeringSettings(enabled=True),
        client=agentic.client,
        gates=Gates(),
    )
    agentic._use(agentic.adapter)  # pyright: ignore[reportPrivateUsage]
    return agentic


def _plan_refs(studio: studio_support.Studio) -> dict[str, Any]:
    schemas = {
        "specification_ref": (studio.specification, c.BusinessScenarioSpecification.SCHEMA_ID),
        "test_plan_ref": (studio.test_plan, c.ScenarioTestPlan.SCHEMA_ID),
    }
    return {
        name: {"schema_id": schema, **{key: record[key] for key in ("artifact_id", "version", "canonical_digest")}}
        for name, (record, schema) in schemas.items()
    }


def _seed_draft(studio: studio_support.Studio) -> dict[str, Any]:
    _agentic(studio)
    return _named(
        {"approval_ref": studio.approval["binding_id"], "blueprint_ref": studio.blueprint_ref, **_plan_refs(studio)}
    )


def _seed_agentic_submission(studio: studio_support.Studio) -> dict[str, Any]:
    request = _agentic(studio)._request()  # pyright: ignore[reportPrivateUsage]
    return {"request": _data(request), **_plan_refs(studio)}


def _seed_delivery(studio: studio_support.Studio) -> dict[str, Any]:
    agentic = _Agentic(studio)
    agentic.answer("failed")
    assert isinstance(agentic.client.read_delivery, MagicMock)
    return agentic.verify_body()


# Model configuration (SFP-S13-09): the caller holds the admin role; no provider is called.

_MODEL_ADMIN = "user-admin"
_CONNECTION = {"connection_id": "local", "provider": "ollama", "data_classes": ["INTERNAL"]}


def _configured(operation_id: str, body: dict[str, Any]) -> Seed:
    """A connection stored by an admin, then the command of ``operation_id``."""

    def seed(studio: studio_support.Studio) -> dict[str, Any]:
        studio.ports = replace(studio.ports, model_factory=lambda _profile, _secrets: ScriptedLLM())
        assert studio.ports.memberships is not None
        studio.ports.memberships.create(
            CreateWorkspaceMembershipCommand(
                tenant_id=studio_support.TENANT,
                workspace_id=studio_support.WORKSPACE,
                membership_id="membership-admin",
                principal_id=_MODEL_ADMIN,
                role=WorkspaceMembershipRole.ADMIN,
                status=MembershipStatus.ACTIVE,
            )
        )
        if operation_id != "sfx.model_configure":
            change = {"action": "SET_CONNECTION", "expected_version": 0, "connection": _CONNECTION}
            studio.ok("sfx.model_configure", _MODEL_ADMIN, **change)
        return dict(body)

    return seed


def _model_world(operation_id: str, body: dict[str, Any]) -> Build:
    return _studio_world(_configured(operation_id, body), user_id=_MODEL_ADMIN)


#: operation -> world seeded on fresh stores.
WORLDS: dict[str, Build] = {
    "sfx.customer_model_read": _studio_world(register_worlds.seed_model_read),
    "sfx.customer_model_decide": _studio_world(register_worlds.seed_term_decision, user_id=studio_support.APPROVER),
    "sfx.regeneration_freeze": _studio_world(register_worlds.seed_freeze),
    "sfx.regeneration_read": _studio_world(register_worlds.seed_expectations_read),
    "sfx.regeneration_judge": _studio_world(register_worlds.seed_judge, user_id=studio_support.APPROVER),
    "sfx.data_holding_read": _studio_world(register_worlds.seed_holding),
    "sfx.data_processing_delete": _studio_world(register_worlds.seed_holding),
    "sfx.data_deletion_verify": _studio_world(register_worlds.seed_deleted),
    "sfx.takeover_take": _studio_world(register_worlds.seed_takeover),
    "sfx.takeover_read": _studio_world(register_worlds.seed_takeover_read),
    "sfx.links_propose": _studio_world(register_worlds.seed_link_proposals),
    "sfx.links_read": _studio_world(register_worlds.seed_link_read),
    "sfx.links_confirm": _studio_world(register_worlds.seed_link_confirm, user_id=studio_support.APPROVER),
    "sfx.deployment_suspend": _studio_world(register_worlds.seed_suspend),
    "sfx.handover_publish": _studio_world(register_worlds.seed_publish),
    "sfx.handover_withdraw": _studio_world(register_worlds.seed_published, user_id=studio_support.APPROVER),
    "sfx.handover_read_result": _studio_world(register_worlds.seed_result_read),
    "sfx.handover_receipts": _studio_world(register_worlds.seed_receipts),
    "sfx.register_read": _studio_world(register_worlds.seed_register),
    "sfx.register_declare_owner": _studio_world(register_worlds.seed_owner),
    "sfx.register_declare_use": _studio_world(register_worlds.seed_declaration),
    "sfx.register_read_use": _studio_world(register_worlds.seed_read_use),
    "sfx.register_approve_use": _studio_world(register_worlds.seed_use_approval, user_id=studio_support.APPROVER),
    "sfx.model_configuration": _model_world("sfx.model_configuration", {}),
    "sfx.model_configure": _model_world(
        "sfx.model_configure", {"action": "SET_CONNECTION", "expected_version": 0, "connection": _CONNECTION}
    ),
    "sfx.model_test": _model_world("sfx.model_test", {"connection_id": "local", "model": "llama3.1:8b"}),
    "sfx.open_session": _session_world(lambda _, door: sample("sfx.open_session", door)),  # type: ignore[arg-type]
    "sfx.save_session": _session_world(_opened),
    "sfx.resume_session": _session_world(_saved),
    "sfx.show_job": _job_world(_submitted),
    "sfx.list_scenarios": _studio_world(_seed_listing({})),
    "sfx.list_approvals": _studio_world(_seed_listing(_named({}))),
    "sfx.list_rejections": _studio_world(_seed_listing({})),
    "sfx.list_pending_approvals": _studio_world(_seed_pending),
    "sfx.read_approval_package": _studio_world(_seed_listing(_named({"version": 1}))),
    "sfx.list_artifacts": _studio_world(_seed_listing(_named({}))),
    "sfx.list_versions": _studio_world(
        _seed_listing(_named({"artifact_id": f"sfx:{studio_support.SCENARIO}:blueprint"}))
    ),
    "sfx.read_version": _studio_world(
        _seed_listing(_named({"artifact_id": f"sfx:{studio_support.SCENARIO}:blueprint", "version": 1}))
    ),
    "sfx.diff_blueprint": _studio_world(_seed_listing(_named({"from_version": 1, "to_version": 1}))),
    "sfx.list_sandbox_runs": _studio_world(_seed_listing(_named({}))),
    "sfx.list_missions": _studio_world(_seed_listing(_named({}))),
    "sfx.list_candidates": _studio_world(_seed_listing(_named({}))),
    "sfx.read_evidence": _studio_world(_seed_recorded_run("sfx.read_evidence")),
    "sfx.read_rule_checks": _studio_world(_seed_recorded_run("sfx.read_rule_checks")),
    "sfx.read_steps": _studio_world(_seed_listing(_named({}))),
    "sfx.compare_versions": _studio_world(
        _seed_listing(
            _named({"artifact_id": f"sfx:{studio_support.SCENARIO}:blueprint", "from_version": 1, "to_version": 1})
        )
    ),
    "sfx.open_scenario": _product_world(lambda _, door: sample("sfx.open_scenario", door)),  # type: ignore[arg-type]
    "sfx.intake_sources": _product_world(lambda invoke, door: _problem(invoke, door, "sfx.intake_sources")),
    "sfx.discovery_turn": _product_world(lambda invoke, door: _problem(invoke, door, "sfx.discovery_turn")),
    "sfx.store_specification": _product_world(_to_specify),
    "sfx.confirm_assumption": _studio_world(_seed_assumption),
    "sfx.confirm_statement": _studio_world(_seed_statement),
    "sfx.edit_discovery": _product_world(_started("sfx.edit_discovery")),
    "sfx.read_interview": _product_world(_started("sfx.read_interview")),
    "sfx.preview_specification": _product_world(_to_preview),
    "sfx.read_statement_sources": _studio_world(_seed_listing(_named({}))),
    "sfx.store_mission": _product_world(_to_lock),
    "sfx.lifecycle_read": _product_world(lambda invoke, door: _problem(invoke, door, "sfx.lifecycle_read")),
    "sfx.declare_metrics": _candidate_world("sfx.declare_metrics"),
    "sfx.compare_candidates": _candidate_world("sfx.compare_candidates"),
    "sfx.show_verdict": _candidate_world("sfx.show_verdict"),
    "sfx.list_metric_declarations": _studio_world(_seed_listing(_named({}))),
    "sfx.list_comparisons": _studio_world(_seed_listing(_named({}))),
    "sfx.read_comparison": _candidate_world("sfx.read_comparison"),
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
        for operation_id in (
            "sfx.catalog_list",
            "sfx.catalog_lookup",
            "sfx.catalog_list_package",
            "sfx.catalog_set_state",
            "sfx.scenario_clone",
        )
    },
    **{
        operation_id: family_worlds.build(operation_id, _family)
        for operation_id in ("sfx.family_instantiate", "sfx.family_reuse_measure", "sfx.family_reuse_read")
    },
    "sfx.submit_engineering": _studio_world(_seed_submission),
    "sfx.run_job": _studio_world(_seed_run_job),
    "sfx.check_safety": _studio_world(_seed_safety),
    "sfx.run_sandbox": _studio_world(_seed_sandbox),
    "sfx.record_iteration": _studio_world(_seed_iteration),
    "sfx.evaluate_run": _studio_world(_seed_evaluation),
    "sfx.record_qualification": _studio_world(_seed_qualification),
    "sfx.certify_sandbox": _studio_world(_seed_certification, user_id=studio_support.APPROVER),
    "sfx.store_blueprint": _studio_world(_seed_blueprint),
    "sfx.approve_blueprint": _studio_world(_seed_approval, user_id=studio_support.APPROVER),
    "sfx.reject_blueprint": _studio_world(_seed_approval, user_id=studio_support.APPROVER),
    "sfx.store_integration_plan": _studio_world(_seed_integration_plan),
    "sfx.dossier_assemble": _studio_world(_seed_dossier),
    "sfx.approve_dossier_export": _studio_world(_seed_export_approval, user_id=studio_support.RELEASER),
    "sfx.dossier_export": _studio_world(_seed_export, user_id=studio_support.RELEASER),
    "sfx.autonomy_record": _studio_world(_seed_grant, user_id=studio_support.APPROVER),
    "sfx.prepare_engineering_draft": _studio_world(_seed_draft),
    "sfx.submit_agentic_handoff": _studio_world(_seed_agentic_submission, user_id=studio_support.APPROVER),
    "sfx.verify_delivery": _studio_world(_seed_delivery, user_id=studio_support.APPROVER),
    "sfx.plan_tests": _planning_world,
    "sfx.submit_delegated": _delegated_world,
    "sfx.run_report": _report_world,
    "sfx.export_package": _studio_world(_seed_package_export),
    "sfx.value_estimate": _value_world("sfx.value_estimate"),
    "sfx.value_handoff": _value_world("sfx.value_handoff"),
    **{name: _customer_map_world(name) for name in customer_map_worlds.PREPARED},
}

#: Operations this composition only refuses: the refusal and the untouched store are compared.
#: Resume needs an activated grant, and the composed Studio wires no autonomy activation.
REFUSED: tuple[str, ...] = ("sfx.mission_resume",)

#: Core operations read one artifact and write nothing.
READ_ONLY: tuple[str, ...] = ("sfx.validate", "sfx.show", "sfx.canonicalize")
