# © Artur Czarnecki. All rights reserved.

"""Seeded worlds for PC-4: the same operation on fresh stores, one world per door.

Clock and ids are fixed. Stores and the hand-off port are the reference doubles of the
Tier-2 tests; an operation without a world is listed with its reason and reported not run.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agents.scenario_factory import contracts as c
from agents.scenario_factory.jobs import EngineeringJobService
from agents.scenario_factory.persistence import ScenarioCheckpointStore, ScenarioSessionStore, sfx_artifact_id
from agents.scenario_factory.services import SfxServiceLayer
from agents.scenario_factory.services.operations import build_service_layer
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.tests.jobs.test_job_lifecycle import _Port
from agents.scenario_factory.tests.parity.samples import AUTHOR, sample
from agents.scenario_factory.tests.persistence.support import (
    SCENARIO,
    SCOPE,
    Platform,
    at,
    blueprint,
    open_scenario,
)
from agents.scenario_factory.tests.ref1_fixtures import payloads
from intergrax.collaborative_work.in_memory_repository import (
    InMemoryAssignmentRepository,
    InMemoryWorkItemExecutionLinkRepository,
)
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.queueing.providers.document_store.document_store_task_queue import DocumentStoreTaskQueue
from intergrax.queueing.worker.retry_policy import RetryPolicy
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore

_SCENARIO_COMMAND = {"workspace_id": SCOPE.workspace_id, "scenario_id": SCENARIO}

Invoke = Callable[[str, dict[str, Any]], dict[str, Any]]


@dataclass
class World:
    layer: SfxServiceLayer
    #: Stored bytes and port effects, comparable between two worlds.
    stored: Callable[[], Any]
    close: Callable[[], None]


def without_door(value: Any) -> Any:
    """SFX-CON-12 stores the door in the session state, so only it and the digest differ by door."""
    if isinstance(value, dict):
        return {k: without_door(v) for k, v in value.items() if k not in ("door", "canonical_digest")}
    if isinstance(value, list):
        return [without_door(item) for item in value]
    return value


def session_world(root: Path) -> World:
    platform = Platform("memory", root)
    backend = platform.open()
    open_scenario(backend.records)
    layer = build_service_layer(SfxPorts(sessions=ScenarioSessionStore(backend.sessions, backend.records)))

    def stored() -> Any:
        bodies = (without_door(json.loads(item.body)) for item in backend.content.objects.values())
        return sorted(json.dumps(body, sort_keys=True) for body in bodies)

    return World(layer, stored, platform.close)


def job_world(root: Path) -> World:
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
    ports = SfxPorts(
        records=backend.records,
        jobs=jobs,
        job_worker_principal_id="worker-1",
        workspace_root=root / "workspaces",
        clock=lambda: at(5),
    )

    def stored() -> Any:
        objects = {key: item.body for key, item in backend.content.objects.items()}
        return objects, port.calls, port.effects

    return World(build_service_layer(ports), stored, platform.close)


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


def _opened(invoke: Invoke, door: str) -> dict[str, Any]:
    invoke("sfx.open_session", sample("sfx.open_session", door))  # type: ignore[arg-type]
    return sample("sfx.save_session", door)  # type: ignore[arg-type]


def _saved(invoke: Invoke, door: str) -> dict[str, Any]:
    invoke("sfx.save_session", _opened(invoke, door))
    return _SCENARIO_COMMAND


#: operation -> (world, prerequisites run through the same door, returning the operation input).
WORLDS: dict[str, tuple[Callable[[Path], World], Callable[[Invoke, str], dict[str, Any]]]] = {
    "sfx.open_session": (session_world, lambda _, door: sample("sfx.open_session", door)),  # type: ignore[arg-type]
    "sfx.save_session": (session_world, _opened),
    "sfx.resume_session": (session_world, _saved),
    "sfx.submit_engineering": (job_world, lambda _, __: _handoff_request()),
    "sfx.show_job": (job_world, _submitted),
    "sfx.run_job": (job_world, _submitted),
}

_APPROVAL = "needs a recorded human approval over one Collaborative Work store; no shared test composition exists"
_BUILT = "needs a delivered scaffold tree with safety, sandbox and evaluation services composed over one store"

NO_WORLD: dict[str, str] = {
    "sfx.approve_blueprint": _APPROVAL,
    "sfx.plan_tests": _APPROVAL,
    "sfx.check_safety": _BUILT,
    "sfx.run_sandbox": _BUILT,
    "sfx.evaluate_run": _BUILT,
    "sfx.show_verdict": _BUILT,
    "sfx.prepare_engineering_draft": _APPROVAL,
    "sfx.submit_agentic_handoff": _APPROVAL,
}

#: Core operations read one artifact and write nothing.
READ_ONLY: tuple[str, ...] = ("sfx.validate", "sfx.show", "sfx.canonicalize")
