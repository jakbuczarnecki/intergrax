# © Artur Czarnecki. All rights reserved.

"""Test-only fixtures of the SFX persistence tests (reference scenario REF-1)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from agents.scenario_factory.contracts import ScenarioBlueprint, ScenarioLifecycleRecord, SfxSessionState
from agents.scenario_factory.persistence import (
    CandidateIteration,
    MissionRecord,
    SfxArtifactStore,
    SfxScope,
    sfx_artifact_id,
)
from intergrax.collaborative_work.content_storage import ObjectStorageArtifactContentStore
from intergrax.collaborative_work.in_memory_repository import (
    InMemoryCollaborativeDecisionBindingRepository,
    InMemoryWorkItemRepository,
    open_in_memory_artifact_repositories,
)
from intergrax.collaborative_work.sqlite_repository import (
    SQLiteArtifactPublicationRepository,
    SQLiteCollaborativeDecisionBindingRepository,
    SQLiteCollaborativeWorkStore,
    SQLiteWorkArtifactRepository,
    SQLiteWorkArtifactVersionRepository,
    SQLiteWorkItemRepository,
)
from intergrax.integrations.contracts.object_storage import PresignedUrlMethod, StoredObject
from intergrax.runtime.nexus.session.in_memory_session_storage import InMemorySessionStorage
from intergrax.runtime.nexus.session.session_manager import SessionManager
from intergrax.runtime.nexus.session.sqlite_session_storage import SQLiteSessionStorage

SCOPE = SfxScope("tenant-a", "workspace-a")
OTHER_TENANT = SfxScope("tenant-b", "workspace-a")
OTHER_WORKSPACE = SfxScope("tenant-a", "workspace-b")
FOREIGN_SCOPES = (OTHER_TENANT, OTHER_WORKSPACE)
SCENARIO = "ref1"
WORK_ITEM = "work-item-ref1"
PRINCIPAL = {"principal_id": "user-1", "actor_kind": "HUMAN"}
_START = datetime(2026, 1, 1, tzinfo=UTC)


def at(minute: int) -> datetime:
    return _START + timedelta(minutes=minute)


class DictObjectStorage:
    """Test double of ``ConditionalObjectStorage``; the platform ships no local backend."""

    def __init__(self) -> None:
        self.objects: dict[str, StoredObject] = {}

    def put(
        self,
        key: str,
        body: bytes,
        *,
        content_type: str = "application/octet-stream",
        metadata: Mapping[str, str] | None = None,
    ) -> None:
        self.objects[key] = StoredObject(key=key, body=body, content_type=content_type)

    def put_if_absent(
        self,
        key: str,
        body: bytes,
        *,
        content_type: str = "application/octet-stream",
        metadata: Mapping[str, str] | None = None,
    ) -> bool:
        if key in self.objects:
            return False
        self.put(key, body, content_type=content_type)
        return True

    def get(self, key: str) -> StoredObject | None:
        return self.objects.get(key)

    def delete(self, key: str) -> None:
        self.objects.pop(key, None)

    def presigned_url(
        self,
        key: str,
        *,
        expires_in_seconds: int = 3600,
        method: PresignedUrlMethod = "GET",
    ) -> str:
        raise NotImplementedError("the test double issues no URL")

    def close(self) -> None:
        self.objects.clear()


@dataclass
class Backend:
    records: SfxArtifactStore
    sessions: SessionManager
    content: DictObjectStorage
    bindings: Any


class Platform:
    """Platform stores of one backend; ``open()`` again models a process restart."""

    def __init__(self, kind: str, root: Path) -> None:
        self._kind = kind
        self._root = root
        self._objects = DictObjectStorage()
        self._memory: tuple[Any, ...] | None = None
        self._stores: list[SQLiteCollaborativeWorkStore] = []

    def open(self) -> Backend:
        if self._kind == "sqlite":
            store = SQLiteCollaborativeWorkStore(str(self._root / "cw.sqlite"))
            self._stores.append(store)
            work_items: Any = SQLiteWorkItemRepository(store)
            artifacts: Any = SQLiteWorkArtifactRepository(store)
            versions: Any = SQLiteWorkArtifactVersionRepository(store)
            publication: Any = SQLiteArtifactPublicationRepository(store)
            bindings: Any = SQLiteCollaborativeDecisionBindingRepository(store)
            sessions: Any = SQLiteSessionStorage(str(self._root / "sessions.sqlite"))
        else:
            if self._memory is None:
                memory = open_in_memory_artifact_repositories()
                self._memory = (
                    InMemoryWorkItemRepository(),
                    memory.artifact,
                    memory.version,
                    memory.publication,
                    InMemoryCollaborativeDecisionBindingRepository(),
                    InMemorySessionStorage(),
                )
            work_items, artifacts, versions, publication, bindings, sessions = self._memory
        records = SfxArtifactStore(
            work_items=work_items,
            artifacts=artifacts,
            versions=versions,
            publication=publication,
            content=ObjectStorageArtifactContentStore(self._objects),
            decision_bindings=bindings,
        )
        return Backend(
            records=records,
            sessions=SessionManager(sessions),
            content=self._objects,
            bindings=bindings,
        )

    def close(self) -> None:
        for store in self._stores:
            store.close()


def open_scenario(records: SfxArtifactStore) -> None:
    records.open_scenario(SCOPE, work_item_id=WORK_ITEM, principal_id="user-1", at=at(0))


def _envelope(artifact_id: str, version: int) -> dict[str, Any]:
    return {
        "tenant_id": SCOPE.tenant_id,
        "workspace_id": SCOPE.workspace_id,
        "work_item_id": WORK_ITEM,
        "scenario_id": SCENARIO,
        "artifact_id": artifact_id,
        "version": version,
        "created_at": at(version),
        "created_by": PRINCIPAL,
    }


def blueprint(version: int = 1, slug: str = "ref1") -> ScenarioBlueprint:
    ref = {"artifact_id": "sfx:ref1:spec", "version": 1, "canonical_digest": "sha256:" + "1" * 64}
    return ScenarioBlueprint.sealed(
        **_envelope(sfx_artifact_id(SCENARIO, "blueprint"), version),
        specification_ref={"schema_id": "sfx.business_scenario_specification.v1", **ref},
        resolution_report_ref={"schema_id": "sfx.capability_resolution_report.v1", **ref},
        scenario_slug=slug,
        workspace_path="applications/ref1_scenario_application/",
        capability_bindings=[
            {
                "binding_id": "b1",
                "requirement_id": "r1",
                "capability_id": "c1",
                "resolution": "REUSE_AS_IS",
                "configuration_ref": None,
            }
        ],
        agents=[],
        tool_allowlist=[],
        integration_plan_ref=None,
        test_plan_ref=None,
        authority_level="L2",
        environment_profile="LAB",
    )


def lifecycle(
    previous: ScenarioLifecycleRecord | None,
    to: str,
    **changes: Any,
) -> ScenarioLifecycleRecord:
    number = 1 if previous is None else previous.sequence + 1
    fields: dict[str, Any] = {
        **_envelope(sfx_artifact_id(SCENARIO, "lifecycle"), number),
        "event_kind": "TRANSITION",
        "sequence": number,
        "previous_record_digest": None if previous is None else previous.canonical_digest,
        "from_state": None if previous is None else previous.to,
        "to": to,
        "actor": PRINCIPAL,
        "intervention_class": "AUTOMATED",
        "subject_artifact_ref": None,
        "evidence_refs": [],
        "decision_binding_ref": None,
        "engineering_job_ref": None,
        "legacy_lifecycle_projection": None,
        "reason": None,
    }
    fields.update(changes)
    return ScenarioLifecycleRecord.sealed(**fields)


def session_state(version: int, *, session_id: str = "chat-1", refs: tuple[Any, ...] = ()) -> SfxSessionState:
    return SfxSessionState.sealed(
        **_envelope(sfx_artifact_id(SCENARIO, "session-state"), version),
        chat_session_id=session_id,
        door="CLI",
        current_stage="DESIGN",
        lifecycle_state_snapshot="SPECIFIED",
        active_artifact_refs=list(refs),
        pending_question_ids=["q1"],
        resume_cursor=f"cursor-{version}",
    )


def mission(phase: str = "ITERATING", *, champion: str | None = None, minute: int = 1) -> MissionRecord:
    return MissionRecord.sealed(
        tenant_id=SCOPE.tenant_id,
        workspace_id=SCOPE.workspace_id,
        scenario_id=SCENARIO,
        mission_id="mission-1",
        lifecycle_phase=phase,
        execution_mode="ASSISTED",
        goal_digest="sha256:" + "a" * 64,
        acceptance_suite_digest="sha256:" + "b" * 64,
        champion_candidate_id=champion,
        created_at=at(minute),
        created_by="user-1",
    )


def iteration(candidate: str, revision: int, phase: str = "PLAN") -> CandidateIteration:
    bound = {} if phase == "PLAN" else {"engineering_job_id": "job-1", "handoff_request_ref": "handoff-1"}
    return CandidateIteration.sealed(
        mission_id="mission-1",
        candidate_id=candidate,
        candidate_revision=revision,
        phase=phase,
        goal_digest="sha256:" + "a" * 64,
        **bound,
    )
