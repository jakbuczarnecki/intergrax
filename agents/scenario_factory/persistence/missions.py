# © Artur Czarnecki. All rights reserved.

"""Mission and candidate iteration revisions as Collaborative Work artifact versions."""

from __future__ import annotations

from datetime import datetime

from .artifacts import SfxArtifactStore
from .contracts import CandidateIteration, MissionRecord
from .errors import SfxConflict, SfxNotFound, SfxScopeViolation
from .scope import ITERATION_KIND, MISSION_KIND, SfxScope, sfx_artifact_id


class MissionStore:
    def __init__(self, records: SfxArtifactStore) -> None:
        self._records = records

    def append_mission(
        self,
        scope: SfxScope,
        record: MissionRecord,
        *,
        work_item_id: str,
        expected_version: int,
    ) -> int:
        """Publish the next mission revision; ``expected_version`` is the one read (0 = new)."""
        scope.require(tenant_id=record.tenant_id, workspace_id=record.workspace_id)
        artifact_id = sfx_artifact_id(record.scenario_id, MISSION_KIND, record.mission_id)
        version = expected_version + 1
        self._records.publish(
            scope,
            record,
            work_item_id=work_item_id,
            artifact_id=artifact_id,
            version=version,
            at=datetime.fromisoformat(record.created_at),
            principal_id=record.created_by,
        )
        return version

    def mission_version(self, scope: SfxScope, scenario_id: str, mission_id: str) -> int:
        return self._records.current_version_number(scope, sfx_artifact_id(scenario_id, MISSION_KIND, mission_id))

    def mission(self, scope: SfxScope, scenario_id: str, mission_id: str) -> MissionRecord | None:
        artifact_id = sfx_artifact_id(scenario_id, MISSION_KIND, mission_id)
        return self._records.current(scope, artifact_id, MissionRecord)

    def mission_history(self, scope: SfxScope, scenario_id: str, mission_id: str) -> tuple[MissionRecord, ...]:
        artifact_id = sfx_artifact_id(scenario_id, MISSION_KIND, mission_id)
        return self._records.history(scope, artifact_id, MissionRecord)

    def append_iteration(
        self,
        scope: SfxScope,
        record: CandidateIteration,
        *,
        scenario_id: str,
        work_item_id: str,
        principal_id: str,
        at: datetime,
    ) -> None:
        """Publish ``candidate_revision``; an existing or skipped revision is a conflict."""
        mission = self.mission(scope, scenario_id, record.mission_id)
        if mission is None:
            raise SfxNotFound("mission does not exist in the caller scope")
        if mission.goal_digest is not None and mission.goal_digest != record.goal_digest:
            raise SfxConflict("iteration goal differs from the locked mission goal")
        self._records.publish(
            scope,
            record,
            work_item_id=work_item_id,
            artifact_id=sfx_artifact_id(scenario_id, ITERATION_KIND, record.mission_id, record.candidate_id),
            version=record.candidate_revision,
            at=at,
            principal_id=principal_id,
        )

    def candidate_history(
        self,
        scope: SfxScope,
        scenario_id: str,
        mission_id: str,
        candidate_id: str,
    ) -> tuple[CandidateIteration, ...]:
        artifact_id = sfx_artifact_id(scenario_id, ITERATION_KIND, mission_id, candidate_id)
        records = self._records.history(scope, artifact_id, CandidateIteration)
        for number, record in enumerate(records, start=1):
            if (record.mission_id, record.candidate_id, record.candidate_revision) != (
                mission_id,
                candidate_id,
                number,
            ):
                raise SfxScopeViolation("iteration record does not match its artifact")
        return records

    def candidate_ids(
        self,
        scope: SfxScope,
        scenario_id: str,
        mission_id: str,
        *,
        work_item_id: str,
    ) -> tuple[str, ...]:
        prefix = sfx_artifact_id(scenario_id, ITERATION_KIND, mission_id) + ":"
        found = self._records.artifact_ids(scope, work_item_id)
        return tuple(sorted(item.removeprefix(prefix) for item in found if item.startswith(prefix)))
