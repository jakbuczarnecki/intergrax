# © Artur Czarnecki. All rights reserved.

"""The versions of one workspace's configuration over the SFX artifact store; the history is the versions."""

from __future__ import annotations

from datetime import datetime
from typing import Final

from ..contracts import PrincipalRef
from ..persistence import SfxArtifactStore, SfxScope, sfx_artifact_id
from ..persistence.errors import SfxConflict
from ..persistence.scope import MODEL_CONFIGURATION_KIND, MODEL_CONFIGURATION_WORK_ITEM
from .contracts import ChangeKind, ModelConfigurationRecord, ModelConnection, PurposeAssignment
from .errors import ModelConfigurationError

_SCENARIO: Final = MODEL_CONFIGURATION_WORK_ITEM
_ARTIFACT: Final = sfx_artifact_id(_SCENARIO, MODEL_CONFIGURATION_KIND)


def _stale() -> ModelConfigurationError:
    return ModelConfigurationError(
        "sfx.model.version_conflict", "the configuration has changed meanwhile; read it again and repeat the change"
    )


class ModelConfigurationStore:
    def __init__(self, records: SfxArtifactStore) -> None:
        self._records = records

    def current(self, scope: SfxScope) -> ModelConfigurationRecord | None:
        return self._records.current(scope, _ARTIFACT, ModelConfigurationRecord)

    def history(self, scope: SfxScope) -> tuple[ModelConfigurationRecord, ...]:
        return self._records.history(scope, _ARTIFACT, ModelConfigurationRecord)

    def append(
        self,
        scope: SfxScope,
        *,
        expected_version: int,
        connections: tuple[ModelConnection, ...],
        assignments: tuple[PurposeAssignment, ...],
        change: ChangeKind,
        target: str,
        actor: PrincipalRef,
        at: datetime,
    ) -> ModelConfigurationRecord:
        """The next version, only when the caller saw the current one."""
        record = ModelConfigurationRecord.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=MODEL_CONFIGURATION_WORK_ITEM,
            scenario_id=_SCENARIO,
            artifact_id=_ARTIFACT,
            version=expected_version + 1,
            created_at=at.isoformat(),
            created_by=actor,
            connections=connections,
            assignments=assignments,
            change=change,
            changed_target=target,
        )
        if self._records.current_version_number(scope, _ARTIFACT) != expected_version:
            raise _stale()
        self._open_container(scope, actor, at)
        try:
            self._records.append_envelope(scope, record)
        except SfxConflict:
            raise _stale() from None
        return record

    def _open_container(self, scope: SfxScope, actor: PrincipalRef, at: datetime) -> None:
        try:
            self._records.open_scenario(
                scope, work_item_id=MODEL_CONFIGURATION_WORK_ITEM, principal_id=actor.principal_id, at=at
            )
        except SfxConflict:
            self._records.require_work_item(scope, MODEL_CONFIGURATION_WORK_ITEM)
