# © Artur Czarnecki. All rights reserved.

"""SFX sessions over ``SessionManager`` and resume from SFX-CON-12 ``SfxSessionState``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from intergrax.memory.contracts.chat_session import ChatSession
from intergrax.runtime.nexus.session.session_manager import SessionManager

from agents.scenario_factory.contracts import SfxSessionState

from .artifacts import SfxArtifactStore
from .errors import SfxConflict, SfxNotFound, SfxScopeViolation
from .scope import (
    CATALOG_WORK_ITEM,
    CUSTOMER_MODEL_WORK_ITEM,
    MODEL_CONFIGURATION_WORK_ITEM,
    SESSION_STATE_KIND,
    SfxScope,
    sfx_artifact_id,
)

SCENARIO_METADATA_KEY = "sfx_scenario_id"
WORK_ITEM_METADATA_KEY = "work_item_id"


@dataclass(frozen=True, slots=True)
class ResumedSession:
    """What any door needs to continue; the conversation is read from ``SessionManager``."""

    state: SfxSessionState
    session: ChatSession


class ScenarioSessionStore:
    def __init__(
        self,
        sessions: SessionManager | Callable[[], SessionManager],
        records: SfxArtifactStore,
    ) -> None:
        """A factory serves a storage bound to its creating thread: one manager per operation."""
        self._sessions = sessions
        self._records = records

    def _manager(self) -> SessionManager:
        sessions = self._sessions
        return sessions if isinstance(sessions, SessionManager) else sessions()

    async def open(
        self,
        scope: SfxScope,
        *,
        session_id: str,
        scenario_id: str,
        work_item_id: str,
        user_id: str,
    ) -> ChatSession:
        sfx_artifact_id(scenario_id, SESSION_STATE_KIND)
        if work_item_id in (CATALOG_WORK_ITEM, MODEL_CONFIGURATION_WORK_ITEM, CUSTOMER_MODEL_WORK_ITEM):
            raise SfxScopeViolation("this work item is reserved")
        self._records.require_work_item(scope, work_item_id)
        # Some storages overwrite on create, so an existing session is refused here.
        sessions = self._manager()
        if await sessions.get_session(tenant_id=scope.tenant_id, session_id=session_id) is not None:
            raise SfxConflict("session already exists")
        return await sessions.create_session(
            tenant_id=scope.tenant_id,
            session_id=session_id,
            user_id=user_id,
            workspace_id=scope.workspace_id,
            metadata={SCENARIO_METADATA_KEY: scenario_id, WORK_ITEM_METADATA_KEY: work_item_id},
        )

    async def save_state(self, scope: SfxScope, state: SfxSessionState) -> None:
        scope.require(tenant_id=state.tenant_id, workspace_id=state.workspace_id)
        if state.artifact_id != sfx_artifact_id(state.scenario_id, SESSION_STATE_KIND):
            raise SfxScopeViolation("session state uses the session-state artifact of its scenario")
        await self._session_of(scope, state)
        for ref in state.active_artifact_refs:
            self._records.require_reference(scope, state.scenario_id, ref)
        self._records.append_envelope(scope, state)

    async def resume(self, scope: SfxScope, scenario_id: str) -> ResumedSession:
        """Rebuild the session from the current state record; dangling references fail closed."""
        state = self._records.current(
            scope,
            sfx_artifact_id(scenario_id, SESSION_STATE_KIND),
            SfxSessionState,
        )
        if state is None:
            raise SfxNotFound("the scenario has no session state in the caller scope")
        session = await self._session_of(scope, state)
        for ref in state.active_artifact_refs:
            self._records.require_reference(scope, scenario_id, ref)
        return ResumedSession(state=state, session=session)

    async def _session_of(self, scope: SfxScope, state: SfxSessionState) -> ChatSession:
        session = await self._manager().get_session(tenant_id=scope.tenant_id, session_id=state.chat_session_id)
        if session is None:
            raise SfxNotFound("chat session does not exist in the caller tenant")
        if (
            session.workspace_id != scope.workspace_id
            or session.metadata.get(SCENARIO_METADATA_KEY) != state.scenario_id
            or session.metadata.get(WORK_ITEM_METADATA_KEY) != state.work_item_id
        ):
            raise SfxScopeViolation("chat session belongs to another workspace or scenario")
        return session
