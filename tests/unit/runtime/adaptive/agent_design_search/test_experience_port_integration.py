# © Artur Czarnecki. All rights reserved.

"""AHS-XP-03 V-XP: ADAS production path through the Memory port, failing closed when Memory refuses."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from intergrax.contracts.agent_run import RequestIdentity
from intergrax.memory.contracts.trusted_experience import (
    ExperienceMemoryError,
    ExperienceScope,
)
from intergrax.memory.stores.sqlite_trusted_experience_store import SQLiteTrustedExperienceService
from intergrax.runtime.adaptive.agent_design_search.archive import InMemoryAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.experience_contracts import ExperiencePublicationDenied
from intergrax.runtime.adaptive.agent_design_search.experience_port_adapter import (
    PortExperienceMemory,
    build_default_experience_memory,
)
from tests.unit.runtime.adaptive.agent_design_search.test_experience import _IDENTITY, _RETENTION, _query, _search

pytestmark = pytest.mark.unit

_SCOPE = ExperienceScope("tenant-a", "ws-a")


async def _setup(tmp_path: Path, *, grant: bool = True):
    archive = InMemoryAgentDesignArchive()
    objective, run, _ = await _search(archive)
    (candidate_id,) = run.generated_candidate_ids
    port = SQLiteTrustedExperienceService(str(tmp_path / "exp.db"))
    if grant:
        port.grant_publisher(_SCOPE, _IDENTITY.user_id)
    memory = build_default_experience_memory(port=port, archive=archive)
    return memory, port, objective, candidate_id


def _q():
    return _query(reference_time=datetime.now(UTC) + timedelta(seconds=1))


async def test_default_composition_is_port_backed_and_round_trips(tmp_path: Path) -> None:
    memory, port, objective, cid = await _setup(tmp_path)
    assert isinstance(memory, PortExperienceMemory)
    reference = memory.publish(_IDENTITY, objective=objective, candidate_id=cid, retention=_RETENTION)
    recall = memory.recall(_IDENTITY, _q())
    assert [i.reference.experience_id for i in recall.experiences] == [reference.experience_id]
    port.close()


async def test_unauthorized_publication_fails_closed(tmp_path: Path) -> None:
    memory, port, objective, cid = await _setup(tmp_path, grant=False)
    with pytest.raises(ExperiencePublicationDenied):
        memory.publish(_IDENTITY, objective=objective, candidate_id=cid, retention=_RETENTION)
    assert memory.recall(_IDENTITY, _q()).experiences == ()
    port.close()


async def test_held_and_deleted_experience_not_recalled(tmp_path: Path) -> None:
    memory, port, objective, cid = await _setup(tmp_path)
    ref = memory.publish(_IDENTITY, objective=objective, candidate_id=cid, retention=_RETENTION)
    assert port.place_legal_hold(_SCOPE, ref.experience_id)
    assert memory.recall(_IDENTITY, _q()).experiences == ()
    assert port.release_legal_hold(_SCOPE, ref.experience_id)
    assert len(memory.recall(_IDENTITY, _q()).experiences) == 1
    assert port.delete(_SCOPE, ref.experience_id, at=datetime.now(UTC))
    assert memory.recall(_IDENTITY, _q()).experiences == ()
    port.close()


async def test_memory_failure_on_recall_is_closed_and_foreign_tenant_gets_nothing(tmp_path: Path) -> None:
    memory, port, objective, cid = await _setup(tmp_path)
    memory.publish(_IDENTITY, objective=objective, candidate_id=cid, retention=_RETENTION)

    class _Broken:
        def retrieve(self, query: object) -> object:
            raise ExperienceMemoryError("down")

    broken = PortExperienceMemory(port=_Broken(), archive=InMemoryAgentDesignArchive())  # type: ignore[arg-type]
    recall = broken.recall(_IDENTITY, _q())
    assert recall.experiences == () and recall.truncated
    foreign = RequestIdentity(tenant_id="tenant-b", user_id="user-a")
    assert memory.recall(foreign, _q()).experiences == ()
    port.close()
