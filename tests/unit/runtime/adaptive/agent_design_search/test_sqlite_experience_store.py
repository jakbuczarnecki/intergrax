# © Artur Czarnecki. All rights reserved.

"""AHE-W4-02 durable experience store: Memory store contract, restart and deny-by-default."""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest
from intergrax.memory.contracts.procedural_memory import (
    ProceduralMemoryScope,
    ProcedureMemoryViolation,
    ProcedureQuery,
    ProcedureRecord,
    ProcedureStatus,
    ProcedureSupersessionRequest,
    ProcedureTypeRef,
    procedure_id_for_source_memory,
)
from intergrax.memory.contracts.provider_qualification import MemoryProviderQualificationContext
from intergrax.memory.provider_qualification.checks.procedure_memory_store import default_procedure_checks
from intergrax.runtime.adaptive.agent_design_search.experience_contracts import ExperiencePublicationDenied
from intergrax.runtime.adaptive.agent_design_search.experience_memory import AdasExperienceMemory
from intergrax.runtime.adaptive.agent_design_search.sqlite_archive import SQLiteAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.sqlite_experience_store import SQLiteAdasExperienceStore
from tests.unit.runtime.adaptive.agent_design_search.test_experience import (
    _IDENTITY,
    _memory_service,
    _search,
)

pytestmark = pytest.mark.unit

_SCOPE = ProceduralMemoryScope(tenant_id="tenant-a", user_id="user-a", workspace_id="ws-a")


@pytest.fixture(autouse=True)
def _lab_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """The ADAS SQLite store is LAB-only (AHS-W4-02); these tests exercise it in LAB."""
    monkeypatch.setenv("INTERGRAX_ENV", "dev")
    monkeypatch.setenv("INTERGRAX_ADAS_LAB", "1")


def _record(source: str = "mem-1", *, revision: int = 1, title: str = "t") -> ProcedureRecord:
    return ProcedureRecord(
        procedure_id=procedure_id_for_source_memory(_SCOPE, source),
        procedure_type=ProcedureTypeRef("adas_harness_experience"),
        title=title,
        source_memory_id=source,
        source_memory_revision=revision,
        created_at="2026-01-01T00:00:00+00:00",
    )


@pytest.mark.asyncio
async def test_store_passes_the_memory_provider_checks(tmp_path: Path) -> None:
    context = MemoryProviderQualificationContext(
        qualification_run_id="run-1",
        tenant_qualification_id="qual-tenant",
        user_qualification_id="qual-user",
        workspace_qualification_id="qual-workspace",
        reference_time_iso="2025-01-01T00:00:00+00:00",
    )
    with SQLiteAdasExperienceStore(tmp_path / "experience.sqlite") as store:
        results = [await check.run(store, context) for check in default_procedure_checks()]
    assert [item.check_id for item in results if not item.passed] == []
    assert len(results) == len(default_procedure_checks())


def test_revisions_deprecation_and_supersession_survive_restart(tmp_path: Path) -> None:
    path = tmp_path / "experience.sqlite"
    old, new = _record(), _record("mem-2")
    with SQLiteAdasExperienceStore(path) as store:
        store.upsert_procedure(_SCOPE, old)
        store.apply_supersession(_SCOPE, ProcedureSupersessionRequest(old.procedure_id, new))
    with SQLiteAdasExperienceStore(path) as store:
        superseded = store.get_procedure(_SCOPE, old.procedure_id)
        assert superseded is not None
        assert superseded.status is ProcedureStatus.SUPERSEDED
        assert store.query_procedure_candidates(_SCOPE, ProcedureQuery()) == (new,)
        deprecated = store.deprecate_procedure(_SCOPE, new.procedure_id)
    with SQLiteAdasExperienceStore(path) as store:
        assert store.get_procedure(_SCOPE, new.procedure_id) == deprecated
        assert store.query_procedure_candidates(_SCOPE, ProcedureQuery()) == ()
        # A replay of the same revision cannot revive a deprecated record.
        with pytest.raises(ProcedureMemoryViolation, match="conflicting"):
            store.upsert_procedure(_SCOPE, new)


def test_failed_supersession_writes_nothing(tmp_path: Path) -> None:
    with SQLiteAdasExperienceStore(tmp_path / "experience.sqlite") as store:
        old, other = _record(), _record("mem-2")
        store.upsert_procedure(_SCOPE, old)
        store.upsert_procedure(_SCOPE, other)
        with pytest.raises(ProcedureMemoryViolation):
            store.apply_supersession(
                _SCOPE, ProcedureSupersessionRequest(old.procedure_id, replace(other, title="changed"))
            )
        assert store.get_procedure(_SCOPE, old.procedure_id) == old


def test_other_scopes_see_and_delete_nothing(tmp_path: Path) -> None:
    with SQLiteAdasExperienceStore(tmp_path / "experience.sqlite") as store:
        record = store.upsert_procedure(_SCOPE, _record())
        for foreign in (
            replace(_SCOPE, tenant_id="tenant-b"),
            replace(_SCOPE, workspace_id="ws-b"),
            replace(_SCOPE, user_id="user-b"),
        ):
            assert store.get_procedure(foreign, record.procedure_id) is None
            assert store.query_procedure_candidates(foreign, ProcedureQuery()) == ()
            assert store.deprecate_procedure(foreign, record.procedure_id) is None
            assert store.delete_by_source_memory(foreign, record.source_memory_id) == 0
        assert store.get_procedure(_SCOPE, record.procedure_id) == record


def test_corrupted_row_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "experience.sqlite"
    with SQLiteAdasExperienceStore(path) as store:
        record = store.upsert_procedure(_SCOPE, _record())
    conn = sqlite3.connect(path)
    with conn:
        conn.execute("UPDATE adas_experience_procedures SET payload_json = '{}'")
    conn.close()
    with SQLiteAdasExperienceStore(path) as store:
        with pytest.raises(ProcedureMemoryViolation, match="integrity"):
            store.get_procedure(_SCOPE, record.procedure_id)
        with pytest.raises(ProcedureMemoryViolation, match="integrity"):
            store.query_procedure_candidates(_SCOPE, ProcedureQuery())


@pytest.mark.asyncio
async def test_durable_store_without_authority_publishes_nothing(tmp_path: Path) -> None:
    archive = SQLiteAgentDesignArchive(tmp_path / "adas.sqlite")
    store = SQLiteAdasExperienceStore(tmp_path / "experience.sqlite")
    memory = AdasExperienceMemory(memory=_memory_service(store), archive=archive)
    objective, run, _ = await _search(archive)
    (candidate_id,) = run.generated_candidate_ids
    with pytest.raises(ExperiencePublicationDenied):
        memory.publish(_IDENTITY, objective=objective, candidate_id=candidate_id, retention=timedelta(days=1))
    assert store.query_procedure_candidates(_SCOPE, ProcedureQuery()) == ()
    store.close()
    archive.close()
