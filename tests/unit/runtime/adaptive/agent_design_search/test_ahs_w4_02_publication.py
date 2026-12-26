# © Artur Czarnecki. All rights reserved.

"""AHS-W4-02: qualified experience only, through the Memory port; no ADAS-owned production trusted store."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from intergrax.memory.contracts.experience_consent import ExperienceEnvironment
from intergrax.memory.contracts.procedural_memory import ProcedureMemoryViolation
from intergrax.memory.contracts.trusted_experience import ExperienceRetrievalQuery
from intergrax.memory.stores.sqlite_trusted_experience_store import SQLiteTrustedExperienceService
from intergrax.runtime.adaptive.agent_design_search.archive import InMemoryAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.experience_contracts import ExperienceQualificationError
from intergrax.runtime.adaptive.agent_design_search.experience_port_adapter import (
    ArchiveExperienceProvenanceVerifier,
    build_default_experience_memory,
)
from intergrax.runtime.adaptive.agent_design_search.sqlite_experience_store import SQLiteAdasExperienceStore
from tests.unit.memory.test_trusted_experience_port import _grant_ops
from tests.unit.runtime.adaptive.agent_design_search.test_experience import _IDENTITY, _RETENTION, _search
from tests.unit.runtime.adaptive.agent_design_search.test_experience_port_integration import _SCOPE, _lab, _q

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[5]
_MODULE = "sqlite_experience_store"


def test_adas_store_cannot_be_opened_in_production(tmp_path: Path) -> None:
    with pytest.raises(ProcedureMemoryViolation):
        SQLiteAdasExperienceStore(tmp_path / "x.db", environment=lambda: ExperienceEnvironment.PRODUCTION)


def test_no_production_module_imports_the_adas_store() -> None:
    offenders = []
    for tier in ("intergrax", "agents", "applications"):
        for path in (_ROOT / tier).rglob("*.py"):
            if path.stem == _MODULE:
                continue
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
                names = []
                if isinstance(node, ast.ImportFrom):
                    names = [node.module or "", *(a.name for a in node.names)]
                elif isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                if any(_MODULE in name for name in names):
                    offenders.append(str(path))
    assert offenders == []


async def test_published_experience_is_found_with_its_evidence_references(tmp_path: Path) -> None:
    archive = InMemoryAgentDesignArchive()
    objective, run, _ = await _search(archive)
    (candidate_id,) = run.generated_candidate_ids
    port = SQLiteTrustedExperienceService(
        str(tmp_path / "exp.db"),
        environment=_lab,
        provenance_verifier=ArchiveExperienceProvenanceVerifier(archive=archive),
    )
    port.grant_publisher(_SCOPE, str(_IDENTITY.user_id))
    _grant_ops(port, _SCOPE, principal=str(_IDENTITY.user_id))
    memory = build_default_experience_memory(port=port, archive=archive)
    reference = memory.publish(_IDENTITY, objective=objective, candidate_id=candidate_id, retention=_RETENTION)
    query = _q()
    (found,) = port.retrieve(
        ExperienceRetrievalQuery(
            scope=_SCOPE, task_class=query.task_class, domain=query.domain, reference_time=query.reference_time
        ),
        caller_id=str(_IDENTITY.user_id),
    )
    assert found.experience_id == reference.experience_id
    assert found.provenance_ref == reference.evidence_bundle_id
    assert reference.evidence_bundle_digest in found.evaluation_refs
    assert reference.candidate_evaluation_digest in found.evaluation_refs
    port.close()


async def test_unevaluated_candidate_is_not_published(tmp_path: Path) -> None:
    archive = InMemoryAgentDesignArchive()
    objective, _, _ = await _search(archive)
    port = SQLiteTrustedExperienceService(str(tmp_path / "exp.db"), environment=_lab)
    port.grant_publisher(_SCOPE, str(_IDENTITY.user_id))
    _grant_ops(port, _SCOPE, principal=str(_IDENTITY.user_id))
    memory = build_default_experience_memory(port=port, archive=archive)
    with pytest.raises(ExperienceQualificationError):
        memory.publish(_IDENTITY, objective=objective, candidate_id="never-evaluated", retention=_RETENTION)
    port.close()
