# © Artur Czarnecki. All rights reserved.

"""AHS-XP-03 acceptance witnesses for the Memory-owned trusted experience port."""

from __future__ import annotations

import re
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from intergrax.memory.contracts.trusted_experience import (
    ExperienceAuthorizationDenied,
    ExperienceOutcomeKind,
    ExperiencePermission,
    ExperiencePublicationConflict,
    ExperiencePublicationRequest,
    ExperienceRecordStatus,
    ExperienceRetrievalQuery,
    ExperienceScope,
)
from intergrax.memory.trusted_experience_service import InMemoryTrustedExperienceService

pytestmark = pytest.mark.unit

_T0 = datetime(2026, 12, 1, tzinfo=UTC)
_A = ExperienceScope("tenant-a", "ws-a")
_B = ExperienceScope("tenant-a", "ws-b")
_OTHER = ExperienceScope("tenant-b", "ws-a")
_OPS = "ops"


def _grant_ops(service, *scopes: ExperienceScope, principal: str = _OPS):  # type: ignore[no-untyped-def]
    """Grant one principal read and administer in the scopes; publication is granted separately."""
    for scope in scopes or (_A, _B, _OTHER):
        service.grant(scope, principal, ExperiencePermission.READ)
        service.grant(scope, principal, ExperiencePermission.ADMINISTER)
    return service


def _req(scope: ExperienceScope = _A, publisher: str = "pub", eid: str = "e1") -> ExperiencePublicationRequest:
    return ExperiencePublicationRequest(
        scope=scope,
        publisher_id=publisher,
        experience_id=eid,
        task_class="tc",
        domain="d",
        baseline_version="v1",
        candidate_version="v2",
        change_summary="x",
        applicable_conditions=("c",),
        outcome=ExperienceOutcomeKind.VERIFIED_IMPROVEMENT,
        evaluation_refs=("ev",),
        failure_modes=(),
        provenance_ref="prov",
        observed_at=_T0,
        confidence=0.9,
        limitations=("lab",),
        retention=timedelta(days=60),
    )


def _q(scope: ExperienceScope = _A, at: datetime = _T0 + timedelta(days=1)) -> ExperienceRetrievalQuery:
    return ExperienceRetrievalQuery(scope=scope, task_class="tc", domain="d", reference_time=at)


def _svc() -> InMemoryTrustedExperienceService:
    return _grant_ops(
        InMemoryTrustedExperienceService(authorized_publishers={_A: frozenset({"pub"}), _B: frozenset({"pub"})})
    )


def test_retrievable_only_within_tenant_and_workspace() -> None:
    svc = _svc()
    auth = svc.publish(_req())
    assert auth.authorization_id and svc.authorizations == (auth,)
    assert [r.experience_id for r in svc.retrieve(_q(), caller_id=_OPS)] == ["e1"]
    assert svc.retrieve(_q(_B), caller_id=_OPS) == ()
    assert svc.retrieve(_q(_OTHER), caller_id=_OPS) == ()


def test_unauthorized_publication_refused_and_leaves_no_record() -> None:
    svc = _svc()
    with pytest.raises(ExperienceAuthorizationDenied):
        svc.publish(_req(publisher="intruder"))
    with pytest.raises(ExperienceAuthorizationDenied):
        svc.publish(_req(scope=_OTHER))
    assert svc.authorizations == ()
    assert svc.retrieve(_q(), caller_id=_OPS) == () and svc.retrieve(_q(_OTHER), caller_id=_OPS) == ()


def test_deletion_and_legal_hold_observed_by_retrieval() -> None:
    svc = _svc()
    svc.publish(_req())
    assert svc.place_legal_hold(_A, "e1", caller_id=_OPS)
    assert svc.retrieve(_q(), caller_id=_OPS) == ()  # held: suspended from use
    assert svc.delete(_A, "e1", at=_T0, caller_id=_OPS) is False  # held: deletion blocked
    assert svc.release_legal_hold(_A, "e1", caller_id=_OPS)
    assert len(svc.retrieve(_q(), caller_id=_OPS)) == 1
    assert svc.delete(_A, "e1", at=_T0, caller_id=_OPS) is True
    assert svc.retrieve(_q(), caller_id=_OPS) == ()


def test_freshness_retention_and_confidence() -> None:
    svc = _svc()
    svc.publish(_req())
    assert svc.retrieve(_q(at=_T0 + timedelta(days=31)), caller_id=_OPS) == ()  # stale
    assert svc.retrieve(_q(at=_T0 - timedelta(days=1)), caller_id=_OPS) == ()  # future-dated
    low = ExperienceRetrievalQuery(_A, "tc", "d", _T0 + timedelta(days=1), min_confidence=0.95)
    assert svc.retrieve(low, caller_id=_OPS) == ()
    wide = ExperienceRetrievalQuery(_A, "tc", "d", _T0 + timedelta(days=61), max_age=timedelta(days=365))
    assert svc.retrieve(wide, caller_id=_OPS) == ()  # retention expired


def _changed(**changes: object) -> ExperiencePublicationRequest:
    return replace(_req(), **changes)


def test_republishing_a_held_record_is_refused_and_keeps_the_hold() -> None:
    svc = _svc()
    svc.publish(_req())
    assert svc.place_legal_hold(_A, "e1", caller_id=_OPS)
    with pytest.raises(ExperiencePublicationConflict):
        svc.publish(_changed(change_summary="overwrite"))
    assert svc.status_of(_A, "e1", caller_id=_OPS) is ExperienceRecordStatus.LEGAL_HOLD
    assert svc.retrieve(_q(), caller_id=_OPS) == ()  # still suspended
    assert svc.delete(_A, "e1", at=_T0, caller_id=_OPS) is False  # hold still blocks deletion
    assert len(svc.authorizations) == 1


def test_republishing_a_deleted_record_is_refused_and_does_not_resurrect_it() -> None:
    svc = _svc()
    svc.publish(_req())
    assert svc.delete(_A, "e1", at=_T0, caller_id=_OPS)
    with pytest.raises(ExperiencePublicationConflict):
        svc.publish(_req())
    assert svc.status_of(_A, "e1", caller_id=_OPS) is ExperienceRecordStatus.DELETED
    assert svc.retrieve(_q(), caller_id=_OPS) == ()
    assert len(svc.authorizations) == 1


def test_plain_duplicate_is_refused_and_original_is_unchanged() -> None:
    svc = _svc()
    svc.publish(_req())
    with pytest.raises(ExperiencePublicationConflict):
        svc.publish(_changed(confidence=0.99, outcome=ExperienceOutcomeKind.COUNTEREXAMPLE))
    (ref,) = svc.retrieve(_q(), caller_id=_OPS)
    assert ref.confidence == 0.9 and ref.outcome is ExperienceOutcomeKind.VERIFIED_IMPROVEMENT
    assert len(svc.authorizations) == 1


def test_same_id_in_another_workspace_is_a_different_record() -> None:
    svc = _svc()
    svc.publish(_req(_A))
    svc.publish(_req(_B))
    assert len(svc.retrieve(_q(_B), caller_id=_OPS)) == 1


def test_production_composed_experience_source_is_the_memory_port_not_an_adas_store() -> None:
    from intergrax.contracts.agent_run import RequestIdentity
    from intergrax.runtime.adaptive.agent_design_search.archive import InMemoryAgentDesignArchive
    from intergrax.runtime.adaptive.agent_design_search.experience_memory import AdasExperienceMemory
    from intergrax.runtime.adaptive.agent_design_search.experience_port_adapter import (
        ArchiveExperienceProvenanceVerifier,
        PortExperienceMemory,
    )
    from intergrax.runtime.adaptive.agent_design_search.lab_experience_composition import compose_lab_experience
    from intergrax.runtime.adaptive.agent_design_search.sqlite_experience_usage_journal import (
        SQLiteExperienceUsageJournal,
    )

    archive = InMemoryAgentDesignArchive()
    svc = InMemoryTrustedExperienceService(provenance_verifier=ArchiveExperienceProvenanceVerifier(archive=archive))
    composition = compose_lab_experience(
        port=svc,
        archive=archive,
        identity=RequestIdentity(tenant_id="tenant-a", user_id="u"),
        feedback_caller_id="feedback",
        journal=SQLiteExperienceUsageJournal(Path(":memory:")),
    )
    for recaller in (composition.recaller, composition.strategy._memory, composition.w2_strategy.memory):
        assert type(recaller) is PortExperienceMemory
        assert not isinstance(recaller, AdasExperienceMemory)
        assert recaller._port is svc
    assert composition.publication is None  # recall-only by default


def test_no_production_module_other_than_the_lab_store_references_the_adas_store_or_procedural_default() -> None:
    root = Path(__file__).resolve().parents[3] / "intergrax"
    allowed_store = {"sqlite_experience_store.py"}
    allowed_lab = {"experience_memory.py"}  # defines AdasExperienceMemory (LAB procedural adapter)
    store = [
        str(p.relative_to(root))
        for p in root.rglob("*.py")
        if p.name not in allowed_store and re.search(r"\bSQLiteAdasExperienceStore\b", p.read_text("utf-8"))
    ]
    lab = [
        str(p.relative_to(root))
        for p in root.rglob("*.py")
        if p.name not in allowed_lab and re.search(r"\bAdasExperienceMemory\(", p.read_text("utf-8"))
    ]
    assert store == [] and lab == []


def test_an_earlier_reference_time_cannot_revive_a_record_expired_on_memorys_clock() -> None:
    clock = [_T0]
    svc = InMemoryTrustedExperienceService(authorized_publishers={_A: frozenset({"pub"})}, clock=lambda: clock[0])
    _grant_ops(svc, _A)
    svc.publish(_req())
    assert len(svc.retrieve(_q(), caller_id=_OPS)) == 1
    clock[0] = _T0 + timedelta(days=61)  # Memory's own clock is past the 60 day retention
    assert svc.retrieve(_q(at=_T0 + timedelta(days=1)), caller_id=_OPS) == ()
