# © Artur Czarnecki. All rights reserved.

"""AHS-XP-03 acceptance witnesses for the Memory-owned trusted experience port."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from intergrax.memory.contracts.trusted_experience import (
    ExperienceAuthorizationDenied,
    ExperienceOutcomeKind,
    ExperiencePublicationRequest,
    ExperienceRetrievalQuery,
    ExperienceScope,
)
from intergrax.memory.trusted_experience_service import InMemoryTrustedExperienceService
from intergrax.runtime.adaptive.agent_design_search.experience_contracts import (
    AdasExperienceReference,
    ExperienceDelta,
    ExperienceOutcome,
)
from intergrax.runtime.adaptive.agent_design_search.experience_port_adapter import MemoryExperienceGateway

pytestmark = pytest.mark.unit

_T0 = datetime(2026, 12, 1, tzinfo=UTC)
_A = ExperienceScope("tenant-a", "ws-a")
_B = ExperienceScope("tenant-a", "ws-b")
_OTHER = ExperienceScope("tenant-b", "ws-a")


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
    return InMemoryTrustedExperienceService(authorized_publishers={_A: frozenset({"pub"}), _B: frozenset({"pub"})})


def test_retrievable_only_within_tenant_and_workspace() -> None:
    svc = _svc()
    auth = svc.publish(_req())
    assert auth.authorization_id and svc.authorizations == (auth,)
    assert [r.experience_id for r in svc.retrieve(_q())] == ["e1"]
    assert svc.retrieve(_q(_B)) == ()
    assert svc.retrieve(_q(_OTHER)) == ()


def test_unauthorized_publication_refused_and_leaves_no_record() -> None:
    svc = _svc()
    with pytest.raises(ExperienceAuthorizationDenied):
        svc.publish(_req(publisher="intruder"))
    with pytest.raises(ExperienceAuthorizationDenied):
        svc.publish(_req(scope=_OTHER))
    assert svc.authorizations == ()
    assert svc.retrieve(_q()) == () and svc.retrieve(_q(_OTHER)) == ()


def test_deletion_and_legal_hold_observed_by_retrieval() -> None:
    svc = _svc()
    svc.publish(_req())
    assert svc.place_legal_hold(_A, "e1")
    assert svc.retrieve(_q()) == ()  # held: suspended from use
    assert svc.delete(_A, "e1", at=_T0) is False  # held: deletion blocked
    assert svc.release_legal_hold(_A, "e1")
    assert len(svc.retrieve(_q())) == 1
    assert svc.delete(_A, "e1", at=_T0) is True
    assert svc.retrieve(_q()) == ()


def test_freshness_retention_and_confidence() -> None:
    svc = _svc()
    svc.publish(_req())
    assert svc.retrieve(_q(at=_T0 + timedelta(days=31))) == ()  # stale
    assert svc.retrieve(_q(at=_T0 - timedelta(days=1))) == ()  # future-dated
    low = ExperienceRetrievalQuery(_A, "tc", "d", _T0 + timedelta(days=1), min_confidence=0.95)
    assert svc.retrieve(low) == ()
    wide = ExperienceRetrievalQuery(_A, "tc", "d", _T0 + timedelta(days=61), max_age=timedelta(days=365))
    assert svc.retrieve(wide) == ()  # retention expired


def test_adas_gateway_publishes_references_through_port() -> None:
    svc = _svc()
    ref = AdasExperienceReference(
        tenant_id="tenant-a",
        workspace_id="ws-a",
        task_class="tc",
        domain="d",
        objective_id="o",
        objective_digest="od",
        search_run_id="r",
        candidate_id="c",
        lineage_id="l",
        parent_candidate_id=None,
        baseline_version_id="v1",
        baseline_configuration_digest="b",
        candidate_configuration_digest="c",
        delta=ExperienceDelta("s", 1, 2),
        change_scope=next(
            iter(
                __import__(
                    "intergrax.runtime.adaptive.agent_design_search.contracts", fromlist=["AdasChangeScope"]
                ).AdasChangeScope
            )
        ),
        outcome=ExperienceOutcome.VERIFIED_IMPROVEMENT,
        evidence_bundle_id="eb",
        evidence_bundle_digest="ed",
        baseline_evaluation_digest="x",
        candidate_evaluation_digest="y",
        observed_at=_T0,
    )
    gw = MemoryExperienceGateway(svc)
    with pytest.raises(ExperienceAuthorizationDenied):
        gw.publish(
            ref,
            publisher_id="nobody",
            confidence=0.9,
            retention=timedelta(days=30),
            baseline_version="v1",
            candidate_version="v2",
        )
    assert gw.retrieve(_q()) == ()
    gw.publish(
        ref,
        publisher_id="pub",
        confidence=0.9,
        retention=timedelta(days=30),
        baseline_version="v1",
        candidate_version="v2",
    )
    got = gw.retrieve(_q())
    assert [g.experience_id for g in got] == [ref.experience_id]
    svc.delete(_A, ref.experience_id, at=_T0)
    assert gw.retrieve(_q()) == ()


def test_no_production_path_writes_trusted_experience_into_adas_store() -> None:
    root = Path(__file__).resolve().parents[3] / "intergrax"
    offenders = [
        str(p.relative_to(root))
        for p in root.rglob("*.py")
        if p.name != "sqlite_experience_store.py" and re.search(r"\bSQLiteAdasExperienceStore\b", p.read_text("utf-8"))
    ]
    assert offenders == []
