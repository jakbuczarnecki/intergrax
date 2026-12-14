# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""AHS-XP-07: Governance durable stage approval store."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from intergrax.runtime.governance.contracts.stage_approval import (
    StageApprovalError,
    StageApprovalRefusal,
    StageApprovalRefusedError,
    StageApprovalScope,
    StageApprovalStage,
)
from intergrax.runtime.governance.sqlite_stage_approval_store import (
    MAX_APPROVAL_TIMEOUT,
    SQLiteStageApprovalStore,
)

T0 = datetime(2026, 12, 13, 10, 0, tzinfo=UTC)


def _scope(**over: object) -> StageApprovalScope:
    base: dict[str, object] = {
        "tenant_id": "t1",
        "workspace_id": "w1",
        "artifact_id": "art",
        "version_id": "v2",
        "stage": StageApprovalStage.SHADOW,
    }
    base.update(over)
    return StageApprovalScope(**base)  # type: ignore[arg-type]


def _store(tmp_path: Path) -> SQLiteStageApprovalStore:
    return SQLiteStageApprovalStore(str(tmp_path / "approvals.db"))


def _grant(store: SQLiteStageApprovalStore, scope: StageApprovalScope | None = None, **kw: object):
    return store.grant(scope or _scope(), approver_id="human", requested_by="adas", now=T0, **kw)  # type: ignore[arg-type]


def test_approval_survives_restart(tmp_path: Path) -> None:
    grant = _grant(_store(tmp_path))
    reopened = _store(tmp_path)
    approval = reopened.verify(grant.reference, _scope(), now=T0 + timedelta(minutes=1))
    assert approval == grant.approval


@pytest.mark.parametrize(
    "other",
    [
        {"tenant_id": "t2"},
        {"workspace_id": "w2"},
        {"artifact_id": "other"},
        {"version_id": "v3"},
    ],
)
def test_retrievable_only_within_scope(tmp_path: Path, other: dict[str, object]) -> None:
    store = _store(tmp_path)
    grant = _grant(store)
    with pytest.raises(StageApprovalRefusedError) as err:
        store.verify(grant.reference, _scope(**other), now=T0)
    assert err.value.reason is StageApprovalRefusal.SCOPE_MISMATCH


@pytest.mark.parametrize("asked", [StageApprovalStage.CANARY, StageApprovalStage.PRODUCTION])
def test_shadow_approval_does_not_authorize_other_stage(tmp_path: Path, asked: StageApprovalStage) -> None:
    store = _store(tmp_path)
    grant = _grant(store)
    with pytest.raises(StageApprovalRefusedError) as err:
        store.verify(grant.reference, _scope(stage=asked), now=T0)
    assert err.value.reason is StageApprovalRefusal.SCOPE_MISMATCH


def test_separate_approvals_per_stage(tmp_path: Path) -> None:
    store = _store(tmp_path)
    refs = {s: _grant(store, _scope(stage=s)).reference for s in StageApprovalStage}
    assert len(set(refs.values())) == 3
    for stage, ref in refs.items():
        assert store.verify(ref, _scope(stage=stage), now=T0).scope.stage is stage


def test_expired_reference_refused_after_restart(tmp_path: Path) -> None:
    grant = _grant(_store(tmp_path), timeout=timedelta(hours=1))
    reopened = _store(tmp_path)
    reopened.verify(grant.reference, _scope(), now=T0 + timedelta(minutes=59))
    with pytest.raises(StageApprovalRefusedError) as err:
        reopened.verify(grant.reference, _scope(), now=T0 + timedelta(hours=1))
    assert err.value.reason is StageApprovalRefusal.EXPIRED


@pytest.mark.parametrize("forged", ["", "forged-ref", "x" * 43])
def test_forged_reference_without_record_fails_closed(tmp_path: Path, forged: str) -> None:
    store = _store(tmp_path)
    _grant(store)
    with pytest.raises(StageApprovalRefusedError) as err:
        store.verify(forged, _scope(), now=T0)
    assert err.value.reason is StageApprovalRefusal.UNKNOWN_REFERENCE


def test_reference_on_empty_store_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(StageApprovalRefusedError):
        _store(tmp_path).verify("caller-supplied", _scope(), now=T0)


def test_revocation_is_durable(tmp_path: Path) -> None:
    store = _store(tmp_path)
    grant = _grant(store)
    store.revoke(grant.reference, _scope())
    with pytest.raises(StageApprovalRefusedError) as err:
        _store(tmp_path).verify(grant.reference, _scope(), now=T0)
    assert err.value.reason is StageApprovalRefusal.REVOKED


def test_reference_not_stored_in_clear(tmp_path: Path) -> None:
    grant = _grant(_store(tmp_path))
    assert grant.reference.encode() not in (tmp_path / "approvals.db").read_bytes()


def test_self_approval_and_bad_timeout_refused(tmp_path: Path) -> None:
    store = _store(tmp_path)
    with pytest.raises(StageApprovalError):
        store.grant(_scope(), approver_id="same", requested_by="same", now=T0)
    for bad in (timedelta(0), MAX_APPROVAL_TIMEOUT + timedelta(seconds=1)):
        with pytest.raises(StageApprovalError):
            _grant(store, timeout=bad)


def test_default_timeout_applies(tmp_path: Path) -> None:
    grant = _grant(_store(tmp_path))
    assert grant.approval.expires_at == T0 + timedelta(hours=24)


def test_in_memory_path_rejected() -> None:
    with pytest.raises(ValueError):
        SQLiteStageApprovalStore(":memory:")


@pytest.mark.parametrize(
    "requester",
    ["alice", "Alice ", " ALICE", "ａｌｉｃｅ", "Alice\t"],  # case, whitespace, fullwidth (NFKC)
)
def test_self_approval_refused_for_equivalent_identity_spellings(tmp_path: Path, requester: str) -> None:
    store = _store(tmp_path)
    with pytest.raises(StageApprovalError, match="self-approval"):
        store.grant(_scope(), approver_id="alice", requested_by=requester, now=T0)


def test_distinct_people_are_still_allowed_and_stored_as_given(tmp_path: Path) -> None:
    store = _store(tmp_path)
    grant = store.grant(_scope(), approver_id=" Bob ", requested_by="alice", now=T0)
    assert grant.approval.approver_id == " Bob "
    assert grant.approval.requested_by == "alice"
