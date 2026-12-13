# © Artur Czarnecki. All rights reserved.

"""AFS-W3-22-P8: re-evaluating one decision for one idempotency key is an idempotent replay.

The same meaningful side-effect decision is evaluated at invocation preparation and again at
attempt authorization. Both facts carry one deterministic event id and differ only in the
wall-clock ``recorded_at``. The first event stays unchanged; any other difference is refused.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from intergrax.contracts.evaluated_policy_decision import request_digest_for_payload
from intergrax.contracts.execution_evidence.persistence_boundary_errors import (
    EvidencePersistenceBoundaryError,
    MandatoryEvidencePersistenceError,
)
from intergrax.contracts.execution_evidence.persistence_port import EvidencePersistencePort
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
)
from intergrax.contracts.governed_execution_governance_evidence import (
    GovernanceDecisionEvidenceFact,
    GovernedExecutionEvaluationPoint,
    build_governance_fact_from_policy_decision,
)
from intergrax.contracts.runtime_policy import PolicyAction, PolicyDecision
from intergrax.runtime.events.evidence_persistence_adapter import as_evidence_persistence_port
from intergrax.runtime.events.persistence_contract import RuntimeEventPersistenceIntegrityError
from intergrax.runtime.events.stores.memory_runtime_event_store import InMemoryRuntimeEventStore
from intergrax.runtime.events.stores.sqlite_runtime_event_store import SQLiteRuntimeEventStore
from intergrax.runtime.governance.governance_evidence_persistence import (
    InMemoryGovernanceEvidencePersistence,
    RuntimeEventGovernanceEvidencePersistence,
)

pytestmark = pytest.mark.unit

_T0 = datetime(2026, 1, 1, 10, 0, 0, tzinfo=UTC)
_T1 = _T0 + timedelta(seconds=5)
_IDS = (mint_task_id(), mint_run_id(), mint_attempt_id(), mint_execution_id())


def _fact(
    *,
    recorded_at: datetime,
    action: PolicyAction = PolicyAction.ALLOW,
    digest_payload: dict[str, str] | None = None,
    tenant_id: str = "tenant_a",
    reason: str = "r",
    principal_id: str = "p",
) -> GovernanceDecisionEvidenceFact:
    task_id, run_id, attempt_id, execution_id = _IDS
    return build_governance_fact_from_policy_decision(
        evaluation_point=GovernedExecutionEvaluationPoint.MEANINGFUL_SIDE_EFFECT,
        tenant_id=tenant_id,
        workspace_id="ws",
        principal_id=principal_id,
        decision=PolicyDecision(action=action, reason=reason, policy_rule_id="rule"),
        request_digest=request_digest_for_payload(digest_payload or {"k": "v"}),
        idempotency_key="mse:replay",
        action="effect",
        task_id=task_id,
        run_id=run_id,
        attempt_id=attempt_id,
        execution_id=execution_id,
        recorded_at=recorded_at,
    )


def _memory_port(tmp_path: Path) -> EvidencePersistencePort:
    return as_evidence_persistence_port(InMemoryRuntimeEventStore())


def _sqlite_port(tmp_path: Path) -> EvidencePersistencePort:
    return as_evidence_persistence_port(SQLiteRuntimeEventStore(db_path=tmp_path / "events.db"))


def _sqlite_raw_store(tmp_path: Path) -> EvidencePersistencePort:
    """Unwrapped store: its integrity refusal is the raw exception, not a boundary error."""
    return SQLiteRuntimeEventStore(db_path=tmp_path / "raw.db")  # type: ignore[return-value]


@pytest.fixture(params=[_memory_port, _sqlite_port, _sqlite_raw_store], ids=["memory", "sqlite", "sqlite-raw"])
def evidence_port(request: pytest.FixtureRequest, tmp_path: Path) -> EvidencePersistencePort:
    return request.param(tmp_path)


def _is_refused(store: RuntimeEventGovernanceEvidencePersistence, fact: GovernanceDecisionEvidenceFact) -> bool:
    """Refused as an outcome (boundary-isolated port) or as the raw integrity error (raw store)."""
    try:
        return store.persist(fact).persisted is False
    except RuntimeEventPersistenceIntegrityError:
        return True


def _stored_timestamps(port: EvidencePersistencePort, tenant_id: str = "tenant_a") -> list[datetime]:
    return [e.timestamp for e in port.list_for_task(str(_IDS[0]), tenant_id=tenant_id)]


def test_equal_fact_with_later_timestamp_is_accepted_and_first_event_kept(
    evidence_port: EvidencePersistencePort,
) -> None:
    store = RuntimeEventGovernanceEvidencePersistence(evidence_persistence=evidence_port)
    assert store.persist(_fact(recorded_at=_T0)).persisted is True
    replay = store.persist(_fact(recorded_at=_T1))
    assert replay.persisted is True
    assert _stored_timestamps(evidence_port) == [_T0]


def test_changed_decision_is_refused(evidence_port: EvidencePersistencePort) -> None:
    store = RuntimeEventGovernanceEvidencePersistence(evidence_persistence=evidence_port)
    assert store.persist(_fact(recorded_at=_T0)).persisted is True
    assert _is_refused(store, _fact(recorded_at=_T1, action=PolicyAction.DENY))
    assert _stored_timestamps(evidence_port) == [_T0]


def test_changed_request_digest_is_refused(evidence_port: EvidencePersistencePort) -> None:
    store = RuntimeEventGovernanceEvidencePersistence(evidence_persistence=evidence_port)
    assert store.persist(_fact(recorded_at=_T0)).persisted is True
    assert _is_refused(store, _fact(recorded_at=_T1, digest_payload={"k": "other"}))
    assert _stored_timestamps(evidence_port) == [_T0]


def test_different_tenant_is_not_treated_as_replay(evidence_port: EvidencePersistencePort) -> None:
    store = RuntimeEventGovernanceEvidencePersistence(evidence_persistence=evidence_port)
    assert store.persist(_fact(recorded_at=_T0)).persisted is True
    assert _is_refused(store, _fact(recorded_at=_T1, tenant_id="tenant_b"))
    assert _stored_timestamps(evidence_port) == [_T0]
    assert _stored_timestamps(evidence_port, "tenant_b") == []


def test_in_memory_reference_store_accepts_replay_with_later_timestamp() -> None:
    store = InMemoryGovernanceEvidencePersistence()
    assert store.persist(_fact(recorded_at=_T0)).persisted is True
    assert store.persist(_fact(recorded_at=_T1)).persisted is True
    assert [f.recorded_at for f in store.facts] == [_T0]


def test_in_memory_reference_store_still_refuses_a_changed_decision() -> None:
    store = InMemoryGovernanceEvidencePersistence()
    assert store.persist(_fact(recorded_at=_T0)).persisted is True
    conflict = store.persist(_fact(recorded_at=_T1, action=PolicyAction.DENY))
    assert conflict.persisted is False
    assert conflict.error_code == "GovernanceEvidenceIdempotencyConflict"


def test_changed_reason_is_refused(evidence_port: EvidencePersistencePort) -> None:
    store = RuntimeEventGovernanceEvidencePersistence(evidence_persistence=evidence_port)
    assert store.persist(_fact(recorded_at=_T0)).persisted is True
    assert _is_refused(store, _fact(recorded_at=_T1, reason="another reason"))
    assert _stored_timestamps(evidence_port) == [_T0]


def test_changed_principal_is_refused(evidence_port: EvidencePersistencePort) -> None:
    store = RuntimeEventGovernanceEvidencePersistence(evidence_persistence=evidence_port)
    assert store.persist(_fact(recorded_at=_T0)).persisted is True
    assert _is_refused(store, _fact(recorded_at=_T1, principal_id="someone-else"))
    assert _stored_timestamps(evidence_port) == [_T0]


class _FailingPort:
    """Port whose append and read-back fail with the given errors (no real storage)."""

    def __init__(self, *, append_error: Exception, read_error: Exception | None = None) -> None:
        self._append_error = append_error
        self._read_error = read_error

    def append(self, event: object, *, tenant_id: str) -> object:
        raise self._append_error

    def get_by_event_id(self, *, tenant_id: str, event_id: object) -> object:
        if self._read_error is not None:
            raise self._read_error
        return None


def test_failed_read_back_keeps_the_original_boundary_refusal() -> None:
    port = _FailingPort(
        append_error=EvidencePersistenceBoundaryError("append refused"),
        read_error=EvidencePersistenceBoundaryError("read refused"),
    )
    store = RuntimeEventGovernanceEvidencePersistence(evidence_persistence=port)  # type: ignore[arg-type]
    outcome = store.persist(_fact(recorded_at=_T1))
    assert outcome.persisted is False
    assert outcome.error_code == "EvidencePersistenceBoundaryError"


def test_failed_read_back_integrity_error_does_not_replace_the_original_refusal() -> None:
    original = RuntimeEventPersistenceIntegrityError("original refusal")
    port = _FailingPort(
        append_error=original,
        read_error=RuntimeEventPersistenceIntegrityError("read-back failure"),
    )
    store = RuntimeEventGovernanceEvidencePersistence(evidence_persistence=port)  # type: ignore[arg-type]
    with pytest.raises(RuntimeEventPersistenceIntegrityError) as raised:
        store.persist(_fact(recorded_at=_T1))
    assert raised.value is original


def test_append_failure_that_is_not_a_duplicate_is_refused() -> None:
    port = _FailingPort(append_error=MandatoryEvidencePersistenceError("disk full"))
    store = RuntimeEventGovernanceEvidencePersistence(evidence_persistence=port)  # type: ignore[arg-type]
    outcome = store.persist(_fact(recorded_at=_T1))
    assert outcome.persisted is False
    assert outcome.error_code == "MandatoryEvidencePersistenceError"


def test_port_without_read_back_is_a_programming_error_not_a_swallowed_refusal() -> None:
    class _NoReadBack:
        def append(self, event: object, *, tenant_id: str) -> object:
            raise EvidencePersistenceBoundaryError("append refused")

    store = RuntimeEventGovernanceEvidencePersistence(evidence_persistence=_NoReadBack())  # type: ignore[arg-type]
    with pytest.raises(AttributeError):
        store.persist(_fact(recorded_at=_T1))
