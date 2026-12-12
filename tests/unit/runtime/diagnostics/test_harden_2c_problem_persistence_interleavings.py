# © Artur Czarnecki. All rights reserved.

"""HARDEN-2C — deterministic reproductions of cross-writer Problem persistence interleavings."""

from __future__ import annotations

import threading
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import pytest
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.integrations.contracts.document_store import DocumentRecord
from intergrax.runtime.diagnostics.deterministic_problem_grouping import (
    STRATEGY_ID,
    STRATEGY_VERSION,
)
from intergrax.runtime.diagnostics.persistence_conformance import (
    _sample_signature,
    _sample_subject_ref,
    query_all_problems_for_tenant,
    sample_problem,
)
from intergrax.runtime.diagnostics.problem_grouping import (
    DeterministicProblemGroupingBasis,
    ProblemGroupingCandidate,
    ProblemGroupingMethod,
    ProblemGroupingProvenance,
    ProblemGroupingResult,
)
from intergrax.runtime.diagnostics.problem_lifecycle import (
    Problem,
    ProblemLifecycleResult,
    ProblemStatus,
)
from intergrax.runtime.diagnostics.problem_persistence import (
    ProblemPersistenceConflictError,
    ProblemPersistenceIntegrityError,
)
from testing_support.runtime.diagnostics.problem_persistence_test_support import (
    document_store_problem_persistence_for_tests,
    lifecycle_engine_for_tests,
)

pytestmark = pytest.mark.unit

_OBSERVED_AT = datetime(2026, 8, 29, 12, 0, tzinfo=UTC)
_EARLIER = _OBSERVED_AT - timedelta(minutes=1)
_LATER = _OBSERVED_AT + timedelta(minutes=1)
_LATEST = _OBSERVED_AT + timedelta(minutes=2)


class _InterleavingStore(InMemoryDocumentStore):
    """Runs one rival action immediately before a chosen store operation."""

    def __init__(self) -> None:
        super().__init__()
        self._hook: tuple[str, str, Callable[[], None]] | None = None
        self._defer_list_replacements = False
        self._deferred: list[tuple[DocumentRecord, DocumentRecord]] = []

    def run_before(self, operation: str, row_prefix: str, action: Callable[[], None]) -> None:
        self._hook = (operation, row_prefix, action)

    def defer_list_replacements(self) -> None:
        self._defer_list_replacements = True

    def land_deferred_replacements(self) -> None:
        self._defer_list_replacements = False
        for expected, replacement in self._deferred:
            assert super().replace_if_match(expected=expected, replacement=replacement)
        self._deferred.clear()

    def _fire(self, operation: str, row_key: str) -> None:
        if self._hook is None:
            return
        hooked_operation, row_prefix, action = self._hook
        if hooked_operation != operation or not row_key.startswith(row_prefix):
            return
        self._hook = None
        action()

    def get(self, partition_key: str, row_key: str) -> DocumentRecord | None:
        self._fire("get", row_key)
        return super().get(partition_key, row_key)

    def replace_if_match(self, *, expected: DocumentRecord, replacement: DocumentRecord) -> bool:
        self._fire("replace_if_match", expected.row_key)
        if self._defer_list_replacements and expected.row_key.startswith("list:"):
            self._deferred.append((expected, replacement))
            return True
        return super().replace_if_match(expected=expected, replacement=replacement)


def _successor(base: Problem, *, observed_at: datetime, added: int = 1) -> Problem:
    return Problem(
        problem_id=base.problem_id,
        tenant_id=base.tenant_id,
        status=ProblemStatus.OPEN,
        first_seen_at=min(base.first_seen_at, observed_at),
        last_seen_at=max(base.last_seen_at, observed_at),
        occurrence_count=base.occurrence_count + added,
        provenance=base.provenance,
        record_version=base.record_version + 1,
    )


def _seed(store: InMemoryDocumentStore, tenant_id: str) -> Problem:
    baseline = sample_problem(tenant_id=tenant_id, observed_at=_OBSERVED_AT)
    document_store_problem_persistence_for_tests(store).create(baseline)
    return baseline


def _assert_listed(store: InMemoryDocumentStore, expected: Problem) -> None:
    verifier = document_store_problem_persistence_for_tests(store)
    assert query_all_problems_for_tenant(verifier, expected.tenant_id) == (expected,)
    follow_up = _successor(expected, observed_at=_LATEST + timedelta(minutes=1))
    verifier.update(follow_up, expected_version=expected.record_version)
    assert query_all_problems_for_tenant(verifier, expected.tenant_id) == (follow_up,)


def test_list_index_moved_by_rival_before_read_is_a_conflict() -> None:
    store = _InterleavingStore()
    baseline = _seed(store, "harden-2c-moved-index")
    writer = document_store_problem_persistence_for_tests(store)
    rival = document_store_problem_persistence_for_tests(store)
    rival_record = _successor(baseline, observed_at=_LATER)
    store.run_before(
        "get",
        "list:",
        lambda: rival.update(rival_record, expected_version=baseline.record_version),
    )

    with pytest.raises(ProblemPersistenceConflictError):
        writer.update(
            _successor(baseline, observed_at=_LATEST),
            expected_version=baseline.record_version,
        )

    _assert_listed(store, rival_record)


@pytest.mark.parametrize("rival_observed_at", [_EARLIER, _LATER], ids=["same-row", "moved-row"])
def test_committed_writer_tolerates_projection_superseded_before_its_finalize(
    rival_observed_at: datetime,
) -> None:
    store = _InterleavingStore()
    baseline = _seed(store, "harden-2c-superseded-projection")
    writer = document_store_problem_persistence_for_tests(store)
    rival = document_store_problem_persistence_for_tests(store)
    committed = _successor(baseline, observed_at=_EARLIER)
    rival_record = _successor(committed, observed_at=rival_observed_at)
    store.run_before(
        "replace_if_match",
        "list:",
        lambda: rival.update(rival_record, expected_version=committed.record_version),
    )

    assert writer.update(committed, expected_version=baseline.record_version) == committed

    _assert_listed(store, rival_record)


@pytest.mark.parametrize("observed_at", [_EARLIER, _LATER], ids=["same-row", "moved-row"])
def test_writer_tolerates_older_projection_landing_before_its_finalize(
    observed_at: datetime,
) -> None:
    store = _InterleavingStore()
    baseline = _seed(store, "harden-2c-late-projection")
    slow = document_store_problem_persistence_for_tests(store)
    writer = document_store_problem_persistence_for_tests(store)
    slow_record = _successor(baseline, observed_at=_EARLIER)
    store.defer_list_replacements()
    slow.update(slow_record, expected_version=baseline.record_version)
    store._defer_list_replacements = False
    record = _successor(slow_record, observed_at=observed_at)
    store.run_before("replace_if_match", "record:", store.land_deferred_replacements)

    assert writer.update(record, expected_version=slow_record.record_version) == record

    _assert_listed(store, record)


def test_losing_writer_rollback_keeps_list_index_required_by_winner() -> None:
    store = _InterleavingStore()
    baseline = _seed(store, "harden-2c-rollback-shared-index")
    loser = document_store_problem_persistence_for_tests(store)
    winner = document_store_problem_persistence_for_tests(store)
    winner_record = _successor(baseline, observed_at=_LATER, added=2)
    store.run_before(
        "replace_if_match",
        "record:",
        lambda: winner.update(winner_record, expected_version=baseline.record_version),
    )

    with pytest.raises(ProblemPersistenceConflictError):
        loser.update(
            _successor(baseline, observed_at=_LATER),
            expected_version=baseline.record_version,
        )

    _assert_listed(store, winner_record)


def test_list_index_missing_without_a_rival_write_still_fails_closed() -> None:
    store = InMemoryDocumentStore()
    baseline = _seed(store, "harden-2c-lost-index")
    partition_key = f"intergrax.diagnostic_problem.v1:{baseline.tenant_id}"
    for document in store.query(partition_key, limit=10, row_key_prefix="list:").documents:
        assert store.delete_if_match(expected=document)

    with pytest.raises(ProblemPersistenceIntegrityError, match="list index missing"):
        document_store_problem_persistence_for_tests(store).update(
            _successor(baseline, observed_at=_LATER),
            expected_version=baseline.record_version,
        )


def test_reconciliation_index_without_canonical_record_still_fails_closed() -> None:
    store = InMemoryDocumentStore()
    tenant_id = "harden-2c-orphan-reconciliation-index"
    signature = _sample_signature()
    lifecycle = lifecycle_engine_for_tests(
        document_store_problem_persistence_for_tests(store),
        document_store=store,
    )
    created = lifecycle.reconcile(_grouping(tenant_id, signature), observed_at=_LATER).created[0]
    partition_key = f"intergrax.diagnostic_problem.v1:{tenant_id}"
    canonical = store.get(partition_key, f"record:{created.problem_id}")
    assert canonical is not None
    assert store.delete_if_match(expected=canonical)

    with pytest.raises(ProblemPersistenceIntegrityError, match="canonical Problem record missing"):
        lifecycle.reconcile(_grouping(tenant_id, signature), observed_at=_LATEST)


class _SlowWinnerStore(InMemoryDocumentStore):
    """Holds the first canonical create until released: index claimed, record not durable."""

    def __init__(self) -> None:
        super().__init__()
        self.winner_blocked = threading.Event()
        self.release = threading.Event()
        self.before_first_loser_claim: Callable[[], None] | None = None

    def put_if_absent(self, document: DocumentRecord) -> bool:
        if document.row_key.startswith("record:") and not self.winner_blocked.is_set():
            self.winner_blocked.set()
            assert self.release.wait(timeout=10)
        if document.row_key.startswith("reconcile:") and self.before_first_loser_claim:
            action, self.before_first_loser_claim = self.before_first_loser_claim, None
            action()
        return super().put_if_absent(document)


def _grouping(tenant_id: str, signature: object) -> ProblemGroupingResult:
    member = _sample_subject_ref(tenant_id=tenant_id)
    provenance = ProblemGroupingProvenance(
        strategy_id=STRATEGY_ID,
        strategy_version=STRATEGY_VERSION,
        method=ProblemGroupingMethod.DETERMINISTIC,
        supporting_subject_refs=(member,),
        basis=DeterministicProblemGroupingBasis(signature=signature),
    )
    return ProblemGroupingResult(
        tenant_id=tenant_id,
        strategy_id=STRATEGY_ID,
        strategy_version=STRATEGY_VERSION,
        method=ProblemGroupingMethod.DETERMINISTIC,
        candidates=(ProblemGroupingCandidate(members=(member,), provenance=provenance),),
        ungrouped_subjects=(),
    )


@pytest.mark.parametrize("loser_starts", ["before-winner-claim", "after-winner-claim"])
def test_create_race_waits_for_slow_winner_canonical_write(loser_starts: str) -> None:
    tenant_id = f"harden-2c-slow-winner-{loser_starts}"
    signature = _sample_signature()
    store = _SlowWinnerStore()
    winner_results: list[ProblemLifecycleResult] = []
    errors: list[BaseException] = []

    def _win() -> None:
        lifecycle = lifecycle_engine_for_tests(
            document_store_problem_persistence_for_tests(store),
            document_store=store,
        )
        try:
            winner_results.append(
                lifecycle.reconcile(_grouping(tenant_id, signature), observed_at=_LATER),
            )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    winner = threading.Thread(target=_win)
    release_later = threading.Timer(0.05, store.release.set)

    def _start_winner() -> None:
        winner.start()
        assert store.winner_blocked.wait(timeout=5)
        release_later.start()

    if loser_starts == "before-winner-claim":
        store.before_first_loser_claim = _start_winner
    else:
        _start_winner()

    loser = lifecycle_engine_for_tests(
        document_store_problem_persistence_for_tests(store),
        document_store=store,
    )
    try:
        result = loser.reconcile(_grouping(tenant_id, signature), observed_at=_LATEST)
    finally:
        store.release.set()
        winner.join(timeout=10)

    assert errors == []
    assert len(winner_results[0].created) == 1
    assert len(result.updated) == 1
    assert result.updated[0].problem_id == winner_results[0].created[0].problem_id
    assert result.updated[0].occurrence_count == 2
